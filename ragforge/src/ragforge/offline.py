from __future__ import annotations

import hashlib
import logging
import math
import shelve
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ragforge.interfaces import Chunker, DocumentLoader, DocumentRouter, Embedder, VectorStore
from ragforge.models import ChunkRecord, DocumentRecord, DocumentType, RetrievedChunk
from ragforge.online import retry_with_backoff

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> set[str]:
    normalized = []
    current = []
    for char in text.lower():
        if char.isalnum() or "\u4e00" <= char <= "\u9fff":
            current.append(char)
            continue
        if current:
            normalized.append("".join(current))
            current = []
    if current:
        normalized.append("".join(current))
    return set(normalized)


@dataclass(slots=True)
class TextLoader:
    def load(self, source_uri: str) -> DocumentRecord:
        path = Path(source_uri)
        content = path.read_text(encoding="utf-8")
        return DocumentRecord(
            document_id=path.stem,
            source_uri=source_uri,
            doc_type=DocumentType.TEXT,
            content=content,
            metadata={"loader": "text"},
        )


@dataclass(slots=True)
class MarkdownLoader(TextLoader):
    def load(self, source_uri: str) -> DocumentRecord:
        record = TextLoader.load(self, source_uri)
        record.doc_type = DocumentType.MARKDOWN
        record.metadata["loader"] = "markdown"
        return record


@dataclass(slots=True)
class PdfLoader:
    def load(self, source_uri: str) -> DocumentRecord:
        path = Path(source_uri)
        return DocumentRecord(
            document_id=path.stem,
            source_uri=source_uri,
            doc_type=DocumentType.PDF,
            content="",
            metadata={"loader": "mineru", "status": "placeholder"},
        )


@dataclass(slots=True)
class SimpleDocumentRouter:
    pdf_loader: DocumentLoader
    markdown_loader: DocumentLoader
    text_loader: DocumentLoader

    def route(self, source_uri: str) -> DocumentLoader:
        suffix = Path(source_uri).suffix.lower()
        if suffix == ".pdf":
            return self.pdf_loader
        if suffix in {".md", ".markdown"}:
            return self.markdown_loader
        return self.text_loader


@dataclass(slots=True)
class SlidingWindowChunker:
    chunk_size: int = 800
    chunk_overlap: int = 120

    def chunk(self, document: DocumentRecord) -> list[ChunkRecord]:
        text = document.content.strip()
        if not text:
            return []

        chunks: list[ChunkRecord] = []
        start = 0
        index = 0
        while start < len(text):
            end = min(len(text), start + self.chunk_size)
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{document.document_id}-{index}",
                        document_id=document.document_id,
                        content=chunk_text,
                        metadata={
                            **document.metadata,
                            "source_uri": document.source_uri,
                            "chunk_index": index,
                            "start": start,
                            "end": end,
                        },
                    )
                )
                index += 1
            if end >= len(text):
                break
            start = max(0, end - self.chunk_overlap)
        return chunks


@dataclass(slots=True)
class InMemoryVectorStore:
    records: list[tuple[ChunkRecord, list[float]]] | None = None

    def __post_init__(self) -> None:
        if self.records is None:
            self.records = []

    def upsert(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> None:
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.records.append((chunk, list(vector)))

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        scored: list[RetrievedChunk] = []
        for chunk, vector in self.records:
            score = _cosine_similarity(query_vector, vector)
            scored.append(RetrievedChunk(chunk=chunk, score=score, source="vector"))
        return sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]


@dataclass(slots=True)
class ShelveVectorStore:
    """A tiny shelve-backed vector store for demo persistence across processes.

    This is intentionally simple: it stores pickled (ChunkRecord, vector) tuples keyed by chunk_id.
    Not suitable for production, but useful to persist demo indices between CLI runs.
    """

    path: str = "ragforge_store.db"

    def upsert(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> None:
        with shelve.open(self.path) as db:
            for chunk, vector in zip(chunks, vectors, strict=True):
                db[chunk.chunk_id] = (chunk, list(vector))

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        results: list[RetrievedChunk] = []
        with shelve.open(self.path) as db:
            for key in db:
                chunk, vector = db[key]
                score = _cosine_similarity(query_vector, vector)
                results.append(RetrievedChunk(chunk=chunk, score=score, source="vector_shelve"))
        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]


@dataclass(slots=True)
class ShelveKeywordRetriever:
    path: str = "ragforge_store.db"

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        query_tokens = _tokenize(query)
        scored: list[RetrievedChunk] = []
        with shelve.open(self.path) as db:
            for key in db:
                chunk, _vector = db[key]
                chunk_tokens = _tokenize(chunk.content)
                overlap = query_tokens & chunk_tokens
                if not overlap:
                    continue
                score = len(overlap) / max(len(query_tokens | chunk_tokens), 1)
                scored.append(RetrievedChunk(chunk=chunk, score=score, source="keyword_shelve"))
        return sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]


@dataclass
class MilvusVectorStore:
    """使用 Milvus Lite 的向量存储适配器，数据存储在本地文件中。

不需要 Docker，只需指定本地数据库文件路径即可。
"""

    collection_name: str = "ragforge_chunks"
    dimension: int = 1024
    db_path: str = "./milvus.db"

    def __post_init__(self) -> None:
        try:
            from pymilvus import MilvusClient
        except Exception as exc:
            raise ImportError(
                "pymilvus is required for MilvusVectorStore. Install with `pip install pymilvus[milvus-lite]`"
            ) from exc

        self._client = MilvusClient(uri=self.db_path)

        if not self._client.has_collection(collection_name=self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                dimension=self.dimension,
            )

    def upsert(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> None:
        data = []
        for idx, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            data.append({
                "id": idx,
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "content": chunk.content[:4096],
                "vector": list(vector),
            })
        if data:
            self._client.insert(collection_name=self.collection_name, data=data)

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        results: list[RetrievedChunk] = []
        try:
            self._client.load_collection(collection_name=self.collection_name)
        except Exception as e:
            logger.warning(f"加载集合失败: {str(e)}")
            return results
        
        try:
            search_results = self._client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                limit=top_k,
                output_fields=["chunk_id", "document_id", "content"],
            )
            for hit in search_results[0]:
                score = float(hit["distance"])
                chunk = ChunkRecord(
                    chunk_id=hit["chunk_id"],
                    document_id=hit.get("document_id", hit["chunk_id"]),
                    content=hit["content"],
                    metadata={},
                )
                results.append(RetrievedChunk(chunk=chunk, score=score, source="milvus"))
        except Exception as e:
            logger.error(f"搜索失败: {str(e)}")
        
        return results

    def get_documents(self) -> list[dict]:
        """获取所有已导入的文档列表"""
        try:
            results = self._client.query(
                collection_name=self.collection_name,
                filter="",
                output_fields=["document_id"],
            )
            doc_ids = set()
            for result in results:
                doc_ids.add(result.get("document_id", ""))
            return [{"document_id": doc_id} for doc_id in doc_ids if doc_id]
        except Exception:
            return []

    def delete_document(self, document_id: str) -> bool:
        """删除指定文档的所有 chunks"""
        try:
            self._client.delete(
                collection_name=self.collection_name,
                filter=f'document_id == "{document_id}"',
            )
            return True
        except Exception:
            return False


@dataclass(slots=True)
class MilvusKeywordRetriever:
    collection_name: str = "ragforge_chunks"

    def __post_init__(self) -> None:
        try:
            from pymilvus import Collection
        except Exception as exc:  # pragma: no cover - environment dependent
            raise ImportError("pymilvus is required for MilvusKeywordRetriever") from exc
        self._Collection = Collection
        self._collection = self._Collection(self.collection_name)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        # tokenize and sanitize tokens (allow alnum and CJK only)
        raw_tokens = _tokenize(query)
        safe_tokens = []
        for t in raw_tokens:
            # keep only tokens composed of allowed characters (alnum or CJK)
            if all(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in t):
                safe_tokens.append(t)

        if not safe_tokens:
            return []

        # accumulate matches and score by token overlap count
        candidates: dict[str, RetrievedChunk] = {}
        for token in safe_tokens:
            # construct a simple LIKE expression safely
            esc = token.replace("'", "\\'")
            expr = f"content like '%{esc}%'"
            try:
                rows = self._collection.query(expr, output_fields=["chunk_id", "content"])
            except Exception:
                rows = []
            for row in rows:
                cid = row["chunk_id"]
                if cid not in candidates:
                    chunk = ChunkRecord(chunk_id=cid, document_id=cid, content=row.get("content", ""), metadata={})
                    candidates[cid] = RetrievedChunk(chunk=chunk, score=0.0, source="milvus_keyword")
                candidates[cid].score += 1.0

        # normalize scores by token count and sort
        for cid, rc in candidates.items():
            rc.score = rc.score / max(len(safe_tokens), 1)

        sorted_candidates = sorted(candidates.values(), key=lambda x: x.score, reverse=True)
        return sorted_candidates[:top_k]


@dataclass(slots=True)
class InMemoryKeywordRetriever:
    records: list[tuple[ChunkRecord, list[float]]]

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        query_tokens = _tokenize(query)
        scored: list[RetrievedChunk] = []
        for chunk, _vector in self.records:
            chunk_tokens = _tokenize(chunk.content)
            overlap = query_tokens & chunk_tokens
            if not overlap:
                continue
            score = len(overlap) / max(len(query_tokens | chunk_tokens), 1)
            scored.append(RetrievedChunk(chunk=chunk, score=score, source="keyword"))
        return sorted(scored, key=lambda item: item.score, reverse=True)[:top_k]


@dataclass(slots=True)
class ConstantEmbedder:
    dimension: int = 8

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=self.dimension * 2).digest()
            vector = []
            for index in range(0, len(digest), 2):
                value = int.from_bytes(digest[index : index + 2], byteorder="big", signed=False)
                vector.append(value / 65535.0)
            vectors.append(vector[: self.dimension])
        return vectors


@dataclass(slots=True)
class SimpleEmbedder:
    dimension: int = 8

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            h = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
            vec = [(b % 100) / 100.0 for b in h[: self.dimension]]
            vectors.append(vec)
        return vectors


def _cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    left_values = list(left)
    right_values = list(right)
    if not left_values or not right_values:
        return 0.0
    length = min(len(left_values), len(right_values))
    left_values = left_values[:length]
    right_values = right_values[:length]
    numerator = sum(a * b for a, b in zip(left_values, right_values, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left_values))
    right_norm = math.sqrt(sum(b * b for b in right_values))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


@dataclass
class OpenAIEmbedding:
    """使用 OpenAI API 进行文本向量化"""
    api_key: str
    model: str = "text-embedding-3-small"
    api_base: str = ""

    def __post_init__(self) -> None:
        try:
            from openai import OpenAI
        except Exception as exc:
            raise ImportError("openai is required for OpenAIEmbedding. Install with `pip install openai`") from exc
        self._client = OpenAI(api_key=self.api_key)
        if self.api_base:
            self._client.base_url = self.api_base

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """对多个文本进行向量化"""
        results: list[list[float]] = []
        for text in texts:
            try:
                @retry_with_backoff
                def create_embedding():
                    return self._client.embeddings.create(input=text, model=self.model)

                response = create_embedding()
                results.append(response.data[0].embedding)
            except Exception as e:
                logger.error(f"Embedding 生成失败: {str(e)}")
                raise Exception("文档处理失败，请稍后重试") from e
        logger.info(f"Embedding 生成成功，数量: {len(results)}")
        return results


@dataclass
class ModelScopeEmbedding:
    """使用 ModelScope API 进行文本向量化"""
    api_key: str
    model: str = "bge-large-zh"

    def __post_init__(self) -> None:
        try:
            from modelscope import snapshot_download
            from modelscope.utils.constant import Tasks
            from modelscope.pipelines import pipeline
        except Exception as exc:
            raise ImportError("modelscope is required for ModelScopeEmbedding. Install with `pip install modelscope`") from exc
        
        self._snapshot_download = snapshot_download
        self._Tasks = Tasks
        self._pipeline = pipeline

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """对多个文本进行向量化"""
        try:
            model_dir = self._snapshot_download(self.model)
            embedding_pipeline = self._pipeline(
                task=self._Tasks.text_embedding,
                model=model_dir,
                model_revision="v1.5.0"
            )
            
            results = embedding_pipeline(texts)
            return [list(result["embedding"]) for result in results]
        except Exception as e:
            logger.error(f"ModelScope Embedding 生成失败: {str(e)}")
            raise Exception("文档处理失败，请稍后重试") from e


@dataclass(slots=True)
class PyMuPDFLoader:
    """使用 PyMuPDF 解析 PDF 文件"""

    def load(self, source_uri: str) -> DocumentRecord:
        try:
            import fitz
        except Exception as exc:
            raise ImportError("pymupdf is required for PyMuPDFLoader. Install with `pip install pymupdf`") from exc

        path = Path(source_uri)
        doc = fitz.open(source_uri)
        content = ""
        for page in doc:
            content += page.get_text()
        doc.close()

        return DocumentRecord(
            document_id=path.stem,
            source_uri=source_uri,
            doc_type=DocumentType.PDF,
            content=content.strip(),
            metadata={"loader": "pymupdf", "page_count": len(doc)},
        )
