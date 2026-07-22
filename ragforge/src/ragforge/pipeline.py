from __future__ import annotations

from dataclasses import dataclass

from ragforge.interfaces import Embedder, DocumentRouter
from ragforge.offline import SlidingWindowChunker
from ragforge.online import HybridRetriever, RAGOrchestrator


@dataclass(slots=True)
class OfflineIngestionPipeline:
    router: DocumentRouter
    chunker: SlidingWindowChunker
    embedder: Embedder
    vector_store: object

    def ingest(self, source_uri: str) -> int:
        loader = self.router.route(source_uri)
        document = loader.load(source_uri)
        chunks = self.chunker.chunk(document)
        vectors = self.embedder.embed_texts([chunk.content for chunk in chunks])
        self.vector_store.upsert(chunks, vectors)
        return len(chunks)


@dataclass(slots=True)
class OnlineQAPipeline:
    orchestrator: RAGOrchestrator

    def ask(self, user_id: str, question: str):
        """处理用户问答请求"""
        return self.orchestrator.answer(user_id=user_id, question=question)
