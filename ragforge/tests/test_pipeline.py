from ragforge.examples import build_demo_stack
from ragforge.factory import build_runtime
from ragforge.offline import SlidingWindowChunker, TextLoader, MilvusVectorStore, MilvusKeywordRetriever, OpenAIEmbedding
from ragforge.pipeline import OfflineIngestionPipeline
from ragforge.models import IntentType
from ragforge.online import HybridRetriever, SimpleReranker


def test_demo_stack_answers_and_remembers():
    orchestrator = build_demo_stack()
    result = orchestrator.answer("u1", "什么是 RAG？")

    assert result.intent == IntentType.SIMPLE
    assert result.answer
    assert isinstance(result.citations, list)

    second = orchestrator.answer("u1", "复杂问题如何处理？")
    assert second.intent == IntentType.COMPLEX


def test_offline_ingestion_populates_vector_store(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("RAGForge supports hybrid retrieval and reranking.", encoding="utf-8")

    vector_store = MilvusVectorStore(collection_name="test_chunk", dimension=1024, db_path="./milvus_test.db")
    pipeline = OfflineIngestionPipeline(
        router=build_runtime().router,
        chunker=SlidingWindowChunker(chunk_size=20, chunk_overlap=5),
        embedder=OpenAIEmbedding(api_key="test_key", model="text-embedding-3-small"),
        vector_store=vector_store,
    )

    chunk_count = pipeline.ingest(str(source))

    assert chunk_count >= 1


def test_keyword_retriever_returns_overlap_candidates(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("Hybrid retrieval combines semantic search and keyword search.", encoding="utf-8")

    vector_store = MilvusVectorStore(collection_name="test_keyword", dimension=1024, db_path="./milvus_test.db")
    pipeline = OfflineIngestionPipeline(
        router=build_runtime().router,
        chunker=SlidingWindowChunker(chunk_size=50, chunk_overlap=10),
        embedder=OpenAIEmbedding(api_key="test_key", model="text-embedding-3-small"),
        vector_store=vector_store,
    )
    pipeline.ingest(str(source))

    retriever = MilvusKeywordRetriever(collection_name="test_keyword")
    results = retriever.search("keyword search", top_k=5)

    assert results
    assert results[0].source == "milvus_keyword"


def test_runtime_can_ingest_and_answer(tmp_path):
    source = tmp_path / "knowledge.md"
    source.write_text("RAGForge uses hybrid retrieval, reranking, and memory.", encoding="utf-8")

    runtime = build_runtime()
    count = runtime.ingestion.ingest(str(source))
    assert count >= 1

    result = runtime.qa.ask("u2", "RAGForge 是什么？")

    assert result.answer
    assert result.intent in {IntentType.SIMPLE, IntentType.COMPLEX}
