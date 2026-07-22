from ragforge.examples import build_demo_stack
from ragforge.factory import build_runtime
from ragforge.cli import main as cli_main
from ragforge.offline import ConstantEmbedder, InMemoryKeywordRetriever, InMemoryVectorStore, SlidingWindowChunker, TextLoader
from ragforge.pipeline import OfflineIngestionPipeline
from ragforge.models import IntentType


def test_demo_stack_answers_and_remembers():
    orchestrator = build_demo_stack()
    result = orchestrator.answer("u1", "什么是 RAG？")

    assert result.intent == IntentType.SIMPLE
    assert "evidence_count" in result.answer
    assert result.citations == []

    second = orchestrator.answer("u1", "复杂问题如何处理？")
    assert second.intent == IntentType.COMPLEX


def test_offline_ingestion_populates_vector_store(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("RAGForge supports hybrid retrieval and reranking.", encoding="utf-8")

    vector_store = InMemoryVectorStore()
    pipeline = OfflineIngestionPipeline(
        router=build_runtime().router,
        chunker=SlidingWindowChunker(chunk_size=20, chunk_overlap=5),
        embedder=ConstantEmbedder(),
        vector_store=vector_store,
    )

    chunk_count = pipeline.ingest(str(source))

    assert chunk_count >= 1
    assert len(vector_store.records) == chunk_count


def test_keyword_retriever_returns_overlap_candidates(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("Hybrid retrieval combines semantic search and keyword search.", encoding="utf-8")

    vector_store = InMemoryVectorStore()
    pipeline = OfflineIngestionPipeline(
        router=build_runtime().router,
        chunker=SlidingWindowChunker(chunk_size=50, chunk_overlap=10),
        embedder=ConstantEmbedder(),
        vector_store=vector_store,
    )
    pipeline.ingest(str(source))

    retriever = InMemoryKeywordRetriever(records=vector_store.records)
    results = retriever.search("keyword search", top_k=5)

    assert results
    assert results[0].source == "keyword"


def test_runtime_can_ingest_and_answer(tmp_path):
    source = tmp_path / "knowledge.md"
    source.write_text("RAGForge uses hybrid retrieval, reranking, and memory.", encoding="utf-8")

    runtime = build_runtime()
    count = runtime.ingestion.ingest(str(source))
    assert count >= 1

    result = runtime.qa.ask("u2", "RAGForge 是什么？")

    assert result.answer
    assert result.intent in {IntentType.SIMPLE, IntentType.COMPLEX}


def test_cli_ingest_and_ask(tmp_path, capsys):
    source = tmp_path / "demo.txt"
    source.write_text("CLI test for RAGForge.", encoding="utf-8")

    assert cli_main(["ingest", str(source)]) == 0
    assert cli_main(["ask", "RAGForge 是什么？"]) == 0

    output = capsys.readouterr().out
    assert "ingested_chunks=" in output
