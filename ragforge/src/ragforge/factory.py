from __future__ import annotations

from dataclasses import dataclass

from ragforge.config import Settings
from ragforge.offline import (
    MarkdownLoader,
    PyMuPDFLoader,
    MilvusVectorStore,
    MilvusKeywordRetriever,
    SimpleDocumentRouter,
    SlidingWindowChunker,
    TextLoader,
    OpenAIEmbedding,
)
from ragforge.online import (
    HybridRetriever,
    PassThroughQueryRewriter,
    OpenAIAnswerGenerator,
    RAGOrchestrator,
    RuleBasedIntentRouter,
    ShelveMemoryStore,
    SimpleReranker,
)
from ragforge.pipeline import OfflineIngestionPipeline, OnlineQAPipeline


@dataclass(slots=True)
class RAGRuntime:
    settings: Settings
    router: SimpleDocumentRouter
    ingestion: OfflineIngestionPipeline
    qa: OnlineQAPipeline


def build_runtime(settings: Settings | None = None, *, vector_store_url: str | None = None, store: str | None = None) -> RAGRuntime:
    current_settings = settings or Settings()

    db_path = "./milvus.db"
    if vector_store_url and vector_store_url.startswith("milvus://"):
        db_path = vector_store_url

    vector_store = MilvusVectorStore(collection_name="ragforge_chunks", dimension=1024, db_path=db_path)
    keyword_retriever = MilvusKeywordRetriever(collection_name="ragforge_chunks")
    retriever = HybridRetriever(
        vector_store=vector_store,
        keyword_retriever=keyword_retriever,
        reranker=SimpleReranker(),
        top_k=current_settings.default_top_k,
        rerank_top_k=current_settings.rerank_top_k,
    )

    memory_store = ShelveMemoryStore(path="ragforge_memory.db")

    embedder = OpenAIEmbedding(
        api_key=current_settings.openai_api_key,
        model=current_settings.openai_embedding_model,
        api_base=current_settings.openai_api_base,
    )
    answer_generator = OpenAIAnswerGenerator(
        api_key=current_settings.openai_api_key,
        model=current_settings.openai_chat_model,
        api_base=current_settings.openai_api_base,
    )

    orchestrator = RAGOrchestrator(
        intent_router=RuleBasedIntentRouter(),
        query_rewriter=PassThroughQueryRewriter(),
        retriever=retriever,
        answer_generator=answer_generator,
        memory_store=memory_store,
        embedder=embedder,
    )

    router = SimpleDocumentRouter(
        pdf_loader=PyMuPDFLoader(),
        markdown_loader=MarkdownLoader(),
        text_loader=TextLoader(),
    )

    ingestion = OfflineIngestionPipeline(
        router=router,
        chunker=SlidingWindowChunker(
            chunk_size=current_settings.chunk_size,
            chunk_overlap=current_settings.chunk_overlap,
        ),
        embedder=embedder,
        vector_store=vector_store,
    )

    qa = OnlineQAPipeline(orchestrator=orchestrator)
    return RAGRuntime(settings=current_settings, router=router, ingestion=ingestion, qa=qa)