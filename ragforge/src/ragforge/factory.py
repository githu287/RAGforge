from __future__ import annotations

from dataclasses import dataclass

from ragforge.config import Settings
from ragforge.offline import (
    ConstantEmbedder,
    SimpleEmbedder,
    InMemoryKeywordRetriever,
    InMemoryVectorStore,
    MarkdownLoader,
    PdfLoader,
    PyMuPDFLoader,
    ShelveVectorStore,
    ShelveKeywordRetriever,
    MilvusVectorStore,
    MilvusKeywordRetriever,
    SimpleDocumentRouter,
    SlidingWindowChunker,
    TextLoader,
    OpenAIEmbedding,
    ModelScopeEmbedding,
)
from ragforge.online import (
    HybridRetriever,
    PassThroughQueryRewriter,
    PromptAnswerGenerator,
    OpenAIAnswerGenerator,
    RAGOrchestrator,
    RuleBasedIntentRouter,
    SimpleMemoryStore,
    ShelveMemoryStore,
    Mem0HTTPStore,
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

    # 使用 Milvus Lite（本地文件存储，不需要 Docker）
    # 如果指定了远程 Milvus URL，则使用远程服务
    db_path = "./milvus.db"
    if vector_store_url and vector_store_url.startswith("milvus://"):
        db_path = vector_store_url

    # 使用真实 embedding 模型的维度（bge-large-zh 为 1024）
    dimension = 1024
    if not current_settings.openai_api_key:
        dimension = current_settings.chunk_size // 100 if current_settings.chunk_size >= 100 else 8

    vector_store = MilvusVectorStore(collection_name="ragforge_chunks", dimension=dimension, db_path=db_path)
    keyword_retriever = InMemoryKeywordRetriever(records=[])
    retriever = HybridRetriever(
        vector_store=vector_store,
        keyword_retriever=keyword_retriever,
        reranker=SimpleReranker(),
        top_k=current_settings.default_top_k,
        rerank_top_k=current_settings.rerank_top_k,
    )

    # choose memory store
    mem_url = current_settings.memory_store_url
    if isinstance(mem_url, str) and mem_url.startswith("http"):
        memory_store = Mem0HTTPStore(base_url=mem_url)
    else:
        memory_store = ShelveMemoryStore(path="ragforge_memory.db")

    if current_settings.openai_api_key:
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
    else:
        embedder = SimpleEmbedder(dimension=current_settings.chunk_size // 100 if current_settings.chunk_size >= 100 else 8)
        answer_generator = PromptAnswerGenerator(model_name=current_settings.complex_model_name)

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