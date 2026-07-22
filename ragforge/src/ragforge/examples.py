from __future__ import annotations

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


def build_demo_stack() -> RAGOrchestrator:
    settings = Settings()
    vector_store = MilvusVectorStore(collection_name="ragforge_demo", dimension=1024, db_path="./milvus_demo.db")
    keyword_retriever = MilvusKeywordRetriever(collection_name="ragforge_demo")
    retriever = HybridRetriever(
        vector_store=vector_store,
        keyword_retriever=keyword_retriever,
        reranker=SimpleReranker(),
        top_k=settings.default_top_k,
        rerank_top_k=settings.rerank_top_k,
    )
    embedder = OpenAIEmbedding(
        api_key=settings.openai_api_key,
        model=settings.openai_embedding_model,
        api_base=settings.openai_api_base,
    )
    answer_generator = OpenAIAnswerGenerator(
        api_key=settings.openai_api_key,
        model=settings.openai_chat_model,
        api_base=settings.openai_api_base,
    )
    return RAGOrchestrator(
        intent_router=RuleBasedIntentRouter(),
        query_rewriter=PassThroughQueryRewriter(),
        retriever=retriever,
        answer_generator=answer_generator,
        memory_store=ShelveMemoryStore(path="ragforge_demo_memory.db"),
        embedder=embedder,
    )
