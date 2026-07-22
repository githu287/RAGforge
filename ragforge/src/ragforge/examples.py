from __future__ import annotations

from ragforge.config import Settings
from ragforge.offline import (
    ConstantEmbedder,
    InMemoryKeywordRetriever,
    InMemoryVectorStore,
    MarkdownLoader,
    PdfLoader,
    SimpleDocumentRouter,
    SlidingWindowChunker,
    TextLoader,
)
from ragforge.online import (
    HybridRetriever,
    PassThroughQueryRewriter,
    PromptAnswerGenerator,
    RAGOrchestrator,
    RuleBasedIntentRouter,
    SimpleMemoryStore,
    SimpleReranker,
)


def build_demo_stack() -> RAGOrchestrator:
    """构建演示用的 RAG 运行栈，包含向量存储、检索器、记忆存储和生成器"""
    settings = Settings()
    vector_store = InMemoryVectorStore()
    keyword_retriever = InMemoryKeywordRetriever(records=vector_store.records)
    retriever = HybridRetriever(
        vector_store=vector_store,
        keyword_retriever=keyword_retriever,
        reranker=SimpleReranker(),
        top_k=settings.default_top_k,
        rerank_top_k=settings.rerank_top_k,
    )
    embedder = ConstantEmbedder()
    return RAGOrchestrator(
        intent_router=RuleBasedIntentRouter(),
        query_rewriter=PassThroughQueryRewriter(),
        retriever=retriever,
        answer_generator=PromptAnswerGenerator(model_name=settings.complex_model_name),
        memory_store=SimpleMemoryStore(),
        embedder=embedder,
    )
