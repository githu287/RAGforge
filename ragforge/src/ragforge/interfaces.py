from __future__ import annotations

from typing import Protocol, Sequence

from ragforge.models import (
    AnswerResult,
    ChunkRecord,
    DocumentRecord,
    IntentType,
    RetrievedChunk,
    RoutedQuestion,
)


class DocumentLoader(Protocol):
    def load(self, source_uri: str) -> DocumentRecord:
        ...


class DocumentRouter(Protocol):
    def route(self, source_uri: str) -> DocumentLoader:
        ...


class Chunker(Protocol):
    def chunk(self, document: DocumentRecord) -> list[ChunkRecord]:
        ...


class Embedder(Protocol):
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[ChunkRecord], vectors: Sequence[Sequence[float]]) -> None:
        ...

    def search(self, query_vector: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        ...


class KeywordRetriever(Protocol):
    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        ...


class Reranker(Protocol):
    def rerank(self, question: str, candidates: Sequence[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        ...


class MemoryStore(Protocol):
    def remember(self, user_id: str, question: str, answer: str) -> None:
        ...

    def recall(self, user_id: str, question: str, top_k: int) -> list[str]:
        ...


class IntentRouter(Protocol):
    def route(self, question: str) -> IntentType:
        ...


class QueryRewriter(Protocol):
    def rewrite(self, question: str, intent: IntentType) -> str:
        ...


class AnswerGenerator(Protocol):
    def generate(self, routed_question: RoutedQuestion, evidence: Sequence[RetrievedChunk]) -> AnswerResult:
        ...
