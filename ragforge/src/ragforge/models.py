from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class IntentType(str, Enum):
    SIMPLE = "simple"
    COMPLEX = "complex"


class DocumentType(str, Enum):
    PDF = "pdf"
    MARKDOWN = "markdown"
    TEXT = "text"
    OFFICE = "office"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class DocumentRecord:
    document_id: str
    source_uri: str
    doc_type: DocumentType
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedChunk:
    chunk: ChunkRecord
    score: float
    source: str


@dataclass(slots=True)
class RoutedQuestion:
    question: str
    intent: IntentType
    rewritten_question: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AnswerResult:
    answer: str
    intent: IntentType
    citations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
