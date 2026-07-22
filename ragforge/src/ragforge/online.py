from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
import shelve
import requests
from typing import Sequence

from ragforge.interfaces import (
    AnswerGenerator,
    Embedder,
    IntentRouter,
    KeywordRetriever,
    MemoryStore,
    QueryRewriter,
    Reranker,
    VectorStore,
)
from ragforge.models import AnswerResult, IntentType, RetrievedChunk, RoutedQuestion

logger = logging.getLogger(__name__)


def retry_with_backoff(func, max_retries=3, initial_delay=1.0, backoff_factor=2.0):
    """指数退避重试装饰器"""
    def wrapper(*args, **kwargs):
        delay = initial_delay
        last_error = None
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_error = e
                logger.warning(f"API 调用失败 (尝试 {attempt+1}/{max_retries}): {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(delay)
                    delay *= backoff_factor
        logger.error(f"API 调用失败，已达到最大重试次数: {str(last_error)}")
        raise last_error
    return wrapper


@dataclass(slots=True)
class RuleBasedIntentRouter:
    simple_keywords: set[str] = field(default_factory=lambda: {"是什么", "什么", "多少", "谁", "哪里", "when", "what"})
    complex_keywords: set[str] = field(default_factory=lambda: {"如何", "为什么", "怎么", "方案", "设计", "优化", "比较", "分析", "实现"})

    def route(self, question: str) -> IntentType:
        lowered = question.lower().strip()
        if any(keyword in lowered for keyword in self.complex_keywords):
            return IntentType.COMPLEX
        if any(keyword in lowered for keyword in self.simple_keywords):
            return IntentType.SIMPLE
        return IntentType.COMPLEX


@dataclass(slots=True)
class PassThroughQueryRewriter:
    def rewrite(self, question: str, intent: IntentType) -> str:
        if intent == IntentType.SIMPLE:
            return question.strip()
        return f"请结合知识库回答：{question.strip()}"


@dataclass(slots=True)
class HybridRetriever:
    vector_store: VectorStore
    keyword_retriever: KeywordRetriever
    reranker: Reranker
    top_k: int = 8
    rerank_top_k: int = 5

    def retrieve(self, rewritten_question: str, query_vector: list[float]) -> list[RetrievedChunk]:
        semantic_candidates = self.vector_store.search(query_vector, self.top_k)
        keyword_candidates = self.keyword_retriever.search(rewritten_question, self.top_k)
        merged = self._merge_candidates(semantic_candidates, keyword_candidates)
        return self.reranker.rerank(rewritten_question, merged, self.rerank_top_k)

    def _merge_candidates(
        self,
        semantic_candidates: list[RetrievedChunk],
        keyword_candidates: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        merged: dict[str, RetrievedChunk] = {}
        for candidate in [*semantic_candidates, *keyword_candidates]:
            key = candidate.chunk.chunk_id
            existing = merged.get(key)
            if existing is None or candidate.score > existing.score:
                merged[key] = candidate
        return sorted(merged.values(), key=lambda item: item.score, reverse=True)


@dataclass(slots=True)
class PromptAnswerGenerator:
    model_name: str

    def generate(self, routed_question: RoutedQuestion, evidence: list[RetrievedChunk]) -> AnswerResult:
        citations = [chunk.chunk.metadata.get("source_uri", chunk.chunk.chunk_id) for chunk in evidence]
        memory_notes = routed_question.metadata.get("memory_notes", [])
        evidence_lines = [f"- {item.chunk.content[:120]}" for item in evidence]
        memory_lines = [f"- {note}" for note in memory_notes]
        answer = (
            f"[{self.model_name}] {routed_question.rewritten_question}\n"
            f"intent={routed_question.intent.value}\n"
            f"memory_count={len(memory_notes)}\n"
            f"evidence_count={len(evidence)}\n"
            f"evidence:\n" + "\n".join(evidence_lines) + "\n"
            f"memory:\n" + "\n".join(memory_lines)
        )
        return AnswerResult(answer=answer, intent=routed_question.intent, citations=citations)


@dataclass(slots=True)
class SimpleReranker:
    def rerank(self, question: str, candidates: Sequence[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        query_terms = self._terms(question)
        scored: list[RetrievedChunk] = []
        for candidate in candidates:
            chunk_terms = self._terms(candidate.chunk.content)
            overlap = len(query_terms & chunk_terms)
            length_penalty = max(len(candidate.chunk.content) / 1000.0, 1.0)
            score = candidate.score + overlap / length_penalty
            scored.append(RetrievedChunk(chunk=candidate.chunk, score=score, source=candidate.source))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def _terms(self, text: str) -> set[str]:
        terms: set[str] = set()
        current = []
        for char in text.lower():
            if char.isalnum() or "\u4e00" <= char <= "\u9fff":
                current.append(char)
                continue
            if current:
                terms.add("".join(current))
                current = []
        if current:
            terms.add("".join(current))
        return terms


@dataclass(slots=True)
class SimpleMemoryStore:
    data: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    def remember(self, user_id: str, question: str, answer: str) -> None:
        self.data.setdefault(user_id, []).append((question, answer))

    def recall(self, user_id: str, question: str, top_k: int) -> list[str]:
        del question
        history = self.data.get(user_id, [])
        return [f"Q: {q} | A: {a}" for q, a in history[-top_k:]]


@dataclass(slots=True)
class ShelveMemoryStore:
    path: str = "ragforge_memory.db"

    def remember(self, user_id: str, question: str, answer: str) -> None:
        with shelve.open(self.path) as db:
            history = db.get(user_id, [])
            history.append((question, answer))
            db[user_id] = history

    def recall(self, user_id: str, question: str, top_k: int) -> list[str]:
        del question
        with shelve.open(self.path) as db:
            history = db.get(user_id, [])
            return [f"Q: {q} | A: {a}" for q, a in history[-top_k:]]


@dataclass
class Mem0HTTPStore:
    base_url: str = "http://localhost:6333"
    timeout: int = 2
    fallback: ShelveMemoryStore | None = None

    def __post_init__(self) -> None:
        if self.fallback is None:
            self.fallback = ShelveMemoryStore(path="ragforge_memory.db")

    def remember(self, user_id: str, question: str, answer: str) -> None:
        url = f"{self.base_url.rstrip('/')}/remember"
        try:
            requests.post(url, json={"user_id": user_id, "question": question, "answer": answer}, timeout=self.timeout)
        except Exception:
            self.fallback.remember(user_id, question, answer)

    def recall(self, user_id: str, question: str, top_k: int) -> list[str]:
        url = f"{self.base_url.rstrip('/')}/recall"
        try:
            resp = requests.get(url, params={"user_id": user_id, "q": question, "top_k": top_k}, timeout=self.timeout)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("results", [])
        except Exception:
            pass
        return self.fallback.recall(user_id, question, top_k)


@dataclass(slots=True)
class RAGOrchestrator:
    intent_router: IntentRouter
    query_rewriter: QueryRewriter
    retriever: HybridRetriever
    answer_generator: AnswerGenerator
    memory_store: MemoryStore
    embedder: Embedder | None = None

    def answer(self, user_id: str, question: str) -> AnswerResult:
        """处理用户问题，执行意图识别、查询改写、检索、记忆融合和答案生成"""
        intent = self.intent_router.route(question)
        rewritten_question = self.query_rewriter.rewrite(question, intent)
        routed_question = RoutedQuestion(question=question, intent=intent, rewritten_question=rewritten_question)

        query_vector = [0.1] * 8
        if self.embedder is not None:
            vectors = self.embedder.embed_texts([rewritten_question])
            if vectors:
                query_vector = vectors[0]

        evidence = self.retriever.retrieve(rewritten_question, query_vector)
        memory_notes = self.memory_store.recall(user_id, question, top_k=3)
        routed_question.metadata["memory_notes"] = memory_notes
        result = self.answer_generator.generate(routed_question, evidence)
        self.memory_store.remember(user_id, question, result.answer)
        return result


@dataclass
class OpenAIAnswerGenerator:
    """使用 OpenAI API 生成回答"""
    api_key: str
    model: str = "gpt-4o-mini"
    api_base: str = ""

    def __post_init__(self) -> None:
        try:
            from openai import OpenAI
        except Exception as exc:
            raise ImportError("openai is required for OpenAIAnswerGenerator. Install with `pip install openai`") from exc
        self._client = OpenAI(api_key=self.api_key)
        if self.api_base:
            self._client.base_url = self.api_base

    def generate(self, routed_question: RoutedQuestion, evidence: list[RetrievedChunk]) -> AnswerResult:
        """基于检索到的证据和用户问题生成回答"""
        citations = [chunk.chunk.metadata.get("source_uri", chunk.chunk.chunk_id) for chunk in evidence]
        memory_notes = routed_question.metadata.get("memory_notes", [])

        evidence_text = "\n".join([f"[{i+1}] {item.chunk.content[:500]}" for i, item in enumerate(evidence)])
        memory_text = "\n".join([m[:200] for m in memory_notes])

        system_prompt = """
你是一个专业的问答助手。请根据提供的参考文档内容回答用户的问题。

重要规则：
1. 必须严格基于提供的参考文档内容进行回答，禁止编造信息
2. 如果参考文档内容不足以回答问题，或者找不到相关信息，请明确回答"不知道"
3. 回答必须引用参考文档中的具体内容，并在回答末尾标注引用来源（如 [1], [2]）
4. 回答要简洁、准确、易于理解
5. 如果问题与参考文档无关，也请回答"不知道"
""".strip()

        user_prompt = f"""
问题：{routed_question.rewritten_question}

参考文档内容：
{evidence_text}

历史对话记录：
{memory_text}

请根据参考文档内容回答问题，并在回答末尾标注引用来源：
""".strip()

        try:
            @retry_with_backoff
            def create_completion():
                return self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.3,
                    max_tokens=1024,
                )

            response = create_completion()
            answer = response.choices[0].message.content.strip()
            logger.info(f"LLM 回答生成成功，长度: {len(answer)}")
            return AnswerResult(answer=answer, intent=routed_question.intent, citations=citations)
        except Exception as e:
            logger.error(f"LLM 回答生成失败: {str(e)}")
            raise Exception("抱歉，服务暂时不可用，请稍后重试") from e
