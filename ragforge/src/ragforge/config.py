from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAGFORGE_",
        env_file=os.path.join(Path(__file__).resolve().parent.parent.parent, ".env"),
        extra="ignore",
    )

    app_name: str = "ragforge"
    environment: str = "dev"
    vector_store_url: str = "http://localhost:19530"
    memory_store_url: str = "http://localhost:6333"
    default_top_k: int = 8
    rerank_top_k: int = 5
    simple_model_name: str = "lightweight-llm"
    complex_model_name: str = "high-throughput-llm"
    embedding_model_name: str = "embedding-model"
    reranker_model_name: str = "reranker-model"

    chunk_size: int = Field(default=800, ge=1)
    chunk_overlap: int = Field(default=120, ge=0)

    openai_api_key: str = ""
    openai_api_base: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"
