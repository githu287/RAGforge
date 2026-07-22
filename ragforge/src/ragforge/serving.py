from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from ragforge.factory import build_runtime


RUNTIME_CACHE: dict[tuple[str | None, str | None], object] = {}

API_KEY = os.environ.get("RAGFORGE_API_KEY")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_api_key(api_key: str = Depends(api_key_header)):
    """API Key 认证依赖"""
    if API_KEY and api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    if API_KEY and not api_key:
        raise HTTPException(status_code=403, detail="API key required")
    return api_key


def get_runtime(store: str | None = None, vector_store_url: str | None = None):
    """根据配置获取或构建 RAG 运行时，支持缓存机制"""
    key = (store, vector_store_url)
    runtime = RUNTIME_CACHE.get(key)
    if runtime is None:
        runtime = build_runtime(store=store, vector_store_url=vector_store_url)
        RUNTIME_CACHE[key] = runtime
    return runtime


class IngestRequest(BaseModel):
    """文档导入请求模型"""
    source: str
    store: Optional[str] = None
    vector_store_url: Optional[str] = None


class AskRequest(BaseModel):
    """问答请求模型"""
    question: str
    user_id: Optional[str] = "default"
    store: Optional[str] = None
    vector_store_url: Optional[str] = None


app = FastAPI(title="RAGForge Service")


@app.get("/health")
def health():
    """健康检查端点"""
    return {"status": "healthy", "service": "ragforge"}


@app.post("/ingest")
def ingest(req: IngestRequest, api_key: str = Depends(get_api_key)):
    """导入文档到向量库"""
    runtime = get_runtime(store=req.store, vector_store_url=req.vector_store_url)
    try:
        count = runtime.ingestion.ingest(req.source)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"ingested_chunks": count, "source": req.source}


@app.post("/ask")
def ask(req: AskRequest, api_key: str = Depends(get_api_key)):
    """回答用户问题"""
    runtime = get_runtime(store=req.store, vector_store_url=req.vector_store_url)
    try:
        result = runtime.qa.ask(req.user_id, req.question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"answer": result.answer, "intent": result.intent.value, "citations": result.citations}


@app.post("/admin/reload")
def admin_reload(
    store: Optional[str] = None,
    vector_store_url: Optional[str] = None,
    api_key: str = Depends(get_api_key),
):
    """重新加载运行时，支持清除所有缓存或指定配置的运行时"""
    if store is None and vector_store_url is None:
        RUNTIME_CACHE.clear()
        return {"reloaded": "all"}
    key = (store, vector_store_url)
    if key in RUNTIME_CACHE:
        RUNTIME_CACHE.pop(key, None)
    runtime = build_runtime(store=store, vector_store_url=vector_store_url)
    RUNTIME_CACHE[key] = runtime
    return {"reloaded": key}


def start(host: str = "127.0.0.1", port: int = 8000):
    """启动 FastAPI 服务"""
    import uvicorn

    uvicorn.run(app, host=host, port=port)