# RAGForge

RAGForge 是一个用于构建高性能检索增强生成（RAG）系统的 Python 骨架工程，目标是把离线 Ingestion 与在线问答链路工程化、模块化并可替换后端实现。

**设计目标**
- **可插拔**：支持不同的加载器、切分、embedding、向量库与记忆后端替换。
- **工程化**：包含运行时工厂、CLI 与 FastAPI 服务示例，易于在演示或生产中替换组件。
- **可验证**：内置单元测试与最小示例，便于回归与扩展。

**主要能力（概览）**
- 离线链路：文档路由 → 加载 → 切分 → 向量化 → 写入向量库。
- 在线链路：意图识别 → 查询改写 → 混合检索（语义 + 关键词）→ 重排 → 记忆融合 → 生成回答。

**关键代码位置**
- 运行时与组装：[src/ragforge/factory.py](src/ragforge/factory.py#L1-L240)
- 离线组件（loader / chunker / embedder / vector stores）：[src/ragforge/offline.py](src/ragforge/offline.py#L1-L520)
- 在线编排（检索 / 重排 / 记忆 / 生成）：[src/ragforge/online.py](src/ragforge/online.py#L1-L300)
- 管线封装：[src/ragforge/pipeline.py](src/ragforge/pipeline.py#L1-L120)
- CLI：`python -m ragforge.cli`（支持 `--store` / `--vector-store-url`） [src/ragforge/cli.py](src/ragforge/cli.py#L1-L120)
- HTTP 服务（FastAPI）：[src/ragforge/serving.py](src/ragforge/serving.py#L1-L240)

**现成适配器**
- 向量库：内存（InMemoryVectorStore）、文件持久化（ShelveVectorStore）、Milvus（MilvusVectorStore，需 pymilvus）
- 关键词检索：内存、shelve、Milvus 的简易实现
- 记忆：本地内存、shelve 持久化与 `Mem0HTTPStore`（通过 HTTP 与 mem0 交互）
- Embedding：本地占位实现（SimpleEmbedder/ConstantEmbedder），可替换为真实 embedding 服务

**快速开始（本地演示）**
1. 安装（可选作为可编辑包）：
```powershell
python -m pip install -e .
```
2. 运行测试：
```powershell
pytest
```
3. 使用 CLI（示例）：
```powershell
python -m ragforge.cli --store shelve ingest C:\path\to\doc.txt
python -m ragforge.cli --store shelve ask "什么是 RAG？"
```
4. 启动 HTTP 服务（示例）：
```powershell
python -m uvicorn ragforge.serving:app --reload --host 127.0.0.1 --port 8000
# POST /ingest 和 /ask 使用 JSON 请求
```

**持久化与生产化建议**
- 若需要跨进程共享索引，请使用 `--store shelve`（轻量演示）或 Milvus（生产级）。
- 为了更稳定的语义检索，建议接入真实的 embedding 服务（OpenAI / 本地模型），并把 `Embedder` 接口实现替换为实际客户端。
- Milvus 适配器为最小可用实现；生产环境需补连接重试、批量写入、索引参数与监控。

**常见运行场景与注意**
- CLI 每次新进程都会重新构建 runtime；若使用内存向量库，数据不会跨进程保留。为持久化请用 `--store shelve` 或 `--vector-store-url milvus://...`。
- FastAPI 服务在内存中缓存 runtime（按 `store`+`vector_store_url` 键），可以通过 `/admin/reload` 清理或重建缓存。

**下一步（推荐）**
- 若要演示生产级方案：我可以帮助你生成 Docker Compose（包含 Milvus + 服务）、接入真实 embedding 与完善 reranker/LLM adapter。

更多详情请参见源码目录与注释，或告诉我你想优先接入的后端（Milvus / OpenAI / mem0 / Elasticsearch），我将按顺序把示例配置和部署脚本补齐。
