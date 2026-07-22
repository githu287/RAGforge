# RAGForge

RAGForge 是一个用于构建高性能检索增强生成（RAG）系统的 Python 工程，支持离线文档导入与在线智能问答。

**设计目标**
- **模块化**：清晰的组件划分，支持不同的加载器、切分、embedding、向量库与记忆后端替换。
- **工程化**：包含运行时工厂、CLI、FastAPI 服务与 Streamlit 界面，便于演示与生产部署。
- **可验证**：内置单元测试，便于回归与扩展。

**主要能力**
- 离线链路：文档路由 → 加载 → 切分 → 向量化 → 写入向量库。
- 在线链路：意图识别 → 查询改写 → 混合检索（语义 + 关键词）→ 重排 → 记忆融合 → 生成回答。

**关键代码位置**
- 运行时与组装：[src/ragforge/factory.py](src/ragforge/factory.py)
- 离线组件（loader / chunker / embedder / vector stores）：[src/ragforge/offline.py](src/ragforge/offline.py)
- 在线编排（检索 / 重排 / 记忆 / 生成）：[src/ragforge/online.py](src/ragforge/online.py)
- 管线封装：[src/ragforge/pipeline.py](src/ragforge/pipeline.py)
- CLI：`python -m ragforge.cli` [src/ragforge/cli.py](src/ragforge/cli.py)
- HTTP 服务（FastAPI）：[src/ragforge/serving.py](src/ragforge/serving.py)
- Streamlit 界面：[src/ragforge/ui.py](src/ragforge/ui.py)

**技术栈**
- 向量库：Milvus Lite（本地文件存储，无需 Docker）
- 关键词检索：Milvus Keyword Retriever
- 记忆：Shelve 持久化存储
- Embedding：阿里云百炼 API（兼容 OpenAI 接口）
- LLM：阿里云百炼 API（qwen-turbo）

**环境配置**

创建 `.env` 文件：

```
OPENAI_API_KEY=your_api_key_here
OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_EMBEDDING_MODEL=text-embedding-v3
OPENAI_CHAT_MODEL=qwen-turbo
```

**快速开始**

1. 安装依赖：
```powershell
python -m pip install -e .
pip install milvus_lite
```

2. 运行测试：
```powershell
pytest
```

3. 启动 Streamlit 界面（推荐）：
```powershell
streamlit run ragforge/src/ragforge/ui.py --server.port 8501
```

4. 启动 FastAPI 服务：
```powershell
python -m ragforge.serving --host 0.0.0.0 --port 8000
```

5. 使用 CLI：
```powershell
python -m ragforge.cli ingest path/to/doc.txt
python -m ragforge.cli ask "你的问题？"
```

**API 文档**

启动 FastAPI 服务后访问：
- Swagger UI：http://localhost:8000/docs
- 健康检查：`GET /health`
- 文档导入：`POST /ingest`
- 智能问答：`POST /ask`

**配置说明**

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| OPENAI_API_KEY | API Key | 无 |
| OPENAI_API_BASE | API 基础地址 | 无 |
| OPENAI_EMBEDDING_MODEL | 嵌入模型 | text-embedding-3-small |
| OPENAI_CHAT_MODEL | 聊天模型 | gpt-4o-mini |
| CHUNK_SIZE | 文档切分大小 | 800 |
| CHUNK_OVERLAP | 切分重叠大小 | 120 |
| DEFAULT_TOP_K | 检索数量 | 8 |
| RERANK_TOP_K | 重排序数量 | 5 |

**注意事项**
- Milvus Lite 数据存储在 `./milvus.db`，无需 Docker
- 每次启动 Streamlit 都会重新初始化运行时
- FastAPI 服务支持 API Key 认证（`X-API-Key` 头）
