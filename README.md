# RAGForge - 智能问答系统

基于 RAG（检索增强生成）技术的智能问答系统，支持本地 Milvus Lite 向量数据库存储，提供 Streamlit 可视化界面和 RESTful API。

## 功能特性

- 📁 **文档导入**：支持 .txt、.md、.pdf 格式文档导入，文件大小限制 50MB
- 💬 **智能问答**：基于知识库的问答，支持引用来源标注
- 🗄️ **本地存储**：使用 Milvus Lite，无需 Docker
- 🔒 **API 认证**：所有 API 端点支持 API Key 认证
- 💬 **会话管理**：多会话支持，可新建/切换/删除会话

## 快速启动

### 环境要求

- Python >= 3.10
- 操作系统：Windows / Linux / macOS

### 安装步骤

```bash
# 1. 进入项目目录
cd RAGForge

# 2. 创建虚拟环境
python -m venv venv

# 3. 激活虚拟环境
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# Windows Command Prompt
venv\Scripts\activate.bat
# Linux/macOS
source venv/bin/activate

# 4. 安装依赖
pip install -e .
pip install milvus_lite
```

### 配置环境变量

创建 `.env` 文件：

```env
# API Key (可选，用于 API 认证)
RAGFORGE_API_KEY=your-api-key

# 阿里云百炼配置
RAGFORGE_OPENAI_API_KEY=your-dashscope-key
RAGFORGE_OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
RAGFORGE_OPENAI_EMBEDDING_MODEL=text-embedding-v3
RAGFORGE_OPENAI_CHAT_MODEL=qwen-turbo
```

### 启动应用

```bash
# 启动 Streamlit 界面（推荐）
streamlit run ragforge/src/ragforge/ui.py --server.port 8501

# 启动 FastAPI 服务
python -m ragforge.serving --host 0.0.0.0 --port 8000
```

## API 文档

### 健康检查

```http
GET /health
```

**响应：**
```json
{
    "status": "healthy",
    "service": "ragforge"
}
```

### 文档导入

```http
POST /ingest
Content-Type: multipart/form-data
X-API-Key: your-api-key

file: <文件>
```

### 问答

```http
POST /ask
Content-Type: application/json
X-API-Key: your-api-key

{
    "user_id": "user123",
    "question": "如何使用这个系统？"
}
```

### 重新加载运行时

```http
POST /admin/reload
X-API-Key: your-api-key
```

## 配置说明

### 环境变量列表

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `RAGFORGE_API_KEY` | API 认证密钥 | 无 |
| `RAGFORGE_OPENAI_API_KEY` | 阿里云百炼 API 密钥 | 无 |
| `RAGFORGE_OPENAI_API_BASE` | 阿里云百炼 API 地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `RAGFORGE_OPENAI_EMBEDDING_MODEL` | 嵌入模型名称 | `text-embedding-v3` |
| `RAGFORGE_OPENAI_CHAT_MODEL` | 对话模型名称 | `qwen-turbo` |
| `RAGFORGE_CHUNK_SIZE` | 文档切分大小（字符数） | 800 |
| `RAGFORGE_CHUNK_OVERLAP` | 切分重叠大小（字符数） | 120 |

### 文件上传限制

- 最大文件大小：50MB
- 支持格式：.txt、.md、.pdf
- 文件类型校验：使用魔术数字验证

## 项目结构

```
RAGForge/
├── ragforge/
│   ├── src/
│   │   └── ragforge/
│   │       ├── __init__.py
│   │       ├── config.py       # 配置管理
│   │       ├── factory.py      # 运行时工厂
│   │       ├── interfaces.py   # 接口定义
│   │       ├── models.py       # 数据模型
│   │       ├── offline.py      # 离线组件（文档加载、向量化、向量存储）
│   │       ├── online.py       # 在线组件（检索、生成、记忆）
│   │       ├── serving.py      # FastAPI 服务
│   │       └── ui.py           # Streamlit 界面
│   └── tests/                  # 测试文件
├── .env                        # 环境变量配置
├── pyproject.toml              # 项目配置
└── README.md                   # 项目文档
```

## 使用说明

1. **初始化运行时**：在 Streamlit 界面点击"初始化运行时"按钮
2. **导入文档**：切换到"上传文档"标签页，上传文档并点击"开始导入"
3. **开始问答**：切换到"智能问答"标签页，输入问题即可获取回答
4. **管理会话**：在侧边栏创建、切换、删除会话

## 技术栈

- **框架**: FastAPI、Streamlit
- **向量数据库**: Milvus Lite
- **LLM**: 阿里云百炼（兼容 OpenAI API）
- **嵌入模型**: text-embedding-v3
- **语言**: Python 3.10+

## 许可证

MIT License
