# 📚 企业学术知识库 RAG 智能问答系统

基于 **LangChain + ChromaDB + Streamlit** 构建的企业级学术文档检索增强生成（RAG）智能问答平台。支持 PDF、DOCX、TXT、Markdown 多种格式，提供本地持久化向量存储、语义检索、BGE 重排序、多轮对话记忆，以及标准 HTTP API 接口。

---

## 核心能力

| 能力 | 说明 |
|------|------|
| 📄 多格式文档解析 | PDF / DOCX / TXT / Markdown，递归字符分块，自动去重 |
| 🔍 语义向量检索 | ChromaDB 本地持久化，OpenAI 或本地 BGE 嵌入可选 |
| 🎯 BGE 重排序 | 先粗排后精排，显著提升检索精度（可选启用） |
| 🧠 多轮对话记忆 | 可配置窗口大小，上下文感知的连续问答 |
| 💬 流式问答 | 逐字输出 + 来源引用标注，学术格式五段式回答 |
| 🔌 HTTP API | FastAPI 提供 `/health`、`/api/upload`、`/api/query`，含鉴权和限流 |
| 🐳 一键部署 | Docker Compose 编排，Streamlit + FastAPI 双服务，数据持久化 |
| 🛡️ 健壮性 | 自定义异常体系、降级兜底、按天日志轮转、配置校验 |

---

## 技术架构

```
┌─────────────────────────────────────────────────────────┐
│                     前端接入层                            │
│  Streamlit UI (:8501)  │  FastAPI (:8000)  │  curl/SDK  │
├─────────────────────────────────────────────────────────┤
│                     业务逻辑层                            │
│  rag_engine.py          reranker.py       exceptions.py │
│  (检索→重排→生成→引用)    (BGE Reranker)    (9种异常类)   │
├─────────────────────────────────────────────────────────┤
│                     数据层                                │
│  vector_store.py        document_loader.py  ChromaDB     │
│  (嵌入+去重+检索)        (加载+分块+元数据)   (本地持久化)  │
├─────────────────────────────────────────────────────────┤
│                     模型层                                │
│  OpenAI GPT / Claude  │  OpenAI Embedding / BGE Local   │
└─────────────────────────────────────────────────────────┘
```

**数据流**：`文档上传 → 递归分块 → 向量嵌入 → ChromaDB → 语义检索 → BGE 重排序 → LLM 生成 → 流式输出 → 引用来源标注`

---

## 功能特性清单

### 已实现

- [x] PDF / DOCX / TXT / Markdown 文档解析与递归字符分块
- [x] SHA256 内容去重，避免重复入库
- [x] ChromaDB 本地持久化向量存储
- [x] OpenAI 嵌入 / 本地 BGE 嵌入双模式
- [x] 语义相似度检索 + BGE Reranker 精排（可选）
- [x] 多轮对话记忆窗口（0–20 轮可调）
- [x] 流式逐字输出 + 学术结构化回答（五段式）
- [x] 引用来源自动标注（文件名、页码、原文片段）
- [x] Streamlit 聊天式 Web 界面
- [x] FastAPI HTTP API（健康检查、上传、问答）
- [x] Bearer Token 接口鉴权 + slowapi 限流
- [x] Docker Compose 一键部署，数据卷持久化
- [x] 自定义异常体系 + 降级兜底
- [x] 配置启动校验（Key 格式、数值范围）
- [x] 日志按天轮转（控制台 + 文件双输出）
- [x] 50 个单元测试，覆盖核心模块

---

## 快速开始

### 环境要求

- Python ≥ 3.10
- OpenAI API Key（[获取地址](https://platform.openai.com/api-keys)）

### 本地启动

```bash
# 1. 克隆并进入项目
cd data

# 2. 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置密钥
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY

# 5. 启动
streamlit run app.py
# 浏览器访问 http://localhost:8501
```

或使用一键脚本：

```bash
./run.sh        # Mac / Linux
run.bat         # Windows
```

---

## Docker 部署

```bash
# 1. 配置密钥
cp .env.example .env && vim .env

# 2. 一键启动（Streamlit + API）
docker compose up -d

# 3. 访问
open http://localhost:8501          # Streamlit
open http://localhost:8000/api/docs  # API 文档
```

**常用命令**：

```bash
docker compose logs -f          # 查看日志
docker compose ps               # 查看状态
docker compose down             # 停止（数据保留）
docker compose build --no-cache # 重新构建
```

---

## API 接口

### 启动

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### 鉴权

| 配置 | 行为 |
|------|------|
| `API_KEY` 为空 | 鉴权关闭 |
| `API_KEY` 已设置 | 请求需带 `Authorization: Bearer <key>` |

### 接口

```bash
# 健康检查
curl http://localhost:8000/health

# 文档上传（批量）
curl -X POST http://localhost:8000/api/upload \
  -H "Authorization: Bearer my-key" \
  -F "files=@paper1.pdf" -F "files=@paper2.pdf"

# RAG 问答
curl -X POST http://localhost:8000/api/query \
  -H "Authorization: Bearer my-key" \
  -H "Content-Type: application/json" \
  -d '{"question": "这篇论文的核心方法是什么？", "top_k": 4}'
```

详细文档：`http://localhost:8000/api/docs`（Swagger UI）

---

## 项目结构

```
data/
├── config/                         # 配置管理
│   ├── __init__.py                 # 向后兼容导入层
│   └── settings.py                 # ★ 全局 Config 单例 + 启动校验
├── data/
│   ├── raw/                        # 原始文档（上传 / 挂载保存）
│   └── chroma_db/                  # ChromaDB 向量库（gitignore）
├── docs/
│   └── configuration.md            # ★ 环境变量完整说明
├── src/                            # 核心代码
│   ├── exceptions.py               # 9 种自定义异常 + friendly_error()
│   ├── document_loader.py          # 文档加载与递归分块
│   ├── vector_store.py             # 向量存储（双模式嵌入 + SHA256 去重）
│   ├── reranker.py                 # BGE Reranker 重排序
│   ├── rag_engine.py               # RAG 引擎（检索 + 流式生成 + 引用解析）
│   └── api.py                      # FastAPI 接口（鉴权 + 限流）
├── tests/                          # 单元测试（50 个用例）
│   ├── conftest.py
│   ├── test_document_loader.py
│   ├── test_vector_store.py
│   └── test_rag_engine.py
├── app.py                          # ★ Streamlit 前端入口
├── Dockerfile                      # 多阶段 Docker 构建
├── docker-compose.yml              # Docker Compose 编排
├── .dockerignore
├── requirements.txt
├── .env.example                    # 环境变量模板
├── run.sh / run.bat               # 一键启动脚本
├── CHANGELOG.md                    # 版本迭代记录
├── .gitignore
└── README.md                       # 本文件
```

---

## 常见问题

### Q: 启动报 "OPENAI_API_KEY 未配置"

编辑 `.env`，填入 `OPENAI_API_KEY=sk-...`。如果使用本地嵌入模型，设置 `EMBEDDING_PROVIDER=local` 可跳过嵌入 API Key，但 LLM 仍需密钥。

### Q: ChromaDB 初始化失败

- 检查 `data/chroma_db/` 目录是否存在且可写
- 尝试删除该目录后重启（⚠️ 会丢失已入库文档）
- Docker 部署时确保该目录已挂载

### Q: 重排序不可用

确保 `USE_RERANK=true` 且已安装 FlagEmbedding：`pip install FlagEmbedding`。若加载失败，系统自动回退到普通检索，不影响问答流程。

### Q: 如何切换为本地嵌入模型？

在 `.env` 中设置：
```ini
EMBEDDING_PROVIDER=local
LOCAL_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
```
首次启动会自动下载模型（约 100 MB），后续离线可用。

### Q: Docker 中如何持久化数据？

`docker-compose.yml` 已将 `data/raw/`、`data/chroma_db/`、`logs/` 挂载到宿主机。`docker compose down` 不删除数据，`docker compose down -v` 才会清除。

### Q: API 限流如何调整？

修改 `.env` 中 `API_RATE_LIMIT`，格式：`次数/时间单位`。如 `100/minute`、`1000/hour`。设为 `100000/minute` 可基本关闭限流。

### Q: 上传文件支持哪些格式？

PDF、DOCX、TXT、Markdown（`.md`）。文件大小无硬限制，但建议单文件 < 50 MB。

### Q: 运行测试

```bash
python3 -m pytest tests/ -v
```

---

## 配置参考

详见 [docs/configuration.md](docs/configuration.md)，涵盖所有 20+ 个环境变量的含义、默认值和典型场景配置。

---

## 版本历史

详见 [CHANGELOG.md](CHANGELOG.md)。

---

## License

MIT
