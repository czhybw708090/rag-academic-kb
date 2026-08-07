# 配置说明

本文档详解所有环境变量的含义、可选值和默认值。配置文件为项目根目录的 `.env`（从 `.env.example` 复制）。

---

## 快速配置

```bash
cp .env.example .env
# 编辑 .env，至少填入 OPENAI_API_KEY
```

---

## 必填项

| 变量 | 说明 | 示例值 |
|------|------|--------|
| `OPENAI_API_KEY` | OpenAI API 密钥。如果 `EMBEDDING_PROVIDER=local` 则此项非必填，但 LLM 调用仍需要。 | `sk-proj-abc123...` |

> **提示**：如果仅使用本地嵌入模型（`EMBEDDING_PROVIDER=local`）且不调用 LLM，可暂不填写。

---

## 模型选择

| 变量 | 默认值 | 可选值 | 说明 |
|------|--------|--------|------|
| `EMBEDDING_PROVIDER` | `openai` | `openai` / `local` | 嵌入模型提供方。`openai` 调用 OpenAI API（需密钥），`local` 使用 HuggingFace 本地模型（离线可用） |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | 任意 OpenAI 嵌入模型名 | 仅 `EMBEDDING_PROVIDER=openai` 时生效 |
| `LOCAL_EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | HuggingFace 模型 ID | 仅 `EMBEDDING_PROVIDER=local` 时生效。推荐中文场景使用 `bge-small-zh-v1.5`，英文使用 `bge-small-en-v1.5` |
| `LLM_MODEL` | `gpt-3.5-turbo` | `gpt-3.5-turbo` / `gpt-4o` / `gpt-4o-mini` 等 | 大语言模型，影响回答质量和成本 |
| `ANTHROPIC_API_KEY` | （空） | — | Anthropic API 密钥，后续支持 Claude 模型时使用 |

### 嵌入模型 Provider 对比

| 维度 | `openai` | `local` |
|------|----------|---------|
| 需要密钥 | ✅ OPENAI_API_KEY | ❌ 无需 |
| 需要联网 | ✅ | ❌（首次下载模型除外） |
| 速度 | 快（API 调用） | 取决于本地硬件 |
| 模型大小 | — | ~100 MB |
| 适用场景 | 生产环境、高质量 | 离线环境、数据隐私 |

---

## ChromaDB

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | 向量数据库持久化路径。Docker 部署时应设为容器内路径（如 `/app/data/chroma_db`） |

---

## RAG 检索参数

| 变量 | 默认值 | 范围 | 说明 |
|------|--------|------|------|
| `TOP_K` | `4` | 1–50 | 最终返回的文本块数量。值越大上下文越丰富，但 Token 消耗增加 |
| `CHUNK_SIZE` | `1000` | 100–8000 | 文档分块大小（字符数）。学术论文建议 800–1500 |
| `CHUNK_OVERLAP` | `200` | 0–CHUNK_SIZE | 相邻块重叠字符数。防止关键信息被切断 |

---

## 重排序（Rerank）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `USE_RERANK` | `false` | 是否启用 BGE Reranker。`true`/`1`/`yes` 启用。启用后检索精度提升，但首次加载模型需时间 |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranker 模型 ID。也支持 `BAAI/bge-reranker-base`、`BAAI/bge-reranker-large` |
| `RERANK_PREFETCH_K` | `20` | 预取数量。先从向量库粗排取 N 条，再精排至 TOP_K |

---

## 对话记忆

| 变量 | 默认值 | 范围 | 说明 |
|------|--------|------|------|
| `MEMORY_WINDOW` | `6` | 0–20 | 保留的最近对话轮数。`0` 表示无记忆，每问独立处理 |

---

## API 服务

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `API_KEY` | （空） | FastAPI 鉴权密钥。为空则不启用鉴权，所有请求放行 |
| `API_HOST` | `0.0.0.0` | FastAPI 监听地址 |
| `API_PORT` | `8000` | FastAPI 监听端口 |
| `API_RATE_LIMIT` | `30/minute` | 接口限流策略。格式：`次数/时间单位`（如 `100/hour`、`10/second`） |

---

## 日志

| 变量 | 默认值 | 可选值 | 说明 |
|------|--------|--------|------|
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` | 日志级别。开发调试时可设为 `DEBUG` |
| `LOG_FILE` | `logs/rag_system.log`（自动推导） | 任意路径 | 日志文件路径。Docker 中挂载到 `/app/logs/` |

---

## 典型配置场景

### 场景一：全 OpenAI 云端部署

```ini
OPENAI_API_KEY=sk-...
EMBEDDING_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
USE_RERANK=true
API_KEY=my-production-key
```

### 场景二：本地离线部署（仅嵌入本地化）

```ini
EMBEDDING_PROVIDER=local
LOCAL_EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
OPENAI_API_KEY=sk-...   # LLM 仍需要
LLM_MODEL=gpt-3.5-turbo
API_KEY=                # 留空关闭鉴权
```

### 场景三：开发调试

```ini
OPENAI_API_KEY=sk-...
LOG_LEVEL=DEBUG
TOP_K=6
MEMORY_WINDOW=10
API_KEY=                # 开发阶段无需鉴权
```
