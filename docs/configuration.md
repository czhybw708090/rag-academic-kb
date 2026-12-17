# 配置

从项目根目录的 `.env.example` 复制为 `.env`。显式导出的环境变量优先于 `.env`。修改模型参数后重启进程。

| 项目 | 默认与注意事项 |
|---|---|
| 生成模型 | `LLM_PROVIDER=deepseek`：设置 `DEEPSEEK_API_KEY`，默认 `DEEPSEEK_MODEL=deepseek-flash`；`LLM_PROVIDER=openai`：设置 `OPENAI_API_KEY`，选择 `OPENAI_MODEL`，未设置时兼容非 DeepSeek 的旧 `LLM_MODEL`，否则用 `gpt-4o-mini` |
| 嵌入 | `EMBEDDING_PROVIDER=local`：先装 `requirements-local.txt`，默认 `BAAI/bge-small-zh-v1.5`。首次需模型缓存或下载；`openai` 模式需要 `OPENAI_API_KEY` |
| Chroma | 新索引默认 `./data/chroma_v2`；变更嵌入模型或分块设置必须建新索引。文件系统目录由一个运行中的 UI 或 API 进程使用 |
| 分块 | `CHUNK_SIZE=1000`，`CHUNK_OVERLAP=200`，重叠必须小于块大小 |
| 检索 | `TOP_K=4`（1–20），`RERANK_PREFETCH_K=20`。`USE_RERANK=false`，可另装 `requirements-rerank.txt`；可选神经重排不可用时仍使用向量/BM25 融合与术语覆盖排序；超过 20,000 个活跃分块时回到向量检索 |
| 记忆 | `MEMORY_WINDOW=6`（0–20），0 不使用历史。网页仅对明显依赖前文的追问取同会话窗口内最近主题，API 默认单轮 |
| API | `API_KEY` 可用于可信本地客户端。默认监听回环地址，`API_PORT=8000`，`API_RATE_LIMIT=30/minute` 为问答限额，上传和健康查询各 10/minute |
| 上传 | `MAX_FILE_MB=20`、`MAX_BATCH_FILES=10` 为应用限制。Streamlit 还有 `.streamlit/config.toml` 中的服务器限制；提高限额需同时检查代理和服务器内存 |
| 日志 | `LOG_LEVEL=INFO`，使用进程标准日志，不输出问题正文或密钥；原有日志不更动 |

本地嵌入不等于全程离线。问答会向配置的远端模型提供商发送提问、检索片段和相关的前序用户问题；请使用有权处理的文档。默认不做跨站开放，API Bearer Token 也不构成完整的多人知识库隔离。

`deepseek-chat` 和 `deepseek-reasoner` 已从 DeepSeek 官方接口退役。升级已有配置时，在本机的 `.env` 把 `DEEPSEEK_MODEL` 改为 `deepseek-flash` 并重启；不会自动修改已有 `.env`，也不替换非官方服务器上的同名模型。配置真实密钥时只在本机设置，不提交 Git 或发送给他人。[官方公告](https://api-docs.deepseek.com/news/news260424/) · [当前模型](https://api-docs.deepseek.com/quick_start/pricing/)

OpenAI 的 `gpt-4o-mini` 已弃用，官方计划于 2027 年 1 月 14 日下线；迁移前请明确设置账户支持的 `OPENAI_MODEL`，并单独验证请求与用量。新版不自动替你切换付费模型。[官方退役清单](https://developers.openai.com/api/docs/deprecations)


## 启动和恢复提示

Docker 和一键脚本默认安装本地 BGE 依赖；只有明确选择 OpenAI 嵌入时才应使用较小的依赖组。首次加载本地模型只需公开权重，不需要生成模型密钥；本地模型未加载会显示安装、联网或离线权重路径的操作提示。Docker 网页探活与 API 的知识库就绪检查含义不同。

索引是整个目录，不是单独的 SQLite 文件。停止运行后对目录做一致快照，并恢复到独立目录或卷，保留原始资料及旧索引。就绪检查核对目录清单所指向的活动版本分块，不把失败写入留下的非活动版本算成有效数据。残缺副本不能继续运行；请恢复完整快照，或使用原文档重建到新目录。

论文名称及表格排版视图只在导入新的 PDF／从原文重建时补充，不能从旧索引还原。必要时人工核对表头、指标单位和 PDF 页码。
