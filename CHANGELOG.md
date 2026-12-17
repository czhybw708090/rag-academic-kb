# Changelog

本项目遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

---

## [1.3.0]

- 修复 FastAPI 请求对象注入错误，新增网页与 HTTP 回归测试。
- Word 使用已声明的解析依赖；导入结果跨页面重绘保留。
- 修正对话窗口、会话级检索选项和有效引用显示。
- 使用独立 v2 索引与活动版本目录，旧数据不自动迁移；见 README。
- Compose 明确只提供本机网页，API 独立运行；移除未隔离的网页清库与任意路径导入。
- 回答与索引的故障不再伪装成健康。生成配置与嵌入配置分离，默认不记录问题原文。

---

## [1.2.0] — 2026-08-07

### Added
- **FastAPI 接口**：新增 `src/api.py`，提供 `/health`、`/api/upload`、`/api/query` 标准 HTTP 接口
- **API 鉴权**：支持 Bearer Token 鉴权，通过 `API_KEY` 环境变量配置
- **接口限流**：基于 slowapi 的请求频率控制，默认 30 req/min
- **本地嵌入模型**：`EMBEDDING_PROVIDER=local` 支持 BAAI/bge-small-zh-v1.5 离线嵌入
- **Docker 容器化**：多阶段构建 Dockerfile + docker-compose.yml，支持一键部署
- **单元测试**：`tests/` 目录含 50 个测试用例，覆盖 document_loader、vector_store、rag_engine
- **自定义异常体系**：`src/exceptions.py` 定义 9 种语义化异常类，统一错误处理
- **配置校验**：启动时自动检查必填项、数值范围、Key 格式
- **日志按天轮转**：TimedRotatingFileHandler，保留 30 天

### Changed
- **日志系统升级**：控制台 + 文件双输出，统一格式
- **Prompt 优化**：学术写作规范版，五段式结构化输出
- **向量库重构**：支持 OpenAI / 本地双模式嵌入模型切换
- **文档完善**：README 重写、新增 docs/configuration.md、CHANGELOG.md

### Fixed
- 修复 ChromaDB 初始化在 API Key 为空时的崩溃问题
- 修复 `langchain.schema` → `langchain_core.documents` 导入路径迁移
- 修复 `_require_api_key` 函数定义顺序导致的 NameError
- 修复引用解析正则对非学术编号的误匹配

---

## [1.1.0] — 2026-08-06

### Added
- **BGE 重排序（Rerank）**：`src/reranker.py`，可选启用提升检索精度
- **多轮对话记忆**：`MEMORY_WINDOW` 配置项，侧边栏滑块 0-20 轮可调
- **批量文件夹导入**：侧边栏输入本地路径，递归扫描并导入所有支持文档
- **配置管理单例**：`config/settings.py` 统一管理，自动推导项目根目录

### Changed
- **RAG 引擎重构**：由 LangChain RetrievalQA 改为手动编排（检索→重排序→LLM 生成→引用解析）
- **前端全面升级**：聊天式布局、流式逐字输出、引用来源折叠面板

### Fixed
- 修复 `_parse_citation_indices` 对学术格式回答的引用提取
- 修复侧边栏按钮在 API Key 缺失时的崩溃

---

## [1.0.0] — 2026-08-05

### Added
- **项目骨架**：Python + LangChain + ChromaDB + Streamlit
- **文档加载模块**：`src/document_loader.py`，支持 PDF / DOCX / TXT / MD
- **向量存储模块**：`src/vector_store.py`，SHA256 去重 + ChromaDB 持久化
- **RAG 引擎**：`src/rag_engine.py`，检索 + 流式生成 + 引用标注
- **Streamlit 前端**：`app.py`，文档上传、知识库管理、问答交互
- **环境变量管理**：`.env.example` + `config/__init__.py`
- **一键启动脚本**：`run.sh`（Mac/Linux）、`run.bat`（Windows）

### 可核对的 PDF 数字表格与跨论文证据

数字表格与跨文档问答：文本型 PDF 的部分编号数字表格可保留原始表头、行和数值。明确给出文档、表号、列指标和行条件可提高可核对性；无法唯一对齐、单元格缺失或同名表含糊时不猜测。扫描、复杂跨页格表及图片内数据仍需单独处理。带定量字段的跨文档问题分别核对每篇原文；少一篇不会将部分摘录显示为完整答案。同名方法跨文档建议补充文件名。旧索引须重导原 PDF 或在新目录重建后才会补齐新表格/别名；旧索引不做自动或破坏性迁移。
