# 📚 企业学术知识库 RAG

Python + LangChain + ChromaDB：上传学术资料，按文本块检索，连续提问并查看可逐字核对的原文摘录。支持有文字层的 PDF、DOCX（含普通表格）、UTF-8 TXT 和 Markdown。扫描 PDF 需先 OCR。此仓库是单用户本地应用，不是多租户知识库。

## 本地启动

建议 Python 3.12。**从仓库根目录**（可以看到 `app.py`）执行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-local.txt
cp .env.example .env
# 默认 DeepSeek 生成 + 本地 BGE 嵌入，填写 DEEPSEEK_API_KEY。
python -m streamlit run app.py
```

网页：`http://127.0.0.1:8501`。如果直接用 OpenAI 做嵌入，装 `requirements.txt` 即可，并在 `.env` 设置 `EMBEDDING_PROVIDER=openai` 与 `OPENAI_API_KEY`。生成模型和嵌入可分开选。若选择 OpenAI 生成，再设置 `LLM_PROVIDER=openai` 与 `OPENAI_MODEL`。本地模型首次加载可能需要联网下载并占用额外磁盘；BGE 重排是可选依赖，不安装也可检索。详见[配置说明](docs/configuration.md)。

已有配置时可用 `./run.sh`（Mac / Linux）或 `run.bat`（Windows）启动；首次创建虚拟环境时默认安装本地 BGE 依赖；已有仅含基础依赖的环境不会被脚本覆盖，可在该环境手动运行 `python -m pip install -r requirements-local.txt`。测试无需个人密钥或模型权重。

## API 模式

停止使用**同一索引目录**的 Streamlit 后再启动本地 API，或为各自配置不同索引。两者不应同时写一个本地 Chroma：

```bash
python -m src.api
```

默认 `http://127.0.0.1:8000/api/docs`。设置 `API_KEY` 后，上传及问答都需 `Authorization: Bearer …`。

| 请求 | 行为 |
|---|---|
| `GET /health` | 空库或活动分块全部可读时返回 200；索引恢复不完整、存储不可用或配置错误时返回 503 并给出指引。生成密钥另列为是否已配置，不会发送模型请求来探活 |
| `POST /api/upload` | 表单 `files`；各文件报告状态、`chunks`（文档当前分块）和 `new_chunks`（本次新增）。单文件可附 `document_id` 更新；同名不自动覆盖 |
| `POST /api/query` | JSON 如 `{"question":"这篇论文用了什么方法？","top_k":4}`；返回核验过的原文摘录和页码。证据不足时 `citation_status=no_evidence, sources=[]`；空问题 422，模型或索引不可用 503 |

## 追问和来源

- 默认混合向量相似度与 BM25 关键词检索，再按候选排名和术语覆盖重排。明确的论文名或缩写优先在识别出的论文内查；查多篇时给每篇预留候选。文件标题、缩写或重名结果不明确时，应补充全名。已安装可选 BGE 重排器时还可以启用神经重排。
- 新导入的 PDF 除正文还尝试保留有文字层的数字表格同行内容与页码；不会自动推断列含义。旧索引可以打开，但要补充 PDF 标题和表格布局请从原文件重建到新目录。扫描件和复杂图表仍需核查原文。
- 网页只在问题明显依赖前文（如「那它要放多久？」）时，借用同一会话、记忆窗口内最近的明确主题做检索；独立的新问题不沿用旧主题。窗口之内没有明确对象会提示补充，不猜测。API 仍默认单轮；单轮请直接写出对象。
- 生成模型只选择原文，系统逐字校验后才展示，并附上实际节选、文件名和 PDF 页码。它不会提前输出模型的草稿，也不会把生成的概述标成已核实。数字和单位、识别出的指标限定、已识别的比较对象缺证据时明确提示。
- 字面核验不证明资料本身正确，也不保证回答语义完整；改写、跨语言或需要综合推理的问题可能保守漏答。请打开原文核对上下文。

## 旧索引和更新

新版本默认使用 `data/chroma_v2`，不会打开或改写旧的 `data/chroma_db`。保留原始文件：导入上传只保存索引文本和元数据，不代替原件归档。

1. 需要保留旧库时，先停止写入，备份原件和旧向量库。
2. 用新目录重建：`CHROMA_PERSIST_DIR=./data/rebuilt python -m src.reindex ./data/raw` 先预览；确认目标是空目录、模型设置正确，再加 `--apply`。
3. 用合成样例和原件核对页码、文档数与检索结果，再修改 `.env` 的索引路径。若回退，保留这期间上传的原件以及旧版程序和旧索引，不要让旧程序写新版索引。旧 API 临时文件名无法可靠还原时请从原件重建。
4. 恢复时请先停止 Streamlit 和 API，再把**同一份备份的整个索引目录**恢复到一个新目录。必须同时包含 `rag_catalog.sqlite3`、`chroma.sqlite3` 和原有的 Chroma 子目录，不要混用不同时间的副本。启动后先核对 `/health`（API）或网页中的文档数，再检索一条已知内容。如果提示索引不完整，保持原目录不动，恢复完整备份或从原文档重建；不要勉强向残缺目录继续导入。
5. 同一文件重复导入不增加数据。同名但内容不同默认为独立文档。选定已有文档更新时，只有写入成功后新版才生效；旧版分块不参与检索。网页没有全库删除按钮。

## Docker（仅网页）

Docker Compose 2.24.1+，仅在本机 `127.0.0.1:8501` 暴露网页，不启动 API。默认镜像已包含 CPU 版 PyTorch 和本地 BGE 所需依赖：

```bash
docker compose up -d --build
```

首次打开网页时会下载公开 BGE 权重，建议预留磁盘空间；缓存和知识库分别存于独立命名卷，不会读取旧宿主机目录。没有 `.env` 也能启动并用默认 BGE 导入资料；问答需把 `.env.example` 复制为 `.env`，私下填写相应生成模型密钥，再执行 `docker compose up -d`。如果本地模型不能联网，可挂载已下载的模型目录并把 `LOCAL_EMBEDDING_MODEL` 指向容器内的目录，然后重新启动。

若**明确选择**用 OpenAI 做嵌入，可在 `.env` 设置 `EMBEDDING_PROVIDER=openai`、`OPENAI_API_KEY` 与 `INSTALL_LOCAL_EMBEDDING=0`，再构建较小的镜像。不要直接用不同的嵌入模型打开已有索引；请为新模型使用单独的 Compose 项目和新索引。重排依赖不在默认镜像内。容器健康状态只验证网页服务在监听，不代表知识库已就绪；向量库是否可用请看页面，API 模式则查看 `/health`。

## 测试

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

集成测试覆盖实际网页入口和 HTTP 路由、四类文件、Chroma、会话隔离、引用复核、追问范围与错误处理。语义模型换为本地确定性替身，**不等于验证真实模型的回答准确率或 Docker/生产部署**。

MIT 许可证。
