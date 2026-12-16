# 📚 企业学术知识库 RAG

Python + LangChain + ChromaDB：上传学术资料，按文本块检索，连续问答并查看有效来源。支持有文字层的 PDF、DOCX（含普通表格）、UTF-8 TXT 和 Markdown。扫描 PDF 需先 OCR。此仓库是单用户本地应用，不是多租户知识库。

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

已有配置时可用 `./run.sh`（Mac / Linux）或 `run.bat`（Windows）启动；首次只补齐基础环境，本地嵌入依赖仍需明确安装。测试无需个人密钥或模型权重。

## API 模式

停止使用**同一索引目录**的 Streamlit 后再启动本地 API，或为各自配置不同索引。两者不应同时写一个本地 Chroma：

```bash
python -m src.api
```

默认 `http://127.0.0.1:8000/api/docs`。设置 `API_KEY` 后，上传及问答都需 `Authorization: Bearer …`。

| 请求 | 行为 |
|---|---|
| `GET /health` | 向量库可用返回 200（空库也正常），不可用返回 503；生成密钥另列为是否已配置，不会发送模型请求来探活 |
| `POST /api/upload` | 表单 `files`；各文件报告状态、`chunks`（文档当前分块）和 `new_chunks`（本次新增）。单文件可附 `document_id` 更新；同名不自动覆盖 |
| `POST /api/query` | JSON 如 `{"question":"这篇论文用了什么方法？","top_k":4}`；返回带页码的实际引用。无有效标记时 `sources=[]`；空问题 422，模型或索引不可用 503 |

## 旧索引和更新

新版本默认使用 `data/chroma_v2`，不会打开或改写旧的 `data/chroma_db`。保留原始文件：导入上传只保存索引文本和元数据，不代替原件归档。

1. 需要保留旧库时，先停止写入，备份原件和旧向量库。
2. 用新目录重建：`CHROMA_PERSIST_DIR=./data/rebuilt python -m src.reindex ./data/raw` 先预览；确认目标是空目录、模型设置正确，再加 `--apply`。
3. 用合成样例和原件核对页码、文档数与检索结果，再修改 `.env` 的索引路径。若回退，保留这期间上传的原件以及旧版程序和旧索引，不要让旧程序写新版索引。旧 API 临时文件名无法可靠还原时请从原件重建。
4. 同一文件重复导入不增加数据。同名但内容不同默认为独立文档。选定已有文档更新时，只有写入成功后新版才生效；旧版分块不参与检索。网页没有全库删除按钮。

## Docker（仅网页）

Compose 只发布本机 8501，不启动 API。使用 OpenAI 嵌入时可直接 `docker compose up -d --build`（先配置 `.env`）；需要本地嵌入时可先设 `INSTALL_LOCAL_EMBEDDING=1` 构建含额外依赖的镜像。Compose 使用独立命名卷，不复用旧宿主机目录。容器探活只验证 Streamlit 服务，知识库状态以页面为准。不要在资料或权限未准备好时公开端口。

## 测试

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

集成测试覆盖实际网页入口和 HTTP 路由、四类文件、Chroma、会话隔离、真实引用与错误处理。语义模型换为本地确定性替身，**不等于验证真实模型的回答准确率或 Docker/生产部署**。

MIT 许可证。
