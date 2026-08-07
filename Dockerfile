# ============================================================
# 企业学术知识库 RAG 智能问答系统 — Docker 镜像
# ============================================================
# 构建:  docker build -t rag-academic-kb .
# 运行:  docker run -p 8501:8501 --env-file .env rag-academic-kb
# ============================================================

# ---- Stage 1: 构建依赖层 ----
FROM python:3.11-slim AS builder

# 系统依赖（chromadb 需要 sqlite3，pypdf 需要 libc）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 先复制依赖文件（利用 Docker 层缓存，源码变动不触发重装）
COPY requirements.txt .

# 安装 Python 依赖到临时目录
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt


# ---- Stage 2: 精简运行层 ----
FROM python:3.11-slim

# 系统运行时依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsqlite3-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 从构建层复制已安装的 Python 包
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# 复制项目源码（.dockerignore 排除不必要的文件）
COPY . .

# 创建挂载目录（运行时通过 volume 覆盖）
RUN mkdir -p /app/data/raw /app/data/chroma_db /app/logs

# 暴露端口
# 8501 — Streamlit 前端
# 8000 — 预留 FastAPI 后端
EXPOSE 8501 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# 启动命令
CMD ["streamlit", "run", "app.py", "--server.headless", "true", "--server.port", "8501", "--server.address", "0.0.0.0"]
