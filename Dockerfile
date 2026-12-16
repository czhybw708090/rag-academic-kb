FROM python:3.12-slim
WORKDIR /app

ARG INSTALL_LOCAL_EMBEDDING=0
RUN groupadd --system rag && useradd --system --gid rag --create-home rag
COPY requirements.txt requirements-local.txt ./
RUN if [ "$INSTALL_LOCAL_EMBEDDING" = "1" ]; then \
      python -m pip install --no-cache-dir -r requirements-local.txt; \
    else \
      python -m pip install --no-cache-dir -r requirements.txt; \
    fi
COPY --chown=rag:rag . .
RUN mkdir -p /app/data/chroma_v2 && chown -R rag:rag /app/data/chroma_v2

USER rag
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)"
CMD ["streamlit", "run", "app.py", "--server.headless=true", "--server.address=0.0.0.0", "--server.port=8501"]
