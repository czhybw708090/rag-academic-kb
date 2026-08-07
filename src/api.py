"""
FastAPI 接口模块

提供标准 HTTP API，支持文档上传、RAG 问答、健康检查。
鉴权：通过 ``API_KEY`` 环境变量配置，请求时携带 ``Authorization: Bearer <key>``。
限流：基于 slowapi，默认 30 次/分钟（可通过 ``API_RATE_LIMIT`` 配置）。

启动方式:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

import time
import tempfile
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Depends, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from config import config
from src.document_loader import load_single_file
from src.vector_store import init_vector_store, add_documents_to_store
from src.rag_engine import generate_answer

# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------
logger = logging.getLogger("api")

# ---------------------------------------------------------------------------
# 应用初始化
# ---------------------------------------------------------------------------

app = FastAPI(
    title="企业学术知识库 RAG 智能问答 API",
    description="基于 LangChain + ChromaDB 的学术文档检索增强生成接口",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

# CORS — 允许前端跨域调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# 鉴权
# ---------------------------------------------------------------------------
security = HTTPBearer(auto_error=False)

AUTH_ENABLED = bool(config.API_KEY)

SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md"}


def verify_api_key(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> bool:
    """验证请求中的 API Key。

    若未配置 API_KEY（即鉴权关闭），所有请求放行。
    若已配置，则要求 Header 中携带 ``Authorization: Bearer <key>``。
    """
    if not AUTH_ENABLED:
        return True
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少鉴权信息。请在 Header 中添加 Authorization: Bearer <your-api-key>",
        )
    if credentials.credentials != config.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API Key 无效。",
        )
    return True


# ---------------------------------------------------------------------------
# 限流
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address, default_limits=[config.API_RATE_LIMIT])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ---------------------------------------------------------------------------
# 启动事件
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event() -> None:
    """应用启动时初始化向量库。"""
    logger.info("═" * 50)
    logger.info("FastAPI 服务启动中...")
    logger.info("配置摘要:\n%s", config.display())
    try:
        init_vector_store()
        logger.info("✔ 向量库初始化完成")
    except Exception as exc:
        logger.error("向量库初始化失败: %s", exc)

# ---------------------------------------------------------------------------
# Pydantic 模型
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """问答请求体。"""
    question: str = Field(..., description="用户问题", min_length=1, max_length=5000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20, description="检索数量（默认使用配置值）")


class SourceItem(BaseModel):
    """引用来源。"""
    index: int = Field(..., description="来源编号")
    source: str = Field(..., description="文件名")
    page: Optional[int] = Field(default=None, description="页码")
    snippet: str = Field(..., description="文本片段（前200字符）")


class QueryResponse(BaseModel):
    """问答响应体。"""
    answer: str = Field(..., description="回答正文")
    sources: List[SourceItem] = Field(default_factory=list, description="引用来源列表")
    elapsed_seconds: float = Field(..., description="处理耗时（秒）")
    status: str = Field(..., description="状态：success / error")
    error: Optional[str] = Field(default=None, description="错误描述")


class UploadResponse(BaseModel):
    """上传响应体。"""
    filename: str = Field(..., description="文件名")
    chunks: int = Field(..., description="产生的文本块数量")
    status: str = Field(..., description="状态：ok / error")
    message: Optional[str] = Field(default=None, description="错误信息")


class HealthResponse(BaseModel):
    """健康检查响应体。"""
    status: str = Field(..., description="服务状态")
    version: str = Field(..., description="API 版本")
    kb_documents: int = Field(default=0, description="知识库文档数")
    kb_chunks: int = Field(default=0, description="知识库文本块数")
    uptime_seconds: float = Field(..., description="服务运行时长")


# ---------------------------------------------------------------------------
# 启动时间
# ---------------------------------------------------------------------------
_START_TIME = time.time()


def _kb_stats() -> Dict[str, int]:
    """获取知识库统计。"""
    try:
        store = init_vector_store()
        result = store.get()
        metadatas = result.get("metadatas") or [] if result else []
        chunk_count = len(metadatas)
        sources: set = set()
        for meta in metadatas:
            if meta and meta.get("source"):
                sources.add(meta["source"])
        return {"documents": len(sources), "chunks": chunk_count}
    except Exception:
        return {"documents": 0, "chunks": 0}


# ===================================================================
# 接口
# ===================================================================

@app.get("/health", response_model=HealthResponse, tags=["系统"])
@limiter.limit("10/minute")
async def health_check(request=None) -> HealthResponse:
    """健康检查接口。

    返回服务状态、知识库统计和运行时长。无需鉴权。
    """
    stats = _kb_stats()
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        kb_documents=stats["documents"],
        kb_chunks=stats["chunks"],
        uptime_seconds=round(time.time() - _START_TIME, 1),
    )


@app.post("/api/upload", response_model=List[UploadResponse], tags=["文档"])
@limiter.limit("10/minute")
async def upload_documents(
    files: List[UploadFile] = File(..., description="学术文档（PDF/DOCX/TXT/MD）"),
    _auth: bool = Depends(verify_api_key),
    request=None,
) -> List[UploadResponse]:
    """文档上传接口 — 支持单文件或批量上传。

    上传的文档将自动解析分块并写入向量库。

    Args:
        files: 一个或多个文档文件。

    Returns:
        每个文件的处理结果列表。
    """
    results: List[UploadResponse] = []

    for file in files:
        # 校验扩展名
        ext = Path(file.filename or "unknown").suffix.lower()
        if ext not in SUPPORTED_EXTS:
            results.append(UploadResponse(
                filename=file.filename or "unknown",
                chunks=0,
                status="error",
                message=f"不支持的文件格式 '{ext}'。支持: {', '.join(sorted(SUPPORTED_EXTS))}",
            ))
            continue

        # 保存临时文件
        tmp_path = None
        try:
            content = await file.read()
            with tempfile.NamedTemporaryFile(
                suffix=ext, delete=False, dir=config.RAW_DIR
            ) as tmp:
                tmp.write(content)
                tmp_path = Path(tmp.name)

            # 加载分块
            chunks = load_single_file(str(tmp_path))

            # 写入向量库
            add_documents_to_store(chunks)

            logger.info("API 上传: %s → %d 块", file.filename, len(chunks))
            results.append(UploadResponse(
                filename=file.filename or "unknown",
                chunks=len(chunks),
                status="ok",
            ))

        except Exception as exc:
            logger.error("API 上传失败 '%s': %s", file.filename, exc)
            results.append(UploadResponse(
                filename=file.filename or "unknown",
                chunks=0,
                status="error",
                message=str(exc),
            ))
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    return results


@app.post("/api/query", response_model=QueryResponse, tags=["问答"])
@limiter.limit(config.API_RATE_LIMIT)
async def query(
    body: QueryRequest,
    _auth: bool = Depends(verify_api_key),
    request=None,
) -> QueryResponse:
    """RAG 问答接口。

    提交学术问题，返回结构化回答（含引用来源和处理耗时）。

    Args:
        body: 问答请求体，包含 question 和可选 top_k。

    Returns:
        结构化回答结果。

    Example:
        ```bash
        curl -X POST http://localhost:8000/api/query \\
          -H "Authorization: Bearer your-api-key" \\
          -H "Content-Type: application/json" \\
          -d '{"question": "这篇论文的核心方法是什么？"}'
        ```
    """
    if config.USE_RERANK and body.top_k:
        original_top_k = config.TOP_K
        config.TOP_K = body.top_k

    try:
        result = generate_answer(body.question)

        # 转换来源格式
        sources = [
            SourceItem(
                index=s["index"],
                source=s["source"],
                page=s.get("page"),
                snippet=s.get("snippet", ""),
            )
            for s in result.get("sources", [])
        ]

        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            elapsed_seconds=round(result.get("elapsed_seconds", 0), 2),
            status=result.get("status", "success"),
            error=result.get("error"),
        )
    except Exception as exc:
        logger.error("API 问答异常: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"问答处理失败: {exc}",
        )

# ---------------------------------------------------------------------------
# 独立启动入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=False,
    )
