"""FastAPI entry point for the single-owner local knowledge base."""
import hmac
import logging
import time
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from limits import parse as parse_rate_limit
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse

from config import config
from src.exceptions import RAGException
from src.rag_engine import generate_answer
from src.vector_store import ingest_file, kb_stats

logger = logging.getLogger(__name__)
app = FastAPI(title="企业学术知识库 RAG 智能问答 API", version="1.3.0",
              docs_url="/api/docs", redoc_url="/api/redoc")
class _UploadBodyLimit:
    """Bound bytes read by the multipart parser, before files reach the endpoint."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/api/upload":
            return await self.app(scope, receive, send)
        maximum = (config.MAX_FILE_MB * config.MAX_BATCH_FILES + 1) * 1024**2
        total = 0
        length = dict(scope.get("headers", [])).get(b"content-length", b"")
        if length.isdigit() and int(length) > maximum:
            return await JSONResponse({"detail": "上传请求超出总大小限制。"}, 413)(scope, receive, send)

        async def bounded_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > maximum:
                raise HTTPException(413, "上传请求超出总大小限制。")
            return message

        await self.app(scope, bounded_receive, send)


app.add_middleware(_UploadBodyLimit)
security = HTTPBearer(auto_error=False)
_START = time.monotonic()

try:
    parse_rate_limit(config.API_RATE_LIMIT)
    _query_limit = config.API_RATE_LIMIT
except (TypeError, ValueError):
    _query_limit = "30/minute"
    logger.warning("API_RATE_LIMIT 格式无效，已采用默认限制。请检查配置。")

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


def verify_api_key(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)):
    if not config.API_KEY:
        return
    if credentials is None or not hmac.compare_digest(
        credentials.credentials.encode(), config.API_KEY.encode()
    ):
        raise HTTPException(401, "需要有效的 API 密钥。", headers={"WWW-Authenticate": "Bearer"})


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_rerank: bool | None = None

    @field_validator("question")
    @classmethod
    def strip_question(cls, text):
        if not text.strip():
            raise ValueError("问题不能为空")
        return text.strip()


class SourceItem(BaseModel):
    index: int
    source: str
    page: int | None = None
    snippet: str = ""
    document_id: str | None = None
    rerank_score: float | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)
    elapsed_seconds: float
    status: str
    error: str | None = None
    citation_status: str | None = None


class UploadResponse(BaseModel):
    filename: str
    chunks: int
    status: str
    message: str | None = None
    new_chunks: int = 0
    document_id: str | None = None
    outcome: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    kb_documents: int = 0
    kb_chunks: int = 0
    uptime_seconds: float
    generation_configured: bool
    error: str | None = None


@app.get("/health", response_model=HealthResponse)
@limiter.limit("10/minute")
def health_check(request: Request, response: Response) -> HealthResponse:
    health = {"version": app.version, "uptime_seconds": round(time.monotonic() - _START, 1),
              "generation_configured": bool(config.generation_key)}
    try:
        config.validate(require_generation=False)
        stats = kb_stats(probe=True)
    except RAGException as exc:
        response.status_code = 503
        return HealthResponse(status="unavailable", error=exc.user_msg, **health)
    except Exception as exc:
        logger.warning("知识库就绪检查失败：%s", type(exc).__name__)
        response.status_code = 503
        return HealthResponse(status="unavailable", error="知识库或配置不可用。", **health)
    return HealthResponse(status="healthy", kb_documents=stats["documents"],
                          kb_chunks=stats["chunks"], **health)


@app.post("/api/upload", response_model=list[UploadResponse], dependencies=[Depends(verify_api_key)])
@limiter.limit("10/minute")
def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    document_id: str | None = Form(default=None, max_length=40),
) -> list[UploadResponse]:
    if len(files) > config.MAX_BATCH_FILES:
        raise HTTPException(413, f"每批最多上传 {config.MAX_BATCH_FILES} 个文件。")
    if document_id is not None and len(files) != 1:
        raise HTTPException(422, "更新现有文档时请只提交一个文件。")
    try:
        config.validate(require_generation=False)
    except RAGException as exc:
        raise HTTPException(503, exc.user_msg) from None
    results = []
    limit = config.MAX_FILE_MB * 1024**2
    for uploaded in files:
        filename = (uploaded.filename or "unknown").replace("\\", "/").rsplit("/", 1)[-1]
        try:
            result = ingest_file(filename, uploaded.file.read(limit + 1), document_id)
            results.append(UploadResponse(filename=result.filename, chunks=result.chunks,
                                          status="ok", new_chunks=result.added,
                                          document_id=result.document_id, outcome=result.outcome))
        except RAGException as exc:
            results.append(UploadResponse(filename=filename, chunks=0, status="error",
                                          message=exc.user_msg))
        except Exception as exc:
            logger.warning("导入失败: %s", type(exc).__name__)
            results.append(UploadResponse(filename=filename, chunks=0, status="error",
                                          message="文件未能导入。"))
    return results


@app.post("/api/query", response_model=QueryResponse, dependencies=[Depends(verify_api_key)])
@limiter.limit(_query_limit)
def query(request: Request, response: Response, body: QueryRequest) -> QueryResponse:
    try:
        config.validate()
    except RAGException as exc:
        raise HTTPException(503, exc.user_msg) from None
    result = generate_answer(body.question, top_k=body.top_k, use_rerank=body.use_rerank)
    if result["status"] != "success":
        response.status_code = 503
    return QueryResponse.model_validate(result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host=config.API_HOST, port=config.API_PORT, workers=1)
