"""Environment settings shared by the UI and API; effective options are per request."""
import os
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from src.exceptions import ConfigError

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env", override=False)
_invalid_numbers = []


def _integer(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        _invalid_numbers.append(name)
        return default


def _path(name: str, default: Path) -> Path:
    return (_PROJECT_ROOT / os.getenv(name, str(default))).resolve()


class Config:
    PROJECT_ROOT = _PROJECT_ROOT
    DATA_DIR = _PROJECT_ROOT / "data"
    RAW_DIR = DATA_DIR / "raw"
    LOG_DIR = _PROJECT_ROOT / "logs"

    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "deepseek").strip().lower()
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
    LLM_MODEL = os.getenv("LLM_MODEL", "").strip()  # legacy OpenAI override
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "").strip()

    EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    CHROMA_PERSIST_DIR = str(_path("CHROMA_PERSIST_DIR", DATA_DIR / "chroma_v2"))

    TOP_K = _integer("TOP_K", 4)
    CHUNK_SIZE = _integer("CHUNK_SIZE", 1000)
    CHUNK_OVERLAP = _integer("CHUNK_OVERLAP", 200)
    USE_RERANK = os.getenv("USE_RERANK", "false").lower() in ("1", "true", "yes")
    RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    RERANK_PREFETCH_K = _integer("RERANK_PREFETCH_K", 20)
    MEMORY_WINDOW = _integer("MEMORY_WINDOW", 6)

    API_KEY = os.getenv("API_KEY", "").strip()
    API_HOST = os.getenv("API_HOST", "127.0.0.1")
    API_PORT = _integer("API_PORT", 8000)
    API_RATE_LIMIT = os.getenv("API_RATE_LIMIT", "30/minute")
    MAX_FILE_MB = _integer("MAX_FILE_MB", 20)
    MAX_BATCH_FILES = _integer("MAX_BATCH_FILES", 10)
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = str(_path("LOG_FILE", LOG_DIR / "rag_system.log"))

    @property
    def generation_key_name(self) -> str:
        return "DEEPSEEK_API_KEY" if self.LLM_PROVIDER == "deepseek" else "OPENAI_API_KEY"

    @property
    def generation_key(self) -> str:
        return getattr(self, self.generation_key_name)

    @property
    def generation_model(self) -> str:
        if self.LLM_PROVIDER == "deepseek":
            return self.DEEPSEEK_MODEL
        legacy = self.LLM_MODEL
        return self.OPENAI_MODEL or (legacy if legacy and not legacy.startswith("deepseek-")
                                     else "gpt-4o-mini")

    @property
    def embedding_model(self) -> str:
        return self.LOCAL_EMBEDDING_MODEL if self.EMBEDDING_PROVIDER == "local" else self.EMBEDDING_MODEL

    def validate(self, strict: bool = True, *, require_generation: bool = True) -> bool:
        errors = [f"{name} 必须是整数" for name in _invalid_numbers]
        if self.LLM_PROVIDER not in {"deepseek", "openai"}:
            errors.append("LLM_PROVIDER 必须是 deepseek 或 openai")
        elif require_generation and not self.generation_key:
            errors.append(f"{self.generation_key_name} 未设置（LLM_PROVIDER={self.LLM_PROVIDER}）")
        if (require_generation and self.LLM_PROVIDER == "deepseek"
                and urlparse(self.DEEPSEEK_BASE_URL).hostname == "api.deepseek.com"
                and self.DEEPSEEK_MODEL in {"deepseek-chat", "deepseek-reasoner"}):
            errors.append("此 DeepSeek 官方模型名已退役，请在 .env 更新 DEEPSEEK_MODEL=deepseek-flash")
        if self.EMBEDDING_PROVIDER not in {"local", "openai"}:
            errors.append("EMBEDDING_PROVIDER 必须是 local 或 openai")
        elif self.EMBEDDING_PROVIDER == "openai" and not self.OPENAI_API_KEY:
            errors.append("OpenAI 嵌入需要 OPENAI_API_KEY")
        ranges = {
            "TOP_K": (1, 20), "CHUNK_SIZE": (100, 8000), "MEMORY_WINDOW": (0, 20),
            "RERANK_PREFETCH_K": (1, 100), "API_PORT": (1, 65535),
            "MAX_FILE_MB": (1, 100), "MAX_BATCH_FILES": (1, 20),
        }
        for name, (low, high) in ranges.items():
            if not low <= getattr(self, name) <= high:
                errors.append(f"{name} 必须在 {low}–{high} 之间")
        if not 0 <= self.CHUNK_OVERLAP < self.CHUNK_SIZE:
            errors.append("CHUNK_OVERLAP 必须大于等于 0 且小于 CHUNK_SIZE")
        if errors and strict:
            raise ConfigError(user_msg="配置错误：" + "；".join(errors))
        return not errors

    def display(self) -> str:
        return (f"LLM: {self.LLM_PROVIDER}/{self.generation_model}\n"
                f"Embedding: {self.EMBEDDING_PROVIDER}/{self.embedding_model}\n"
                f"Top-K: {self.TOP_K}\nRerank: {self.USE_RERANK}\n"
                f"API auth enabled: {bool(self.API_KEY)}")


config = Config()
