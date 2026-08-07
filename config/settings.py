"""
统一配置管理模块

从项目根目录 .env 文件加载环境变量，提供全局 Config 单例对象。
所有模块通过 ``from config import config`` 导入同一实例。

加载优先级：.env 文件 > 系统环境变量 > 类默认值
"""

import os
from pathlib import Path
from dotenv import load_dotenv


# ===================================================================
# 项目根目录定位
# ===================================================================
# config/settings.py → config/ → 项目根目录
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ===================================================================
# 加载 .env（优先项目根目录，回退当前工作目录）
# ===================================================================
_ENV_FILE = _PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    load_dotenv(_ENV_FILE, override=True)
else:
    load_dotenv(override=True)  # 兼容从非项目目录启动的情况


# ===================================================================
# Config 单例
# ===================================================================

class Config:
    """应用全局配置类，所有可配置项均从环境变量读取并提供默认值。

    访问方式：
        from config import config
        print(config.LLM_MODEL)         # → "gpt-3.5-turbo"
        print(config.CHROMA_PERSIST_DIR)  # → "./data/chroma_db"
    """

    # ---- 项目路径（自动推导，无需配置）----
    PROJECT_ROOT: Path = _PROJECT_ROOT
    DATA_DIR: Path = _PROJECT_ROOT / "data"
    RAW_DIR: Path = _PROJECT_ROOT / "data" / "raw"
    LOG_DIR: Path = _PROJECT_ROOT / "logs"

    # ---- LLM / API 密钥 ----
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "deepseek")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

    # ---- LLM 模型选择 ----
    LLM_MODEL: str = os.getenv("LLM_MODEL", "deepseek-chat")
    DEEPSEEK_BASE_URL: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    DEEPSEEK_MODEL: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

    # ---- 嵌入模型 ----
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "local")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    LOCAL_EMBEDDING_MODEL: str = os.getenv(
        "LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
    )

    # ---- ChromaDB 持久化 ----
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")

    # ---- RAG 检索与分块参数 ----
    TOP_K: int = int(os.getenv("TOP_K", "4"))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # ---- 重排序（Rerank）----
    USE_RERANK: bool = os.getenv("USE_RERANK", "false").lower() in ("1", "true", "yes")
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    RERANK_PREFETCH_K: int = int(os.getenv("RERANK_PREFETCH_K", "20"))

    # ---- 对话记忆 ----
    MEMORY_WINDOW: int = int(os.getenv("MEMORY_WINDOW", "6"))

    # ---- API 服务 ----
    API_KEY: str = os.getenv("API_KEY", "")
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    API_RATE_LIMIT: str = os.getenv("API_RATE_LIMIT", "30/minute")

    # ---- 日志 ----
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE: str = os.getenv("LOG_FILE", str(_PROJECT_ROOT / "logs" / "rag_system.log"))

    @classmethod
    def validate(cls, strict: bool = True) -> bool:
        """校验必要配置项（启动时调用）。

        Args:
            strict: 若为 True，缺失必填项时抛出 ConfigError；若为 False，仅返回 False。

        Returns:
            True 如果所有必要配置均已正确设置。

        Raises:
            ConfigError: strict=True 且存在配置缺失/错误时抛出。
        """
        from src.exceptions import ConfigError

        errors: list[str] = []

        # ---- 必填项（根据 LLM_PROVIDER 校验对应密钥）----
        if cls.LLM_PROVIDER == "deepseek":
            if not cls.DEEPSEEK_API_KEY:
                errors.append("DEEPSEEK_API_KEY：未设置。LLM_PROVIDER=deepseek 时需要有效的 DeepSeek API Key。")
            elif not cls.DEEPSEEK_API_KEY.startswith("sk-") and len(cls.DEEPSEEK_API_KEY) < 20:
                errors.append("DEEPSEEK_API_KEY：格式异常，有效的 DeepSeek Key 通常以 'sk-' 开头。")
        else:
            if not cls.OPENAI_API_KEY:
                errors.append("OPENAI_API_KEY：未设置。LLM_PROVIDER=openai 时需要有效的 OpenAI API Key。")
            elif not cls.OPENAI_API_KEY.startswith(("sk-", "sk-proj-")) and len(cls.OPENAI_API_KEY) < 20:
                errors.append("OPENAI_API_KEY：格式异常，有效的 OpenAI Key 通常以 'sk-' 开头。")

        # ---- 数值范围校验 ----
        if cls.TOP_K < 1 or cls.TOP_K > 50:
            errors.append(f"TOP_K：值 {cls.TOP_K} 超出合理范围（1-50），请检查 .env 配置。")

        if cls.CHUNK_SIZE < 100 or cls.CHUNK_SIZE > 8000:
            errors.append(f"CHUNK_SIZE：值 {cls.CHUNK_SIZE} 超出合理范围（100-8000）。")

        if cls.CHUNK_OVERLAP >= cls.CHUNK_SIZE:
            errors.append(
                f"CHUNK_OVERLAP（{cls.CHUNK_OVERLAP}）必须小于 CHUNK_SIZE（{cls.CHUNK_SIZE}）。"
            )

        if cls.MEMORY_WINDOW < 0:
            errors.append(f"MEMORY_WINDOW：不能为负数（当前值: {cls.MEMORY_WINDOW}）。")

        # ---- 目录可写性检查（仅检查父目录存在性）----
        chroma_parent = Path(cls.CHROMA_PERSIST_DIR).parent
        if not chroma_parent.exists():
            errors.append(f"CHROMA_PERSIST_DIR 的父目录不存在: {chroma_parent}")

        if errors:
            msg = "配置校验失败，请修正以下问题：\n  • " + "\n  • ".join(errors)
            if strict:
                raise ConfigError(user_msg=msg, detail=msg)
            return False

        return True

    @classmethod
    def display(cls) -> str:
        """返回多行配置摘要（隐藏敏感值）。"""
        def _mask(key: str) -> str:
            if key and len(key) >= 6:
                return "***" + key[-6:]
            return "(not set)"

        return (
            f"Project Root      : {cls.PROJECT_ROOT}\n"
            f"LLM Provider      : {cls.LLM_PROVIDER}\n"
            f"LLM Model         : {cls.LLM_MODEL}\n"
            f"DeepSeek Key      : {_mask(cls.DEEPSEEK_API_KEY)}\n"
            f"OpenAI Key        : {_mask(cls.OPENAI_API_KEY)}\n"
            f"Embedding Provider: {cls.EMBEDDING_PROVIDER}\n"
            f"Embedding Model   : {cls.EMBEDDING_MODEL}\n"
            f"Local Emb Model   : {cls.LOCAL_EMBEDDING_MODEL}\n"
            f"Chroma Dir        : {cls.CHROMA_PERSIST_DIR}\n"
            f"Top-K             : {cls.TOP_K}\n"
            f"Chunk Size        : {cls.CHUNK_SIZE}\n"
            f"Chunk Overlap     : {cls.CHUNK_OVERLAP}\n"
            f"Use Rerank        : {cls.USE_RERANK}\n"
            f"Rerank Model      : {cls.RERANK_MODEL}\n"
            f"Memory Window     : {cls.MEMORY_WINDOW}\n"
            f"API Port          : {cls.API_PORT}\n"
            f"API Rate Limit    : {cls.API_RATE_LIMIT}\n"
            f"API Auth          : {'enabled' if cls.API_KEY else 'disabled'}\n"
            f"Log Level         : {cls.LOG_LEVEL}"
        )


# 全局可配置单例 — 所有模块统一导入点
config = Config()
