"""
向量存储模块

基于 ChromaDB 实现本地持久化向量存储，内嵌去重与增量入库逻辑。
对外暴露三个模块级核心函数：

    - init_vector_store()          → Chroma
    - add_documents_to_store(...)  → None
    - similarity_search(...)       → List[Document]
"""

import hashlib
import logging
import os
from typing import List, Optional, Set, Tuple

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from config import config
from src.exceptions import EmbeddingError, VectorStoreError

# ---------------------------------------------------------------------------
# 模块级日志
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 模块级单例
# ---------------------------------------------------------------------------
_store: Optional[Chroma] = None           # ChromaDB 实例
_embeddings = None                         # 嵌入模型实例（类型取决于 provider）


# ===================================================================
# 内部工具函数
# ===================================================================

def _get_embeddings():
    """延迟初始化嵌入模型实例（模块级复用）。

    根据 ``EMBEDDING_PROVIDER`` 配置选择：
        - ``openai`` → OpenAIEmbeddings（需 OPENAI_API_KEY）
        - ``local``  → HuggingFaceEmbeddings（本地 BGE 模型，离线可用）

    Returns:
        OpenAIEmbeddings 或 HuggingFaceEmbeddings 实例。

    Raises:
        EmbeddingError: 模型初始化失败时抛出。
    """
    global _embeddings
    if _embeddings is not None:
        return _embeddings

    provider = config.EMBEDDING_PROVIDER.lower()

    if provider == "local":
        model_name = config.LOCAL_EMBEDDING_MODEL
        logger.info("初始化本地嵌入模型: %s", model_name)
        try:
            _embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            logger.info("✔ 本地嵌入模型加载完成: %s", model_name)
        except Exception as exc:
            raise EmbeddingError(
                user_msg=f"本地嵌入模型加载失败: {model_name}。请检查模型名称和网络。",
                detail=f"HuggingFaceEmbeddings(model={model_name}) 创建失败: {exc}",
            ) from exc
    else:
        # 默认 OpenAI
        if not config.OPENAI_API_KEY:
            raise EmbeddingError(
                user_msg="OPENAI_API_KEY 未配置。请在 .env 中设置或切换到本地嵌入模型(EMBEDDING_PROVIDER=local)。",
                detail="OPENAI_API_KEY 为空且 EMBEDDING_PROVIDER 非 'local'。",
            )
        model_name = config.EMBEDDING_MODEL
        logger.info("初始化 OpenAI 嵌入模型: %s", model_name)
        try:
            _embeddings = OpenAIEmbeddings(
                model=model_name,
                api_key=config.OPENAI_API_KEY,
            )
        except Exception as exc:
            raise EmbeddingError(
                user_msg=f"OpenAI 嵌入模型初始化失败: {exc}",
                detail=f"OpenAIEmbeddings(model={model_name}) 创建失败: {exc}",
            ) from exc

    return _embeddings


def _compute_hash(content: str) -> str:
    """计算文本内容的 SHA256 哈希值，用于去重比对。

    Args:
        content: 文本块的内容字符串。

    Returns:
        64 位十六进制哈希字符串。
    """
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _fetch_existing_keys(store: Chroma) -> Set[Tuple[str, str]]:
    """从向量库中拉取已有的 (source, doc_hash) 去重键集合。

    遍历已入库的全部文档元数据，仅提取同时具备 source 与 doc_hash
    的记录，用于与新导入文档进行去重比对。

    Args:
        store: 已初始化的 Chroma 向量库实例。

    Returns:
        已存在的 (source, doc_hash) 集合。查询失败时返回空集。
    """
    keys: Set[Tuple[str, str]] = set()
    try:
        result = store.get()
        metadatas = result.get("metadatas") if result else None
        if metadatas:
            for meta in metadatas:
                if not meta:
                    continue
                src = meta.get("source", "")
                hsh = meta.get("doc_hash", "")
                # 仅统计已有哈希标记的文档（兼容旧数据）
                if hsh:
                    keys.add((src, hsh))
        logger.debug("已从向量库提取 %d 条去重键", len(keys))
    except Exception as exc:
        logger.warning("提取已有哈希失败（将按全量新增处理）: %s", exc)
    return keys


# ===================================================================
# 对外暴露的核心 API
# ===================================================================

def init_vector_store() -> Chroma:
    """初始化并返回 ChromaDB 向量存储实例。

    行为：
        - 首次调用：在 CHROMA_PERSIST_DIR 目录下创建/加载 ChromaDB。
        - 后续调用：直接返回已缓存的实例（幂等）。

    Returns:
        已就绪的 Chroma 向量库实例。

    Raises:
        RuntimeError: 初始化失败时抛出。
    """
    global _store

    if _store is not None:
        return _store

    try:
        # 确保持久化目录存在
        os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)

        embeddings = _get_embeddings()

        _store = Chroma(
            persist_directory=config.CHROMA_PERSIST_DIR,
            embedding_function=embeddings,
        )

        doc_count = _store._collection.count()
        logger.info(
            "✔ 向量库初始化完成 | 路径: %s | 已有文档块: %d",
            config.CHROMA_PERSIST_DIR,
            doc_count,
        )
        return _store

    except Exception as exc:
        logger.error("向量库初始化失败: %s", exc, exc_info=True)
        _store = None
        if isinstance(exc, EmbeddingError):
            raise
        raise VectorStoreError(
            user_msg="知识库引擎初始化失败，请检查 OpenAI API Key 配置和网络连接。",
            detail=f"ChromaDB 初始化异常: {exc}",
        ) from exc


def add_documents_to_store(documents: List[Document]) -> None:
    """将文档块增量写入向量库，同时基于「文件名 + 内容哈希」去重。

    去重逻辑：
        1. 拉取库中已有的 (source, doc_hash) 键集合。
        2. 对传入的每个文档块计算 SHA256(content)，与已有键比对。
        3. 已存在的块跳过；新块写入并同步更新本地键缓存。

    Args:
        documents: 待入库的 Document 列表（通常由 document_loader 产出）。

    Raises:
        ValueError: documents 为空列表时直接返回。
        RuntimeError: 入库过程中发生异常。
    """
    if not documents:
        logger.warning("add_documents_to_store 收到空列表，跳过。")
        return

    try:
        # 1. 初始化向量库 & 拉取已有去重键
        store = init_vector_store()
        existing_keys = _fetch_existing_keys(store)

        # 2. 逐块去重，为通过检查的块打上哈希标记
        new_docs: List[Document] = []
        skipped_count = 0

        for doc in documents:
            content_hash = _compute_hash(doc.page_content)
            source = doc.metadata.get("source", "unknown")
            dedup_key = (source, content_hash)

            if dedup_key in existing_keys:
                skipped_count += 1
                logger.debug("去重跳过: source=%s, hash=%s...", source, content_hash[:12])
                continue

            # 写入去重哈希到元数据
            doc.metadata["doc_hash"] = content_hash
            existing_keys.add(dedup_key)
            new_docs.append(doc)

        # 3. 批量写入
        if new_docs:
            store.add_documents(new_docs)
            # ChromaDB 在设定 persist_directory 后自动落盘，此处显式调用确保
            logger.info(
                "✔ 已入库 %d 个新文本块（跳过 %d 个重复块）",
                len(new_docs),
                skipped_count,
            )
        else:
            logger.info("所有 %d 个文本块均已存在，无需写入。", skipped_count)

    except Exception as exc:
        logger.error("文档入库失败: %s", exc, exc_info=True)
        raise VectorStoreError(
            user_msg="文档入库失败，请稍后重试。",
            detail=f"add_documents_to_store 异常: {exc}",
        ) from exc


def similarity_search(query: str, top_k: int = None) -> List[Document]:
    """基于查询文本执行语义相似度检索。

    Args:
        query: 用户查询字符串。
        top_k:  返回的最相关文档块数量，默认从环境变量 TOP_K 读取。

    Returns:
        按相似度降序排列的 Document 列表。

    Raises:
        ValueError: 查询字符串为空。
        RuntimeError: 检索过程发生异常。
    """
    if not query or not query.strip():
        raise ValueError("查询字符串不能为空")

    store = init_vector_store()
    k = top_k if top_k is not None else config.TOP_K

    try:
        results = store.similarity_search(query, k=k)
        logger.info(
            "检索完成 | query='%s...' | top_k=%d | 命中 %d 条",
            query[:60],
            k,
            len(results),
        )
        return results
    except Exception as exc:
        logger.error("相似度检索失败: %s", exc, exc_info=True)
        raise VectorStoreError(
            user_msg="知识库检索暂时不可用，请稍后重试。",
            detail=f"similarity_search 异常: {exc}",
        ) from exc
