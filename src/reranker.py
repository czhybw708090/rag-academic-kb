"""
重排序（Rerank）模块

使用 BGE-Reranker 对向量检索的粗排结果进行精排，提升检索精度。

启用方式：
    在 .env 中设置 USE_RERANK=true，并确保已安装 FlagEmbedding。

核心函数：
    - rerank(query, documents, top_k) → List[Document]
    - is_reranker_available() → bool
"""

import logging
import math
from typing import TYPE_CHECKING, List, Optional

from langchain_core.documents import Document

from config import config
from src.exceptions import RerankerError

if TYPE_CHECKING:
    from FlagEmbedding import FlagReranker

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 延迟加载的 Reranker 实例
# ---------------------------------------------------------------------------
_reranker = None
_reranker_available: Optional[bool] = None


def is_reranker_available() -> bool:
    """检测 BGE Reranker 是否可用。

    Returns:
        True 如果 FlagEmbedding 已安装且加载成功。
    """
    global _reranker_available
    if _reranker_available is not None:
        return _reranker_available

    try:
        from FlagEmbedding import FlagReranker  # noqa: F401
        _reranker_available = True
        logger.info("BGE Reranker 可用")
    except Exception:
        _reranker_available = False
        logger.warning(
            "FlagEmbedding 未安装，重排序功能不可用。"
            "安装方法: pip install FlagEmbedding"
        )
    return _reranker_available


def _get_reranker(enabled: bool) -> Optional["FlagReranker"]:
    """延迟初始化 BGE Reranker 模型（首次调用时加载）。

    Returns:
        FlagReranker 实例，或 None（不可用时）。
    """
    global _reranker
    if _reranker is not None:
        return _reranker

    if not enabled:
        return None

    if not is_reranker_available():
        return None

    try:
        from FlagEmbedding import FlagReranker

        logger.info("正在加载 Reranker 模型: %s ...", config.RERANK_MODEL)
        _reranker = FlagReranker(
            config.RERANK_MODEL,
            use_fp16=False,  # Keep the optional local path CPU-compatible.
        )
        logger.info("✔ Reranker 模型加载完成: %s", config.RERANK_MODEL)
        return _reranker
    except Exception as exc:
        logger.warning("Reranker 模型加载失败（将回退到普通检索）: %s", exc)
        return None


def rerank(
    query: str,
    documents: List[Document],
    top_k: Optional[int] = None,
    *, enabled: bool | None = None,
) -> List[Document]:
    """对检索结果进行重排序，返回精排后的 top-k 文档。

    流程：
        1. 将 query 与每个 doc 组成 (query, content) 对。
        2. 通过 BGE Reranker 计算每对的相关性分数。
        3. 按分数降序排列，截取 top_k。

    Args:
        query:     用户查询字符串。
        documents: 待重排序的文档列表（通常来自向量粗排结果）。
        top_k:     返回数量，默认使用 config.TOP_K。

    Returns:
        重排序后的 Document 列表（按相关性降序）。

    Note:
        如果重排序不可用（未启用或模型加载失败），直接返回原列表的前 top_k 项。
    """
    k = top_k if top_k is not None else config.TOP_K

    if not documents:
        return documents

    if len(documents) == 1:
        return documents[:k]
    reranker = _get_reranker(config.USE_RERANK if enabled is None else enabled)
    if reranker is None:
        logger.debug("重排序不可用，回退到原始排序（取前 %d 条）", k)
        return documents[:k]

    try:
        # 构建 (query, doc_content) 对
        pairs = [[query, doc.page_content] for doc in documents]

        # 计算分数
        scores = reranker.compute_score(pairs, normalize=True)

        # 单文档场景处理：compute_score 可能返回标量
        try:
            scores = [float(score) for score in scores]
        except TypeError:
            scores = [float(scores)]
        if len(scores) != len(documents) or not all(math.isfinite(x) for x in scores):
            return documents[:k]

        # 将分数附加到文档元数据，按分数降序排列
        scored_docs = list(zip(scores, documents))
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        reranked = [doc for _, doc in scored_docs[:k]]

        # 将重排序分数写入元数据（供调试/展示）
        for score, doc in scored_docs[:k]:
            doc.metadata["rerank_score"] = round(score, 4)

        logger.info(
            "重排序完成 | 输入 %d 条 → 输出 %d 条 | top-1 分数: %.4f",
            len(documents),
            len(reranked),
            scored_docs[0][0] if scored_docs else 0.0,
        )
        return reranked

    except Exception as exc:
        logger.warning("重排序过程异常（回退到原始排序）: %s", exc)
        return documents[:k]
