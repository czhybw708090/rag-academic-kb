"""
自定义异常类模块

提供语义化的异常类型，统一全项目的错误处理口径。
所有自定义异常继承自 ``RAGException`` 基类，前端截获后对用户展示友好信息。
"""

from typing import Optional


# ===================================================================
# 基类
# ===================================================================

class RAGException(Exception):
    """RAG 系统所有自定义异常的基类。

    Attributes:
        user_msg:  面向最终用户的友好错误描述（可直接展示到 UI）。
        detail:    面向开发者的详细错误上下文（写入日志）。
    """

    def __init__(self, user_msg: str, detail: Optional[str] = None) -> None:
        self.user_msg = user_msg
        self.detail = detail or user_msg
        super().__init__(self.user_msg)

    def __str__(self) -> str:
        return f"[{self.__class__.__name__}] {self.user_msg}"


# ===================================================================
# 配置类异常
# ===================================================================

class ConfigError(RAGException):
    """配置缺失或格式错误。

    典型场景：.env 中缺少必填变量、变量值格式非法。
    """


# ===================================================================
# 文档处理异常
# ===================================================================

class DocumentLoadError(RAGException):
    """文档加载或解析失败。

    典型场景：文件不存在、格式不支持、PDF 解析异常、文档损坏。
    """


class UnsupportedFormatError(DocumentLoadError):
    """文档格式不在支持列表中。"""


# ===================================================================
# 向量库异常
# ===================================================================

class VectorStoreError(RAGException):
    """向量库操作异常。

    典型场景：ChromaDB 初始化失败、写入超时、索引损坏。
    """


class IndexIncompleteError(VectorStoreError):
    """The catalog and vector data cannot jointly serve the active documents."""


class EmbeddingError(VectorStoreError):
    """嵌入模型调用异常。

    典型场景：API 密钥无效、嵌入模型不存在、网络超时。
    """


# ===================================================================
# 检索与生成异常
# ===================================================================

class RetrievalError(RAGException):
    """检索过程异常。

    典型场景：向量检索超时、返回结果为空且不可恢复。
    """


class GenerationError(RAGException):
    """大模型生成异常。

    典型场景：OpenAI API 密钥无效、速率限制、返回内容截断。
    """


class RerankerError(RAGException):
    """重排序异常。

    典型场景：模型文件损坏、显存不足、推理超时。
    """


# ===================================================================
# 工具函数
# ===================================================================

def friendly_error(exc: Exception) -> str:
    """将任意异常转换为用户友好的提示字符串。

    - 如果是 ``RAGException`` 子类，直接返回 ``user_msg``。
    - 如果是标准 ``FileNotFoundError``，返回文件路径提示。
    - 其他情况，返回通用的系统错误提示（建议查看日志）。

    Args:
        exc: 被捕获的异常对象。

    Returns:
        用户友好的错误描述字符串。
    """
    if isinstance(exc, RAGException):
        return exc.user_msg

    if isinstance(exc, FileNotFoundError):
        return f"文件不存在: {exc}"

    if isinstance(exc, PermissionError):
        return f"权限不足: {exc}。请检查文件或目录的读写权限。"

    if isinstance(exc, ValueError):
        return f"参数错误: {exc}"

    # 兜底通用提示
    return "系统内部错误，请查看日志文件获取详细信息。"
