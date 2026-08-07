"""
RAG 引擎模块

串联向量检索、重排序与大语言模型生成，实现增强 RAG 问答流程。

对外暴露核心函数：
    - generate_answer(query, chat_history)   → dict
    - stream_answer(query, chat_history)     → Generator[str, None, dict]
    - retrieve(query, k)                     → List[Document]
    - ingest_documents(documents)            → None
"""

import logging
import re
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from openai import (
    APIError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from config import config
from src import vector_store
from src.reranker import rerank, is_reranker_available
from src.exceptions import RetrievalError, GenerationError, RAGException

# ---------------------------------------------------------------------------
# 模块级日志
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 模块级单例
# ---------------------------------------------------------------------------
_llm: Optional[ChatOpenAI] = None


def _get_llm() -> ChatOpenAI:
    """延迟初始化 ChatOpenAI 客户端，模块级复用。

    Raises:
        GenerationError: API 密钥未配置或模型初始化失败。
    """
    global _llm
    if _llm is None:
        provider = config.LLM_PROVIDER

        if provider == "deepseek":
            if not config.DEEPSEEK_API_KEY:
                raise GenerationError(
                    user_msg="DeepSeek API 密钥未配置，请在 .env 文件中设置 DEEPSEEK_API_KEY。",
                    detail="_get_llm() 调用时 DEEPSEEK_API_KEY 为空。",
                )
            model = config.DEEPSEEK_MODEL
            logger.info("初始化 LLM 客户端: provider=deepseek model=%s base_url=%s",
                        model, config.DEEPSEEK_BASE_URL)
            try:
                _llm = ChatOpenAI(
                    model=model,
                    temperature=0.3,
                    api_key=config.DEEPSEEK_API_KEY,
                    base_url=config.DEEPSEEK_BASE_URL,
                    request_timeout=60,
                    max_retries=2,
                )
            except Exception as exc:
                raise GenerationError(
                    user_msg=f"DeepSeek 客户端初始化失败: {exc}",
                    detail=f"ChatOpenAI(base_url={config.DEEPSEEK_BASE_URL}) 创建异常: {exc}",
                ) from exc
        else:
            if not config.OPENAI_API_KEY:
                raise GenerationError(
                    user_msg="OpenAI API 密钥未配置，请在 .env 文件中设置 OPENAI_API_KEY。",
                    detail="_get_llm() 调用时 OPENAI_API_KEY 为空。",
                )
            model = config.LLM_MODEL
            logger.info("初始化 LLM 客户端: provider=openai model=%s", model)
            try:
                _llm = ChatOpenAI(
                    model=model,
                    temperature=0.3,
                    api_key=config.OPENAI_API_KEY,
                    request_timeout=60,
                    max_retries=2,
                )
            except Exception as exc:
                raise GenerationError(
                    user_msg=f"OpenAI 客户端初始化失败: {exc}",
                    detail=f"ChatOpenAI(model={model}) 创建异常: {exc}",
                ) from exc
    return _llm


# ===================================================================
# 系统提示词（学术写作规范版）
# ===================================================================

SYSTEM_PROMPT = """你是一名资深学术研究助手，服务于高校与科研机构的学术读者。你的职责是基于知识库中的参考资料，提供严谨、准确、条理清晰的学术级回答。

## 核心规则

1. **严格忠实于上下文** — 所有回答必须完全来源于下方「参考资料」的内容。不得引入你的外部知识、假设或推测。
2. **诚实边界** — 若参考资料不包含回答所需信息，请明确答复：「根据当前知识库中的资料，未找到与您问题相关的内容。」严禁编造或臆断任何事实、数据、结论。
3. **来源引用** — 每条事实陈述、数据点、方法描述之后，必须立即标注来源编号，格式为 [来源N]（N 是参考资料的编号）。同一段落引用同一来源时，可在段末标注一次。
4. **学术写作规范** —
   - 使用客观、中立的学术语言，避免口语化和主观评价。
   - 涉及术语时，首次出现给出定义或说明。
   - 对数据对比或方法差异，使用表格或对比式分点呈现。
   - 多段落回答时，每段围绕一个核心观点展开。

## 输出格式要求

请严格按照以下结构组织回答：

1. **📌 核心结论** — 用 1–3 句话概括对问题的直接回答。
2. **📖 详细阐述** — 分点展开论述，每点包含关键事实、数据或方法细节，并标注引用来源。
   - 点 1：[来源N] ...
   - 点 2：[来源N] ...
3. **📊 补充信息**（如适用）— 相关背景、局限性、未来研究方向等。
4. **📚 参考来源** — 列出本次引用的全部来源。

## 重要提示

- 回答中任何带编号的引用（如 [来源1]）必须对应「参考资料」中的真实编号。
- 若用户的问题在对话历史中已有铺垫，请结合历史上下文理解用户意图。
- 回答末尾不必重复列出参考资料的全部内容，仅列出编号与文献标题即可。

现在请根据以下参考资料回答用户问题。"""


# ===================================================================
# 内部工具函数
# ===================================================================

def _retrieve_for_query(query: str) -> List[Document]:
    """执行检索（含可选重排序）。

    流程：
        1. 若启用重排序，先用较大 prefetch_k 做粗排。
        2. 调用 reranker 精排至 top_k。
        3. 否则，直接用 top_k 检索。

    Args:
        query: 用户查询字符串。

    Returns:
        相关文档列表（已排序）。
    """
    use_rerank = config.USE_RERANK and is_reranker_available()

    try:
        if use_rerank:
            fetch_k = max(config.RERANK_PREFETCH_K, config.TOP_K * 2)
            logger.debug("启用重排序：预取 %d 条，精排至 %d 条", fetch_k, config.TOP_K)
            docs = vector_store.similarity_search(query, top_k=fetch_k)
            if docs:
                docs = rerank(query, docs, top_k=config.TOP_K)
            return docs
        else:
            return vector_store.similarity_search(query)
    except RAGException:
        raise
    except Exception as exc:
        raise RetrievalError(
            user_msg="文档检索暂时不可用，请稍后重试。",
            detail=f"_retrieve_for_query 异常: {exc}",
        ) from exc


def _build_context(docs: List[Document]) -> Tuple[str, List[Dict[str, Any]]]:
    """将文档列表拼接为 Prompt 上下文，同时提取来源元数据。

    Args:
        docs: 已排序的 Document 列表。

    Returns:
        (context_text, sources_meta) — 上下文文本和来源元数据列表。
    """
    context_parts: List[str] = []
    sources_meta: List[Dict[str, Any]] = []

    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata
        source_name = meta.get("source", "未知文件")
        page = meta.get("page")
        snippet = doc.page_content[:200].replace("\n", " ")
        rerank_score = meta.get("rerank_score")

        # 页码信息
        page_str = f", 第{page + 1}页" if page is not None else ""
        score_str = f" [相关性: {rerank_score:.3f}]" if rerank_score is not None else ""

        context_parts.append(
            f"[来源{i}] 文件: {source_name}{page_str}{score_str}\n"
            f"内容: {doc.page_content}\n"
        )

        sources_meta.append({
            "index": i,
            "source": source_name,
            "page": page + 1 if page is not None else None,
            "snippet": snippet,
            "rerank_score": rerank_score,
        })

    context_text = "\n---\n".join(context_parts)
    return context_text, sources_meta


def _build_messages(
    query: str,
    context: str,
    chat_history: Optional[List[Tuple[str, str]]] = None,
) -> List:
    """构建发送给 LLM 的完整消息列表，含多轮对话上下文。

    Args:
        query:        用户当前提问。
        context:      检索拼接后的上下文字符串。
        chat_history: 多轮对话历史，每项为 (用户消息, 助手消息)。

    Returns:
        LangChain 消息列表。
    """
    messages: List = [SystemMessage(content=SYSTEM_PROMPT)]

    # 拼接历史对话（多轮记忆）
    if chat_history:
        # 截取最近 MEMORY_WINDOW 轮
        recent = chat_history[-config.MEMORY_WINDOW:]
        for human_msg, ai_msg in recent:
            messages.append(HumanMessage(content=human_msg))
            messages.append(AIMessage(content=ai_msg))

    # 当前轮次：上下文 + 用户问题
    user_message = (
        f"## 参考资料\n\n{context}\n\n"
        f"## 用户问题\n\n{query}"
    )
    messages.append(HumanMessage(content=user_message))

    return messages


def _parse_citation_indices(answer: str) -> List[int]:
    """从回答中提取引用编号。

    识别格式：[来源N] 或 [N]（N 为数字，1-100）。

    Args:
        answer: LLM 生成的回答正文。

    Returns:
        去重并排序后的编号列表。
    """
    pattern = r"\[来源(\d+)\]|\[(\d+)\]"
    indices: List[int] = []
    for m in re.finditer(pattern, answer):
        num = int(m.group(1) or m.group(2))
        if 1 <= num <= 100:
            indices.append(num)
    return sorted(set(indices))


def _error_result(message: str) -> Dict[str, Any]:
    """构造统一的错误返回结构。"""
    return {"answer": message, "sources": [], "status": "error", "error": message, "elapsed_seconds": 0}


_NO_DOCS_ANSWER = (
    "根据当前知识库中的资料，未找到与您问题相关的内容。\n\n"
    "建议：\n"
    "- 尝试使用更宽泛或不同的关键词重新提问\n"
    "- 确认相关学术文档已上传至知识库\n"
    "- 缩小问题范围，聚焦具体概念或方法"
)


# ===================================================================
# 对外暴露的核心 API
# ===================================================================

def generate_answer(
    query: str,
    chat_history: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """执行一次 RAG 问答：检索 → 重排序 → 构建上下文 → LLM 生成。

    Args:
        query:        用户提问（必填）。
        chat_history: 可选多轮对话历史 [(用户消息, AI消息), ...]。

    Returns:
        {"answer": str, "sources": [...], "status": "success"|"error", "error": str|None}
    """
    if not query or not query.strip():
        raise ValueError("查询字符串不能为空")

    started_at = time.time()
    logger.info("=" * 60)
    logger.info("RAG 问答开始 | query='%s...' | history_rounds=%d",
                query[:80], len(chat_history) if chat_history else 0)

    try:
        # 1. 检索 + 重排序
        docs: List[Document] = _retrieve_for_query(query)

        if not docs:
            logger.info("未检索到相关文档")
            return {
                "answer": _NO_DOCS_ANSWER,
                "sources": [],
                "status": "success",
                "error": None,
                "elapsed_seconds": round(time.time() - started_at, 2),
            }

        logger.info("检索命中 %d 条文档", len(docs))

        # 2. 构建上下文
        context_text, sources_meta = _build_context(docs)
        logger.debug("上下文长度: %d 字符", len(context_text))

        # 3. 调用 LLM
        llm = _get_llm()
        messages = _build_messages(query, context_text, chat_history)
        logger.debug("Prompt 消息数: %d", len(messages))

        response = llm.invoke(messages)
        answer = response.content.strip() if hasattr(response, "content") else str(response)

        # 4. 解析引用
        cited_indices = _parse_citation_indices(answer)
        cited_sources = [s for s in sources_meta if s["index"] in cited_indices]
        if not cited_sources:
            cited_sources = sources_meta

        elapsed = round(time.time() - started_at, 2)
        logger.info(
            "RAG 问答完成 | 耗时 %.2fs | 检索 %d/%d 条 | 回答 %d 字符 | 引用 %d 个来源",
            elapsed, len(docs), len(docs), len(answer), len(cited_sources),
        )

        return {
            "answer": answer,
            "sources": cited_sources,
            "status": "success",
            "error": None,
            "elapsed_seconds": elapsed,
        }

    except AuthenticationError as exc:
        logger.error("OpenAI 认证失败: %s", exc)
        return _error_result("API 密钥无效或已过期，请检查 .env 中的 OPENAI_API_KEY 配置。")

    except RateLimitError as exc:
        logger.error("OpenAI 频率限制: %s", exc)
        return _error_result("API 调用频率已达上限，请稍后重试或检查账户配额。")

    except APITimeoutError as exc:
        logger.error("LLM 请求超时: %s", exc)
        return _error_result("大模型响应超时，请稍后重试。如频繁出现请调大超时时间或切换模型。")

    except APIError as exc:
        logger.error("OpenAI API 异常: %s", exc)
        return _error_result(f"大模型服务异常: {exc}")

    except Exception as exc:
        logger.error("RAG 引擎未知异常: %s", exc, exc_info=True)
        return _error_result(f"系统内部错误，请联系管理员。详情: {exc}")


def stream_answer(
    query: str,
    chat_history: Optional[List[Tuple[str, str]]] = None,
) -> Generator[str, None, Dict[str, Any]]:
    """以流式方式执行增强 RAG 问答，逐 token 产出。

    供 Streamlit 前端通过 ``st.write_stream()`` 消费。

    Args:
        query:        用户提问。
        chat_history: 可选多轮对话历史。

    Yields:
        str: LLM 实时产出的 token。

    Returns:
        dict: 结构化问答结果。
    """
    if not query or not query.strip():
        msg = "查询字符串不能为空"
        yield msg
        return _error_result(msg)

    started_at = time.time()
    logger.info("=" * 60)
    logger.info("流式 RAG 开始 | query='%s...' | history_rounds=%d",
                query[:80], len(chat_history) if chat_history else 0)

    # ---- 1. 检索 + 重排序 ----
    try:
        docs: List[Document] = _retrieve_for_query(query)
    except Exception as exc:
        logger.error("流式问答检索失败: %s", exc)
        msg = f"❌ 向量检索失败: {exc}"
        yield msg
        return _error_result(msg)

    if not docs:
        logger.info("流式问答：未检索到相关文档")
        yield _NO_DOCS_ANSWER
        return {
            "answer": _NO_DOCS_ANSWER,
            "sources": [],
            "status": "success",
            "error": None,
            "elapsed_seconds": round(time.time() - started_at, 2),
        }

    logger.info("检索命中 %d 条文档", len(docs))

    # ---- 2. 构建上下文 ----
    context_text, sources_meta = _build_context(docs)
    logger.debug("上下文长度: %d 字符", len(context_text))

    # ---- 3. 流式生成 ----
    try:
        llm = _get_llm()
        messages = _build_messages(query, context_text, chat_history)
        logger.debug("Prompt 消息数: %d", len(messages))

        full_response = ""
        for chunk in llm.stream(messages):
            content = chunk.content if hasattr(chunk, "content") else str(chunk)
            full_response += content
            yield content

    except AuthenticationError as exc:
        logger.error("流式问答认证失败: %s", exc)
        msg = "❌ API 密钥无效或已过期，请检查 .env 中的 OPENAI_API_KEY 配置。"
        yield msg
        return _error_result(msg)

    except RateLimitError as exc:
        logger.error("流式问答频率限制: %s", exc)
        msg = "❌ API 调用频率已达上限，请稍后重试。"
        yield msg
        return _error_result(msg)

    except APITimeoutError as exc:
        logger.error("流式问答超时: %s", exc)
        msg = "❌ 大模型响应超时，请稍后重试。"
        yield msg
        return _error_result(msg)

    except APIError as exc:
        logger.error("流式问答 API 异常: %s", exc)
        msg = f"❌ 大模型服务异常: {exc}"
        yield msg
        return _error_result(msg)

    except Exception as exc:
        logger.error("流式问答未知异常: %s", exc, exc_info=True)
        msg = f"❌ 系统内部错误: {exc}"
        yield msg
        return _error_result(msg)

    # ---- 4. 后处理 ----
    cited_indices = _parse_citation_indices(full_response)
    cited_sources = [s for s in sources_meta if s["index"] in cited_indices]
    if not cited_sources:
        cited_sources = sources_meta

    elapsed = round(time.time() - started_at, 2)
    logger.info(
        "流式 RAG 完成 | 耗时 %.2fs | 检索 %d 条 | 回答 %d 字符 | 引用 %d 个来源",
        elapsed, len(docs), len(full_response), len(cited_sources),
    )

    return {
        "answer": full_response,
        "sources": cited_sources,
        "status": "success",
        "error": None,
        "elapsed_seconds": elapsed,
    }


def retrieve(query: str, k: Optional[int] = None) -> List[Document]:
    """仅执行检索（含重排序），不经过 LLM 生成。

    Args:
        query: 查询字符串。
        k:     返回数量，默认从配置读取。

    Returns:
        相关 Document 列表。
    """
    if k is not None:
        original = config.TOP_K
        config.TOP_K = k
        try:
            return _retrieve_for_query(query)
        finally:
            config.TOP_K = original
    return _retrieve_for_query(query)


def ingest_documents(documents: List[Document]) -> None:
    """将文档块写入向量库（带自动去重）。"""
    vector_store.add_documents_to_store(documents)
