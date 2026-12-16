"""Local Streamlit entry point. The current conversation belongs to one session."""
import logging
from pathlib import Path

import streamlit as st

from config import config
from src.exceptions import RAGException, friendly_error
from src.rag_engine import stream_answer
from src.reranker import is_reranker_available
from src.vector_store import ingest_file, kb_stats, list_documents

logging.basicConfig(level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
logger = logging.getLogger(__name__)
st.set_page_config(page_title="学术知识库 RAG", page_icon="📚", layout="wide")
st.title("📚 企业学术知识库")
st.caption("文档检索、连续问答与来源核对")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("upload_feedback", [])

try:
    config.validate(require_generation=False)
    with st.spinner("正在检查知识库；本地 BGE 首次启动可能需要下载模型。"):
        stats = kb_stats()
        records = list_documents()
except RAGException as exc:
    st.error(exc.user_msg)
    st.stop()
except Exception as exc:
    logger.warning("知识库不可用: %s", type(exc).__name__)
    st.error("知识库暂时不可用，请检查服务配置。")
    st.stop()

with st.sidebar:
    st.header("知识库")
    cols = st.columns(2)
    cols[0].metric("文档数", stats["documents"])
    cols[1].metric("文本块", stats["chunks"])
    st.caption(f"支持 PDF / DOCX / TXT / Markdown。单文件上限 {config.MAX_FILE_MB} MiB，"
               f"每批最多 {config.MAX_BATCH_FILES} 个。")
    choices = {row["id"]: f'{row["filename"]} · {row["id"][:8]}' for row in records}
    update_id = st.selectbox("更新已有文档（可选）", options=[None, *choices],
                             format_func=lambda value: choices[value] if value else "新增 / 去重")
    uploaded = st.file_uploader("选择文档", type=["pdf", "docx", "txt", "md"],
                                accept_multiple_files=True, key="file_uploader")
    if st.button("导入知识库", disabled=not uploaded):
        results = []
        if len(uploaded) > config.MAX_BATCH_FILES:
            results.append(("error", f"每批最多 {config.MAX_BATCH_FILES} 个文件。"))
        elif update_id and len(uploaded) != 1:
            results.append(("error", "更新已有文档时请只选一个文件。"))
        else:
            for file in uploaded:
                try:
                    if file.size > config.MAX_FILE_MB * 1024**2:
                        raise ValueError(f"单个文件最大 {config.MAX_FILE_MB} MiB。")
                    result = ingest_file(file.name, file.getvalue(), update_id)
                    labels = {"duplicate": "已存在，未重复入库", "updated": "已更新", "added": "已导入"}
                    results.append(("success", f"{result.filename}：{labels[result.outcome]}，"
                                               f"新增 {result.added} 块。"))
                except RAGException as exc:
                    results.append(("error", exc.user_msg))
                except (ValueError, OSError):
                    results.append(("error", f"{Path(file.name).name}：未能导入或超出大小限制。"))
                except Exception as exc:
                    logger.warning("导入失败: %s", type(exc).__name__)
                    results.append(("error", "未能导入，请检查知识库后重试。"))
        st.session_state.upload_feedback = results
        st.rerun()

    for level, feedback in st.session_state.upload_feedback:
        getattr(st, level)(feedback)
    st.divider()
    st.subheader("检索参数")
    top_k = st.slider("Top-K 检索数量", 1, 20, value=config.TOP_K, key="top_k")
    reranker_available = is_reranker_available()
    use_rerank = st.checkbox("启用 BGE 重排序", value=config.USE_RERANK and reranker_available,
                             disabled=not reranker_available, key="use_rerank")
    window = st.slider("多轮记忆窗口", 0, 20, value=config.MEMORY_WINDOW, key="memory_window",
                       help="0 表示不发送历史对话。")
    st.caption(f"生成：{config.LLM_PROVIDER}/{config.generation_model}\n\n"
               f"嵌入：{config.EMBEDDING_PROVIDER}/{config.embedding_model}")
    if not reranker_available:
        st.caption("未安装可选重排依赖，使用向量检索顺序。")
    elif use_rerank:
        st.caption("只有实际计算出分数的来源才会显示重排分数。")
    if st.button("清空本次对话"):
        st.session_state.messages = []
        st.rerun()


def show_result(result):
    if result["status"] == "error":
        st.error(result["error"])
        return
    st.text(result["answer"])
    sources = result.get("sources", [])
    if sources:
        with st.expander(f"引用来源（{len(sources)} 条）"):
            for src in sources:
                page = f' · 第 {src["page"]} 页' if src.get("page") else ""
                score = (f' · 重排分数 {src["rerank_score"]:.3f}'
                         if src.get("rerank_score") is not None else "")
                st.text(f'[来源{src["index"]}] {src["source"]}{page}{score}')
                st.text(src["snippet"])
    elif result.get("citation_status") == "uncited":
        st.warning("这条回答没有有效的知识库引用，请核对后使用。")


records = st.session_state.messages
for entry in records:
    with st.chat_message("user"):
        st.text(entry["question"])
    with st.chat_message("assistant"):
        show_result(entry["result"])

if not config.generation_key:
    st.warning(f"未配置 {config.generation_key_name}，现在可以导入文档，但不能问答。"
               "请在项目根目录创建或编辑 .env 并重启；Docker 请重新执行 docker compose up -d。")
else:
    st.caption("生成回答时，相关文本片段和保留的历史会发送到你配置的模型提供商。")
    prompt = st.chat_input("请输入学术问题", key="chat_input", max_chars=5000)
    if prompt and prompt.strip():
        question = prompt.strip()
        # Each record is one completed request, even if its answer failed.
        good = [(r["question"], r["result"]["answer"]) for r in records
                if r["result"]["status"] == "success"]
        history = good[-window:] if window else []
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            placeholder = st.empty()
            parts = []
            gen = stream_answer(question, history, top_k=top_k, use_rerank=use_rerank,
                                memory_window=window)
            try:
                while True:
                    try:
                        parts.append(next(gen))
                        placeholder.text("".join(parts) + "▌")
                    except StopIteration as stop:
                        result = stop.value
                        break
            except Exception as exc:
                logger.warning("问答出错: %s", type(exc).__name__)
                result = {"status": "error", "error": friendly_error(exc)}
            placeholder.empty()
        records.append({"question": question, "result": result})
        st.rerun()
