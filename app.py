"""
企业学术知识库 RAG 智能问答系统 — Streamlit 前端入口

启动方式:
    streamlit run app.py
"""

import logging
import logging.handlers
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile as StUploadedFile

# ---------------------------------------------------------------------------
# 确保项目根目录在 sys.path 中
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# 日志系统初始化（必须在导入其他模块前配置完成）
# ---------------------------------------------------------------------------

def _setup_logging() -> None:
    """配置日志系统：控制台 + 文件双输出，按天自动轮转。

    日志文件路径：logs/rag_system.log。
    轮转策略：每天午夜切割，保留 30 天历史。
    """
    from config import config as cfg  # 延迟导入避免循环

    log_dir = Path(cfg.LOG_FILE).parent
    log_dir.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO))

    # 清除已有 handler（避免 Streamlit 重复渲染导致重复添加）
    root_logger.handlers.clear()

    # 统一格式
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler（INFO 及以上）
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    root_logger.addHandler(console)

    # 文件 handler（按天轮转，DEBUG 及以上）
    file_handler = logging.handlers.TimedRotatingFileHandler(
        cfg.LOG_FILE,
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8",
    )
    file_handler.suffix = "%Y-%m-%d"
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    root_logger.addHandler(file_handler)

    # 降低第三方库日志噪音
    for noisy in ["chromadb", "urllib3", "openai", "httpx", "sentence_transformers", "FlagEmbedding"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.getLogger("app").info("═" * 50)
    logging.getLogger("app").info("日志系统就绪 | 级别: %s | 文件: %s | 按天轮转(保留30天)",
                                 cfg.LOG_LEVEL, cfg.LOG_FILE)


_setup_logging()

# ---------------------------------------------------------------------------
# 项目模块导入
# ---------------------------------------------------------------------------
from config import config
from src.document_loader import load_single_file, load_all_documents
from src.vector_store import init_vector_store, add_documents_to_store
from src.rag_engine import stream_answer
from src.reranker import is_reranker_available
from src.exceptions import RAGException, friendly_error

logger = logging.getLogger("app")

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
RAW_DIR = config.RAW_DIR
SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]

# ---------------------------------------------------------------------------
# 页面配置
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="企业学术知识库 RAG 智能问答",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 自定义 CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    header[data-testid="stHeader"] { display: none; }
    footer[data-testid="stFooter"] { display: none; }
    #MainMenu { display: none; }

    .main-title { font-size: 1.75rem; font-weight: 600; color: #1a1a2e; margin-bottom: 0.25rem; }
    .main-subtitle { font-size: 0.875rem; color: #6b7280; margin-bottom: 1rem; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%); }

    .source-header { font-size: 0.8rem; color: #4b5563; margin-bottom: 0.25rem; }
    .source-snippet {
        font-size: 0.78rem; color: #6b7280; background: #f9fafb;
        border-left: 3px solid #e5e7eb; padding: 0.5rem 0.75rem;
        border-radius: 0 4px 4px 0; margin: 0.25rem 0 0.5rem 0; line-height: 1.5;
    }

    .badge-success { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; border-radius: 999px; padding: 0.15rem 0.65rem; font-size: 0.7rem; font-weight: 500; display: inline-block; }
    .badge-warning { background: #fffbeb; color: #92400e; border: 1px solid #fcd34d; border-radius: 999px; padding: 0.15rem 0.65rem; font-size: 0.7rem; font-weight: 500; display: inline-block; }
    .badge-info { background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; border-radius: 999px; padding: 0.15rem 0.65rem; font-size: 0.7rem; font-weight: 500; display: inline-block; }

    [data-testid="stChatInput"] textarea { border-radius: 12px !important; }
    .stButton > button { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ===================================================================
# 会话状态初始化
# ===================================================================

DEFAULTS: Dict[str, Any] = {
    "messages": [],            # 聊天记录
    "initialized": False,      # 向量库是否已初始化
    "top_k": config.TOP_K,     # 检索数量
    "use_rerank": config.USE_RERANK,  # 重排序开关
    "memory_window": config.MEMORY_WINDOW,  # 记忆窗口
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def _init_kb() -> None:
    """页面加载时初始化知识库引擎（含配置校验）。"""
    if not st.session_state.initialized:
        with st.spinner("正在初始化知识库引擎..."):
            try:
                config.validate(strict=True)
                init_vector_store()
                st.session_state.initialized = True
                logger.info("知识库引擎初始化完成\n%s", config.display())
            except RAGException as exc:
                st.error(f"启动失败: {exc.user_msg}")
                logger.error("初始化失败: %s", exc.detail)
            except Exception as exc:
                st.error(f"知识库初始化失败: {exc}")
                logger.error("初始化失败: %s", exc, exc_info=True)


def _get_kb_stats() -> Dict[str, int]:
    """获取知识库统计信息（API Key 未配置时安全降级）。"""
    if not _get_active_key():
        return {"document_count": 0, "chunk_count": 0}
    try:
        store = init_vector_store()
        result = store.get()
        metadatas = result.get("metadatas") or [] if result else []
        chunk_count = len(metadatas)
        sources: set = set()
        for meta in metadatas:
            if meta and meta.get("source"):
                sources.add(meta["source"])
        return {"document_count": len(sources), "chunk_count": chunk_count}
    except Exception:
        return {"document_count": 0, "chunk_count": 0}


def _get_active_key() -> str:
    """返回当前 Provider 对应的 API Key。"""
    if config.LLM_PROVIDER == "deepseek":
        return config.DEEPSEEK_API_KEY
    return config.OPENAI_API_KEY


def _require_api_key() -> bool:
    """检查当前 Provider 的 API Key 是否已配置。

    Returns:
        True 如果 API Key 已配置，否则显示错误并返回 False。
    """
    key = _get_active_key()
    if not key:
        key_name = "DEEPSEEK_API_KEY" if config.LLM_PROVIDER == "deepseek" else "OPENAI_API_KEY"
        st.error(f"⚠️ 请先在 `.env` 文件中配置 `{key_name}` 后再执行此操作。")
        return False
    return True


def _clear_kb() -> None:
    """清空知识库：删除向量集合 + 清空原始文件。"""
    if not _require_api_key():
        return
    try:
        store = init_vector_store()
        store.delete_collection()
        import src.vector_store as vs
        vs._store = None
        init_vector_store()
        for f in RAW_DIR.glob("*"):
            if f.is_file() and f.suffix.lstrip(".") in SUPPORTED_TYPES:
                f.unlink()
        st.session_state.messages = []
        logger.info("知识库已清空")
    except Exception as exc:
        st.error(f"清空失败: {exc}")
        logger.error("清空知识库异常: %s", exc, exc_info=True)


def _save_uploaded_file(uploaded: StUploadedFile) -> Path:
    """保存 Streamlit UploadedFile 到 data/raw/。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / uploaded.name
    with open(dest, "wb") as f:
        f.write(uploaded.getbuffer())
    return dest


def _process_document_file(file_path: Path) -> int:
    """加载单个文件并入库，返回 chunk 数量。"""
    chunks = load_single_file(str(file_path))
    add_documents_to_store(chunks)
    logger.info("文档入库: %s (%d 块)", file_path.name, len(chunks))
    return len(chunks)


def _handle_file_upload(uploaded_files: List) -> None:
    """处理用户上传文档：保存 → 加载 → 入向量库。"""
    if not _require_api_key():
        return
    total_chunks = 0
    success_files: List[str] = []
    failed_files: List[str] = []

    progress_bar = st.progress(0, text="正在处理文档...")
    total = len(uploaded_files)

    for i, uploaded in enumerate(uploaded_files):
        ext = Path(uploaded.name).suffix.lstrip(".").lower()
        if ext not in SUPPORTED_TYPES:
            failed_files.append(f"{uploaded.name}（格式不支持）")
            progress_bar.progress((i + 1) / total)
            continue
        try:
            file_path = _save_uploaded_file(uploaded)
            n = _process_document_file(file_path)
            total_chunks += n
            success_files.append(f"{uploaded.name}（{n} 块）")
        except Exception as exc:
            failed_files.append(f"{uploaded.name}（{exc}）")
            logger.error("文档 '%s' 处理失败: %s", uploaded.name, exc, exc_info=True)
        progress_bar.progress((i + 1) / total, text=f"已处理 {i + 1}/{total}...")

    progress_bar.empty()

    if success_files:
        st.toast(f"✅ 成功导入 {len(success_files)} 个文档，共 {total_chunks} 个文本块", icon="✅")
        logger.info("批量上传完成: 成功 %d, 失败 %d, 共 %d 块", len(success_files), len(failed_files), total_chunks)
    if failed_files:
        st.warning("以下文件导入失败:\n" + "\n".join(f"• {f}" for f in failed_files))


def _handle_folder_import(folder_path: str) -> None:
    """批量导入指定文件夹下的所有支持文档。"""
    if not _require_api_key():
        return
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        st.error(f"文件夹不存在: {folder_path}")
        return

    with st.spinner(f"正在扫描文件夹: {folder_path} ..."):
        try:
            chunks = load_all_documents(str(folder))
            if not chunks:
                st.warning("该文件夹中未找到支持的文档文件。")
                logger.warning("文件夹 '%s' 中无支持的文档", folder_path)
                return
            add_documents_to_store(chunks)
            st.toast(f"✅ 文件夹批量导入完成，共 {len(chunks)} 个文本块", icon="📂")
            logger.info("文件夹批量导入: '%s' → %d 块", folder_path, len(chunks))
        except Exception as exc:
            st.error(f"文件夹导入失败: {exc}")
            logger.error("文件夹导入异常 '%s': %s", folder_path, exc, exc_info=True)


# ===================================================================
# ---- 侧边栏 ----
# ===================================================================

with st.sidebar:
    st.markdown("## ⚙️ 系统控制台")

    # ---- 文档上传区 ----
    st.markdown("### 📄 文档上传")
    st.caption(f"支持格式：{', '.join(SUPPORTED_TYPES).upper()}")

    uploaded = st.file_uploader(
        "拖拽或点击上传学术文档",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="file_uploader",
    )

    if uploaded and st.button("📥 导入知识库", type="primary", use_container_width=True):
        _handle_file_upload(uploaded)
        st.rerun()

    # ---- 批量文件夹导入 ----
    st.markdown("### 📂 批量文件夹导入")
    folder_path = st.text_input(
        "本地文件夹路径",
        placeholder="例如: /Users/me/papers/ 或 C:\\papers\\",
        key="folder_input",
    )
    if folder_path and st.button("📂 导入该文件夹全部文档", use_container_width=True):
        _handle_folder_import(folder_path)

    st.divider()

    # ---- 知识库概览 ----
    st.markdown("### 📊 知识库概览")
    stats = _get_kb_stats()
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("📁 文档数", stats["document_count"])
    with col_b:
        st.metric("📝 文本块", stats["chunk_count"])

    st.divider()

    # ---- 检索与模型参数 ----
    st.markdown("### ⚙️ 检索参数")

    new_top_k = st.slider(
        "Top-K 检索数量",
        min_value=1, max_value=20,
        value=st.session_state.top_k, step=1,
        help="最终返回的最相关文本块数量",
    )
    if new_top_k != st.session_state.top_k:
        st.session_state.top_k = new_top_k
        config.TOP_K = new_top_k

    # 重排序开关
    reranker_available = is_reranker_available()
    use_rerank = st.checkbox(
        "启用 BGE 重排序（提升精度）",
        value=st.session_state.use_rerank and reranker_available,
        disabled=not reranker_available,
        help="先粗排取更多结果，再用 BGE Reranker 精排" if reranker_available else "需要安装: pip install FlagEmbedding",
    )
    if use_rerank != st.session_state.use_rerank:
        st.session_state.use_rerank = use_rerank
        config.USE_RERANK = use_rerank

    if use_rerank:
        st.caption(f"<span class='badge-info'>Rerank: {config.RERANK_MODEL.split('/')[-1]}</span>", unsafe_allow_html=True)

    # 多轮记忆
    memory_window = st.slider(
        "多轮记忆窗口",
        min_value=0, max_value=20,
        value=st.session_state.memory_window, step=2,
        help="0 = 无记忆，仅当前问题；N = 保留最近 N 轮对话",
    )
    if memory_window != st.session_state.memory_window:
        st.session_state.memory_window = memory_window
        config.MEMORY_WINDOW = memory_window

    st.divider()

    # ---- 清空知识库 ----
    st.markdown("### 🗑️ 危险操作")
    if "confirm_clear" not in st.session_state:
        st.session_state.confirm_clear = False

    if not st.session_state.confirm_clear:
        if st.button("🗑️ 清空知识库", type="secondary", use_container_width=True):
            st.session_state.confirm_clear = True
            st.rerun()
    else:
        st.warning("此操作将永久删除所有已入库文档，不可恢复！")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("✅ 确认清空", type="primary", use_container_width=True):
                _clear_kb()
                st.session_state.confirm_clear = False
                st.toast("知识库已清空", icon="🗑️")
                time.sleep(0.5)
                st.rerun()
        with c2:
            if st.button("❌ 取消", use_container_width=True):
                st.session_state.confirm_clear = False
                st.rerun()

    st.divider()

    # ---- 底部状态 ----
    rerank_status = "✅ 可用" if reranker_available else "⚠️ 未安装"
    mem_status = f"📝 {config.MEMORY_WINDOW} 轮"
    st.caption(
        f"模型: `{config.LLM_MODEL}`  \n"
        f"嵌入: `{config.EMBEDDING_MODEL}`  \n"
        f"重排序: {rerank_status}  \n"
        f"记忆: {mem_status}"
    )

# ===================================================================
# ---- 主界面 ----
# ===================================================================

st.markdown('<p class="main-title">📚 企业学术知识库 RAG 智能问答系统</p>', unsafe_allow_html=True)
st.markdown('<p class="main-subtitle">LangChain + ChromaDB + BGE Reranker · 学术文档检索增强生成</p>', unsafe_allow_html=True)

# ---- API Key 必须在初始化知识库之前检查 ----
if config.LLM_PROVIDER == "deepseek":
    _required_key = config.DEEPSEEK_API_KEY
    _key_name = "DEEPSEEK_API_KEY"
    _key_example = "DEEPSEEK_API_KEY=sk-your-deepseek-key"
else:
    _required_key = config.OPENAI_API_KEY
    _key_name = "OPENAI_API_KEY"
    _key_example = "OPENAI_API_KEY=sk-your-openai-key"

if not _required_key:
    st.warning(f"⚠️ 未配置 `{_key_name}`（当前 LLM Provider: {config.LLM_PROVIDER}）")
    st.info(f"""
    **配置步骤：**
    1. 编辑项目根目录下的 `.env` 文件
    2. 填入 `{_key_example}`
    3. 重启应用：`streamlit run app.py`

    **提示**：如需切换 LLM Provider，修改 `.env` 中 `LLM_PROVIDER=openai` 或 `LLM_PROVIDER=deepseek`。
    """)
    st.stop()

_init_kb()
st.divider()

# ---- 渲染聊天记录 ----
for msg in st.session_state.messages:
    avatar = "🧑‍🔬" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

        # 引用来源（助手消息）
        if msg["role"] == "assistant" and msg.get("sources"):
            n_src = len(msg["sources"])
            label = f"📖 引用来源（{n_src} 条）"
            with st.expander(label, expanded=False):
                for src in msg["sources"]:
                    page_info = f" · 第 {src['page']} 页" if src.get("page") else ""
                    score_info = f" · 相关性 {src['rerank_score']:.3f}" if src.get("rerank_score") else ""
                    st.markdown(
                        f'<p class="source-header">'
                        f'📎 <strong>{src["source"]}</strong>{page_info}{score_info}'
                        f'</p>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f'<p class="source-snippet">{src["snippet"]}</p>', unsafe_allow_html=True)

# ---- 聊天输入 ----
if prompt := st.chat_input("💬 请输入您的学术问题…", key="chat_input"):
    # 1. 记录用户消息
    st.session_state.messages.append({
        "role": "user", "content": prompt,
        "sources": [], "timestamp": time.time(),
    })
    with st.chat_message("user", avatar="🧑‍🔬"):
        st.markdown(prompt)

    # 2. 构建多轮对话历史
    history_tuples = []
    msgs = st.session_state.messages
    window = st.session_state.memory_window
    if window > 0:
        # 取最近 window 轮完整的人机对话
        recent = [m for m in msgs[-(window * 2):] if m["role"] in ("user", "assistant")]
        for i in range(0, len(recent) - 1, 2):
            if recent[i]["role"] == "user" and recent[i + 1]["role"] == "assistant":
                history_tuples.append((recent[i]["content"], recent[i + 1]["content"]))
        if history_tuples:
            logger.debug("Chat 历史: %d 轮", len(history_tuples))

    # 3. 流式生成回答
    with st.chat_message("assistant", avatar="🤖"):
        gen = stream_answer(prompt, history_tuples or None)
        full_response = ""
        message_placeholder = st.empty()
        result: Dict[str, Any] = {"answer": "", "sources": [], "status": "success", "error": None}
        try:
            while True:
                try:
                    chunk = next(gen)
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")
                except StopIteration as stop:
                    # 获取生成器的 return 值
                    if stop.value and isinstance(stop.value, dict):
                        result = stop.value
                    else:
                        result["answer"] = full_response
                    break
            message_placeholder.markdown(full_response)

            if result["status"] == "error":
                st.error(result.get("error", "未知错误"))
                answer_text = result.get("answer", full_response)
            else:
                answer_text = result.get("answer", full_response)
        except Exception as exc:
            answer_text = f"❌ {friendly_error(exc)}"
            result = {"answer": answer_text, "sources": [], "status": "error", "error": str(exc)}
            st.error(answer_text)
            logger.error("Chat 异常: %s", exc, exc_info=True)

    # 4. 记录助手消息
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_text,
        "sources": result.get("sources", []),
        "timestamp": time.time(),
    })

    # 5. 刷新以渲染来源引用
    st.rerun()
