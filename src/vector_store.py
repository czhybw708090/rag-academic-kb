"""Persist indexed chunks and an atomic catalog of active document versions.

One running UI or API process should own a local index. Inactive chunks are kept
for recovery and never enter retrieval. A failed write never replaces a live version.
"""
import hashlib
import json
import logging
import sqlite3
import threading
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from chromadb.config import Settings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from config import config
from src.document_loader import LOADER_MAP, load_single_file
from src.exceptions import DocumentLoadError, EmbeddingError, VectorStoreError

logger = logging.getLogger(__name__)
_manifest_name = "rag_catalog.sqlite3"
_store_lock = threading.RLock()
_store: Optional[Chroma] = None
_embeddings = None


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    filename: str
    chunks: int
    added: int
    outcome: str


def _get_embeddings():
    global _embeddings
    with _store_lock:
        if _embeddings is None:
            try:
                if config.EMBEDDING_PROVIDER == "local":
                    _embeddings = HuggingFaceEmbeddings(
                        model_name=config.LOCAL_EMBEDDING_MODEL,
                        model_kwargs={"device": "cpu"},
                        encode_kwargs={"normalize_embeddings": True},
                    )
                elif config.EMBEDDING_PROVIDER == "openai":
                    if not config.OPENAI_API_KEY:
                        raise EmbeddingError("OpenAI 嵌入需要 OPENAI_API_KEY。")
                    _embeddings = OpenAIEmbeddings(
                        model=config.EMBEDDING_MODEL, api_key=config.OPENAI_API_KEY)
                else:
                    raise EmbeddingError("不支持此嵌入提供商。")
            except EmbeddingError:
                raise
            except Exception:
                logger.warning("无法初始化嵌入模型（%s）", config.EMBEDDING_PROVIDER)
                raise EmbeddingError("无法初始化嵌入模型；请检查配置和模型是否可用。") from None
        return _embeddings


def _compute_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _fetch_existing_keys(store):
    """Legacy helper kept for existing callers; ingestion uses the catalog instead."""
    return {(m.get("source", ""), m["doc_hash"]) for m in
            (store.get(include=["metadatas"]).get("metadatas") or []) if m and m.get("doc_hash")}


@contextmanager
def _catalog():
    root = Path(config.CHROMA_PERSIST_DIR)
    path = root / _manifest_name
    if not path.exists() and (root / "chroma.sqlite3").is_file():
        raise VectorStoreError("这是旧版知识库。请选择新的索引目录，从原文档重新导入，旧库不会被修改。")
    root.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Keep setup separate from the caller's transaction.
        conn.execute("""CREATE TABLE IF NOT EXISTS index_info (
                        key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY, filename TEXT NOT NULL, digest TEXT NOT NULL,
                        version_key TEXT NOT NULL, chunks INTEGER NOT NULL)""")
        conn.execute("CREATE INDEX IF NOT EXISTS docs_digest ON documents(digest)")
        signature = json.dumps([config.EMBEDDING_PROVIDER, config.embedding_model,
                                config.CHUNK_SIZE, config.CHUNK_OVERLAP], ensure_ascii=False)
        row = conn.execute("SELECT value FROM index_info WHERE key='signature'").fetchone()
        if row is None:
            conn.execute("INSERT OR IGNORE INTO index_info VALUES ('signature', ?)", (signature,))
            conn.commit()
            row = conn.execute("SELECT value FROM index_info WHERE key='signature'").fetchone()
        if row["value"] != signature:
            raise VectorStoreError("嵌入模型或分块设置已改变，请使用新目录重建索引。")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_vector_store() -> Chroma:
    global _store
    with _store_lock:
        if _store is not None:
            return _store
        try:
            with _catalog():
                pass
            _store = Chroma(
                collection_name="academic_kb_v2", persist_directory=config.CHROMA_PERSIST_DIR,
                client_settings=Settings(anonymized_telemetry=False, is_persistent=True,
                                         persist_directory=config.CHROMA_PERSIST_DIR),
                embedding_function=_get_embeddings(),
            )
            # Force connection and database initialization before reporting ready.
            _store._collection.count()
        except (EmbeddingError, VectorStoreError):
            _store = None
            raise
        except Exception:
            _store = None
            logger.warning("无法初始化向量库")
            raise VectorStoreError("知识库不可用，请检查索引目录和嵌入模型。") from None
        return _store


def index_document(filename: str, chunks: list[Document], digest: str,
                   document_id: str | None = None) -> IngestResult:
    """Stage stable chunk IDs, then publish the version in one catalog transaction."""
    chunks = [c for c in chunks if c.page_content.strip()]
    if not chunks:
        raise DocumentLoadError("文档没有可索引的文本。扫描 PDF 需先做 OCR。")
    store = init_vector_store()
    with _catalog() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if document_id is not None:
            match = conn.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
            if not match:
                raise DocumentLoadError("找不到要更新的文档 ID。")
            if match["digest"] != digest:
                match = None
        else:
            match = conn.execute("SELECT * FROM documents WHERE digest=? ORDER BY id LIMIT 1",
                                 (digest,)).fetchone()
        if match:
            return IngestResult(match["id"], match["filename"], match["chunks"], 0, "duplicate")

        logical_id = document_id or uuid.uuid4().hex
        version_key = f"{logical_id}:{digest}"
        try:
            for start in range(0, len(chunks), 128):
                batch = chunks[start:start + 128]
                docs = [Document(
                    page_content=doc.page_content,
                    metadata={
                        **{k: v for k, v in doc.metadata.items()
                           if v is not None and isinstance(v, (str, int, float, bool))},
                        "source": filename, "document_id": logical_id, "version_key": version_key,
                        "doc_hash": _compute_hash(doc.page_content),
                    },
                ) for doc in batch]
                ids = [_compute_hash(f"{version_key}:{i}") for i in range(start, start + len(batch))]
                store.add_documents(docs, ids=ids)
            conn.execute(
                """INSERT INTO documents VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET filename=excluded.filename, digest=excluded.digest,
                   version_key=excluded.version_key, chunks=excluded.chunks""",
                (logical_id, filename, digest, version_key, len(chunks)),
            )
        except Exception:
            logger.warning("创建文档版本失败，未切换活动版本")
            raise VectorStoreError("文档入库失败，已有版本未被替换。") from None
        return IngestResult(logical_id, filename, len(chunks), len(chunks),
                            "updated" if document_id else "added")


def ingest_file(filename: str, content: bytes, document_id: str | None = None) -> IngestResult:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    suffix = Path(name).suffix.lower()
    if suffix not in LOADER_MAP:
        raise DocumentLoadError("不支持此格式；请选择 PDF、DOCX、TXT 或 Markdown。")
    if len(content) > config.MAX_FILE_MB * 1024**2:
        raise DocumentLoadError(f"单个文件不能超过 {config.MAX_FILE_MB} MiB。")
    if not content:
        raise DocumentLoadError("文件是空的。")
    with TemporaryDirectory(prefix="rag-") as directory:
        path = Path(directory) / ("upload" + suffix)
        path.write_bytes(content)
        try:
            chunks = load_single_file(str(path))
        except DocumentLoadError:
            raise DocumentLoadError(f"无法读取 {name}，请检查文件格式或是否损坏。") from None
    return index_document(name, chunks, hashlib.sha256(content).hexdigest(), document_id)


def add_documents_to_store(documents: list[Document]) -> None:
    """Maintain the Python helper for callers that already hold parsed documents."""
    groups = defaultdict(list)
    for doc in documents:
        groups[doc.metadata.get("source", "unknown")].append(doc)
    for source, chunks in groups.items():
        digest = _compute_hash(json.dumps([d.page_content for d in chunks], ensure_ascii=False))
        index_document(str(source), chunks, digest)


def kb_stats(*, probe: bool = False) -> dict[str, int]:
    store = init_vector_store()
    if probe:
        store._collection.count()
    with _catalog() as conn:
        count, chunks = conn.execute("SELECT COUNT(*), COALESCE(SUM(chunks), 0) FROM documents").fetchone()
    return {"documents": count, "chunks": chunks}


def list_documents() -> list[dict]:
    init_vector_store()
    with _catalog() as conn:
        return [dict(row) for row in conn.execute(
            "SELECT id, filename, chunks FROM documents ORDER BY filename, id")]


def similarity_search(query: str, top_k: int | None = None) -> list[Document]:
    if not query or not query.strip():
        raise ValueError("查询字符串不能为空")
    k = config.TOP_K if top_k is None else top_k
    if not 1 <= k <= 100:
        raise ValueError("检索条数必须在 1–100 之间")
    store = init_vector_store()
    with _catalog() as conn:
        active = [row[0] for row in conn.execute("SELECT version_key FROM documents")]
    if not active:
        return []
    try:
        return store.similarity_search(query, k=k, filter={"version_key": {"$in": active}})
    except Exception:
        logger.warning("向量检索失败")
        raise VectorStoreError("知识库检索暂时不可用，请稍后重试。") from None
