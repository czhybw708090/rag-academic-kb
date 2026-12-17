"""Persist indexed chunks and an atomic catalog of active document versions.

One running UI or API process should own a local index. Inactive chunks are kept
for recovery and never enter retrieval. A failed write never replaces a live version.
"""
import hashlib
import importlib.util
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

from chromadb import PersistentClient
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from config import config
from src.document_loader import LOADER_MAP, load_single_file
from src.hybrid import LexicalIndex, evidence_id
from src.exceptions import DocumentLoadError, EmbeddingError, IndexIncompleteError, VectorStoreError

logger = logging.getLogger(__name__)
_manifest_name = "rag_catalog.sqlite3"
_chroma_name = "chroma.sqlite3"
_collection_name = "academic_kb_v2"
_integrity_batch_size = 128
_recovery_message = ("索引不完整：目录清单与向量数据不匹配。请停止服务，从同一份备份恢复整个索引目录"
                     "（包括 Chroma 子目录），或从原文档重建到新目录。已有数据不会自动修复或覆盖。")
_store_lock = threading.RLock()
_store: Optional[Chroma] = None
_embeddings = None
_lexical_cache = None
_LEXICAL_CHUNK_LIMIT = 20000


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
                    if importlib.util.find_spec("sentence_transformers") is None:
                        raise EmbeddingError(
                            "本地 BGE 缺少 sentence-transformers。请运行 "
                            "python -m pip install -r requirements-local.txt；"
                            "若使用 Docker，请设置 INSTALL_LOCAL_EMBEDDING=1 并重新执行 "
                            "docker compose up -d --build。")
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
                if config.EMBEDDING_PROVIDER == "local":
                    raise EmbeddingError(
                        "无法加载本地 BGE 模型。首次需要下载权重；请检查 Hugging Face 网络和磁盘空间，"
                        "或把 LOCAL_EMBEDDING_MODEL 指向已有模型目录（Docker 需使用容器内路径），"
                        "然后重启。") from None
                raise EmbeddingError("无法初始化 OpenAI 嵌入，请检查 OPENAI_API_KEY 与 EMBEDDING_MODEL。") from None
        return _embeddings


def _compute_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _fetch_existing_keys(store):
    """Legacy helper kept for existing callers; ingestion uses the catalog instead."""
    return {(m.get("source", ""), m["doc_hash"]) for m in
            (store.get(include=["metadatas"]).get("metadatas") or []) if m and m.get("doc_hash")}


def _index_exists() -> bool:
    root = Path(config.CHROMA_PERSIST_DIR)
    catalog_file, chroma_file = root / _manifest_name, root / _chroma_name
    if catalog_file.is_file() and chroma_file.is_file():
        return True
    if not catalog_file.exists() and chroma_file.is_file():
        raise IndexIncompleteError("缺少知识库目录清单（也可能是旧版索引）。" + _recovery_message)
    if catalog_file.exists() or chroma_file.exists() or (
        root.is_dir() and any(child.is_dir() for child in root.iterdir())
    ):
        raise IndexIncompleteError(_recovery_message)
    return False


@contextmanager
def _catalog(*, initialize: bool = False):
    root = Path(config.CHROMA_PERSIST_DIR)
    path = root / _manifest_name
    if not initialize and not path.is_file():
        raise IndexIncompleteError(_recovery_message)
    root.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        # Keep setup separate from the caller's transaction.
        if initialize:
            conn.execute("""CREATE TABLE IF NOT EXISTS index_info (
                        key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY, filename TEXT NOT NULL, digest TEXT NOT NULL,
                        version_key TEXT NOT NULL, chunks INTEGER NOT NULL)""")
            conn.execute("CREATE INDEX IF NOT EXISTS docs_digest ON documents(digest)")
        signature = json.dumps([config.EMBEDDING_PROVIDER, config.embedding_model,
                                config.CHUNK_SIZE, config.CHUNK_OVERLAP], ensure_ascii=False)
        row = conn.execute("SELECT value FROM index_info WHERE key='signature'").fetchone()
        if initialize:
            conn.execute("INSERT OR IGNORE INTO index_info VALUES ('signature', ?)", (signature,))
            conn.commit()
            row = conn.execute("SELECT value FROM index_info WHERE key='signature'").fetchone()
        if row is None:
            raise IndexIncompleteError(_recovery_message)
        if row["value"] != signature:
            raise VectorStoreError("嵌入模型或分块设置已改变，请使用新目录重建索引。")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _chunk_ids(version_key: str, start: int, stop: int) -> list[str]:
    return [_compute_hash(f"{version_key}:{index}") for index in range(start, stop)]


def _verify_active_vectors(store: Chroma) -> dict[str, int]:
    """Only active versions are required; old or partially staged versions are ignored."""
    try:
        with _catalog() as conn:
            documents = conn.execute("SELECT id, version_key, chunks FROM documents").fetchall()
        total = 0
        store._collection.count()  # Check the collection, including an empty index.
        for row in documents:
            if row["chunks"] < 1:
                raise IndexIncompleteError(_recovery_message)
            total += row["chunks"]
            for start in range(0, row["chunks"], _integrity_batch_size):
                ids = _chunk_ids(row["version_key"], start, min(start + _integrity_batch_size, row["chunks"]))
                result = store.get(ids=ids, include=["embeddings", "metadatas"])
                if set(result["ids"]) != set(ids):
                    raise IndexIncompleteError(_recovery_message)
                embeddings, metadata = result["embeddings"], result["metadatas"]
                if (embeddings is None or metadata is None or
                    len(embeddings) != len(ids) or len(metadata) != len(ids) or
                    any(vector is None or len(vector) == 0 for vector in embeddings) or
                    any(not item or item.get("version_key") != row["version_key"] or
                        item.get("document_id") != row["id"] for item in metadata)):
                    raise IndexIncompleteError(_recovery_message)
        return {"documents": len(documents), "chunks": total}
    except (EmbeddingError, VectorStoreError):
        raise
    except Exception as exc:
        logger.warning("无法读取知识库索引以验证完整性：%s", type(exc).__name__)
        raise IndexIncompleteError(_recovery_message) from None


def init_vector_store() -> Chroma:
    global _store
    with _store_lock:
        existing = False
        try:
            existing = _index_exists()
            if _store is not None and existing:
                return _store
            # Load the model first on a clean start: a missing model must not leave
            # behind half of a new index.
            embeddings = _get_embeddings()
            if existing:
                with _catalog():
                    pass
            client = PersistentClient(path=config.CHROMA_PERSIST_DIR,
                                      settings=Settings(anonymized_telemetry=False))
            if existing:
                # Chroma's wrapper uses get_or_create; never let it fill in a
                # missing collection in a directory that claims to be a backup.
                client.get_collection(name=_collection_name, embedding_function=None)
            store = Chroma(collection_name=_collection_name, client=client,
                           persist_directory=config.CHROMA_PERSIST_DIR, embedding_function=embeddings)
            if not existing:
                with _catalog(initialize=True):
                    pass
            _verify_active_vectors(store)
            _store = store
        except (EmbeddingError, VectorStoreError):
            _store = None
            raise
        except NotFoundError:
            _store = None
            raise IndexIncompleteError(_recovery_message) from None
        except Exception as exc:
            _store = None
            logger.warning("无法初始化向量库：%s", type(exc).__name__)
            if existing:
                raise IndexIncompleteError(_recovery_message) from None
            raise VectorStoreError("知识库不可用，请检查索引目录权限及磁盘空间。") from None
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
            for start in range(0, len(chunks), _integrity_batch_size):
                batch = chunks[start:start + _integrity_batch_size]
                docs = [Document(
                    page_content=doc.page_content,
                    metadata={
                        **{k: v for k, v in doc.metadata.items()
                           if v is not None and isinstance(v, (str, int, float, bool))},
                        "source": filename, "document_id": logical_id, "version_key": version_key,
                        "doc_hash": _compute_hash(doc.page_content),
                    },
                ) for doc in batch]
                ids = _chunk_ids(version_key, start, start + len(batch))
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
            chunks = load_single_file(str(path), public_name=name)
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
    global _store
    if probe:
        with _store_lock:
            store = init_vector_store()
            try:
                return _verify_active_vectors(store)
            except VectorStoreError:
                _store = None
                raise
    init_vector_store()
    with _catalog() as conn:
        count, chunks = conn.execute("SELECT COUNT(*), COALESCE(SUM(chunks), 0) FROM documents").fetchone()
    return {"documents": count, "chunks": chunks}


def list_documents() -> list[dict]:
    init_vector_store()
    with _catalog() as conn:
        return [dict(row) for row in conn.execute(
            "SELECT id, filename, chunks FROM documents ORDER BY filename, id")]


def similarity_search(query: str, top_k: int | None = None, *, document_ids=()) -> list[Document]:
    if not query or not query.strip():
        raise ValueError("查询字符串不能为空")
    k = config.TOP_K if top_k is None else top_k
    if not 1 <= k <= 100:
        raise ValueError("检索条数必须在 1–100 之间")
    store = init_vector_store()
    with _catalog() as conn:
        rows = conn.execute("SELECT id, version_key FROM documents").fetchall()
    active = [r["version_key"] for r in rows if not document_ids or r["id"] in document_ids]
    if not active:
        return []
    try:
        results = store.similarity_search(query, k=k, filter={"version_key": {"$in": active}})
    except Exception as exc:
        logger.warning("向量检索失败：%s", type(exc).__name__)
        # If persisted data is unreadable, share the recovery guide rather than
        # presenting an empty answer. Other errors may be from the model/API.
        _verify_active_vectors(store)
        raise VectorStoreError("知识库检索暂时不可用，请检查嵌入服务配置后重试。") from None
    if not results:
        raise IndexIncompleteError(_recovery_message)
    return results


def get_lexical_index():
    """Reload atomically when the active versions change; never index retired versions."""
    global _lexical_cache
    store = init_vector_store()
    with _store_lock:
        with _catalog() as conn:
            rows = conn.execute("SELECT version_key, chunks FROM documents ORDER BY id").fetchall()
        active = tuple(r["version_key"] for r in rows)
        if _lexical_cache is not None and _lexical_cache[0] is store and _lexical_cache[1] == active:
            return _lexical_cache[2]
        total = sum(r["chunks"] for r in rows)
        chunks = []
        if active and total <= _LEXICAL_CHUNK_LIMIT:
            for offset in range(0, total, 256):
                got = store.get(where={"version_key": {"$in": list(active)}},
                                include=["documents", "metadatas"], limit=256, offset=offset)
                chunks.extend(Document(page_content=text, metadata=metadata or {})
                              for text, metadata in zip(got["documents"] or [], got["metadatas"] or []))
            if len(chunks) != total:
                _verify_active_vectors(store)
                raise IndexIncompleteError(_recovery_message)
        elif total > _LEXICAL_CHUNK_LIMIT:
            logger.info("本地语料超过混合索引上限，使用向量检索。")
        result = LexicalIndex(chunks)
        _lexical_cache = store, active, result
        return result


def hybrid_candidates(query, k, *, scope=None):
    lexical = get_lexical_index()
    scope = lexical.scope(query) if scope is None else scope
    if not lexical.chunks:
        return similarity_search(query, top_k=k)
    ids = scope.ids
    terms = lexical.keywords(query, scope)
    # Reserve separate coverage for explicit source documents. Strip only
    # matched title/alias terms from sparse search; retain the semantic prompt.
    if len(ids) > 1:
        # Split lookups by the requested paper, rather than expecting an
        # undifferentiated top-k list to find two independent sources.
        each = max(4, k // len(ids))
        groups = [lexical.fusion(similarity_search(query, top_k=each, document_ids=(identity,)),
                                 lexical.candidates(terms, (identity,), each), terms)
                  for identity in ids]
        # Keep locally strongest hits near the top while reserving coverage.
        return [group[i] for i in range(max(map(len, groups), default=0))
                for group in groups if i < len(group)]
    dense = (similarity_search(query, top_k=k, document_ids=ids)
             if ids else similarity_search(query, top_k=k))
    sparse = lexical.candidates(terms, ids, k)
    fused = lexical.fusion(dense, sparse, terms)
    from src.pdf_grid import contains_table_caption, table_name
    if (name:=table_name(query)) is not None:
        grid_matches = [d for d in lexical.chunks
                        if (not ids or d.metadata.get("document_id") in ids)
                        and (d.metadata.get("table_number")==name or (ids and contains_table_caption(d.page_content,name)))]
        present = {evidence_id(d) for d in fused}
        fused += [d for d in grid_matches if evidence_id(d) not in present][:100]
    return fused


def paper_scope(query):
    return get_lexical_index().scope(query)
