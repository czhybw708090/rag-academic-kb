"""
文档加载器模块

负责加载和解析多种格式的学术文档（PDF、DOCX、TXT、MD），
并使用 RecursiveCharacterTextSplitter 进行递归字符分块，
为后续向量化与检索做准备。

对外暴露的核心函数：
    - load_single_file(file_path) -> List[Document]
    - load_all_documents(dir_path)  -> List[Document]
"""

import os
import logging
import re
from typing import List, Dict, Type
from zipfile import ZipFile

from docx import Document as WordDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
)
from langchain_community.document_loaders.base import BaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import config
from src.exceptions import DocumentLoadError, UnsupportedFormatError

# ---------------------------------------------------------------------------
# 模块级日志
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

from pypdf import PdfReader
from src.hybrid import paper_aliases
from src.pdf_grid import layout_grids

# ---------------------------------------------------------------------------
# 支持的文件扩展名 → (Loader 类, 是否需要 encoding 参数)
# ---------------------------------------------------------------------------
class WordLoader(BaseLoader):
    def __init__(self, path: str):
        self.path = path

    def lazy_load(self):
        # Decompressed size is distinct from the upload size of a DOCX.
        with ZipFile(self.path) as archive:
            parts = archive.infolist()
            if len(parts) > 2000 or sum(part.file_size for part in parts) > 80 * 1024**2:
                raise DocumentLoadError("Word 文档解压后过大，无法导入。")
        word = WordDocument(self.path)
        text = []
        for element in word.iter_inner_content():
            if isinstance(element, Paragraph):
                text.append(element.text)
            elif isinstance(element, Table):
                text.extend(" | ".join(cell.text for cell in row.cells) for row in element.rows)
        yield Document(page_content="\n".join(text), metadata={"source": self.path})


LOADER_MAP: Dict[str, Type[BaseLoader]] = {
    ".pdf":  PyPDFLoader,
    ".docx": WordLoader,
    ".txt":  TextLoader,
    ".md":   TextLoader,          # Markdown 本质为纯文本，使用 TextLoader 加载
}


# ===================================================================
# 内部工具函数
# ===================================================================

def _create_splitter() -> RecursiveCharacterTextSplitter:
    """根据环境变量创建 RecursiveCharacterTextSplitter 实例。

    分隔符按优先级从高到低排列：段落 → 换行 → 句号空格 → 词间空格 → 字符级。
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", ". ", " ", ""],
    )


def _create_loader(file_path: str) -> BaseLoader:
    """根据文件扩展名创建对应的 LangChain 文档加载器。

    Args:
        file_path: 待加载文件的绝对或相对路径。

    Returns:
        对应格式的 BaseLoader 实例。

    Raises:
        ValueError: 文件扩展名不在支持列表中。
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext not in LOADER_MAP:
        supported = ", ".join(LOADER_MAP.keys())
        raise UnsupportedFormatError(
            user_msg=f"不支持的文件格式 '{ext}'，当前支持: {supported}",
            detail=f"文件 '{file_path}' 的扩展名 '{ext}' 不在 LOADER_MAP 中。",
        )

    if ext == ".pdf":
        return PyPDFLoader(file_path)
    elif ext == ".docx":
        return WordLoader(file_path)
    else:   # .txt / .md — 纯文本统一使用 TextLoader
        return TextLoader(file_path, encoding="utf-8")


def _normalize_metadata(chunks: List[Document]) -> List[Document]:
    """规范化每个文档块的元数据。

    处理内容：
        1. 将 source 字段统一为纯文件名（去除目录路径）。
        2. 非 PDF 文档补充 page=None。
        3. 按顺序写入 chunk_index。

    Args:
        chunks: 已分块的 Document 列表。

    Returns:
        元数据规范化后的同一列表（原地修改）。
    """
    for i, doc in enumerate(chunks):
        meta = doc.metadata

        # ---- source: 保留纯文件名 ----
        raw_source = meta.get("source", "")
        meta["source"] = os.path.basename(raw_source) if raw_source else "unknown"

        # ---- page: 非 PDF 文档统一为 None ----
        if "page" not in meta:
            meta["page"] = None

        # ---- chunk_index: 分块序号 ----
        meta["chunk_index"] = i

    return chunks


# ===================================================================
# 对外暴露的核心 API
# ===================================================================


# Supplement flow text with adjacent original layout lines around numeric tables.
# Values are not inferred from column names and no row/column word is generated.
_TABLE_ROW = re.compile(r"(?:\s{2,}[-+−]?\d[\d,.%±+-]*){2,}")
_TABLE_LIMIT = 100


def _pdf_table_views(path, docs, aliases):
    if len(docs) > _TABLE_LIMIT:
        return []
    output = []
    try:
        reader = PdfReader(path)
        for doc in docs:
            original = doc.page_content
            if len(re.findall(r"\d+(?:\.\d+)?", original)) < 4:
                continue
            page = doc.metadata.get("page")
            if type(page) is not int:
                continue
            try:
                layout = reader.pages[page].extract_text(extraction_mode="layout")
            except Exception:
                continue  # Keep the regular PDF extraction.
            for label, body in layout_grids(layout):
                output.append(Document(page_content=body, metadata={**doc.metadata,
                    "paper_aliases": aliases, "evidence_kind": "pdf_table_grid", "table_number": label}))
            lines = layout.splitlines()
            numbers = [i for i, line in enumerate(lines) if _TABLE_ROW.search(line)]
            if len(numbers) < 2:
                continue
            groups = [[numbers[0]]]
            for i in numbers[1:]:
                if i - groups[-1][-1] <= 3:
                    groups[-1].append(i)
                else:
                    groups.append([i])
            for group in groups:
                if len(group) < 2:
                    continue
                prev = max(0, group[0] - 4)
                caption = next((i for i in range(group[-1]+1, min(len(lines), group[-1]+4))
                                if re.search(r"\btable\s+\d+\b", lines[i], re.I)), None)
                end = group[-1]+1 if caption is None else caption+1
                block = "\n".join(lines[prev:end]).strip("\n")
                if block.strip():
                    output.append(Document(page_content=block, metadata={**doc.metadata,
                                                                         "paper_aliases": aliases,
                                                                         "evidence_kind": "pdf_table"}))
    except Exception as exc:
        logger.info("未能补充 PDF 表格排版视图：%s", type(exc).__name__)
    return output


def load_single_file(file_path: str, *, public_name: str | None = None) -> List[Document]:
    """加载单个学术文档，按递归字符策略分块后返回。

    支持格式：PDF / DOCX / TXT / MD。

    Args:
        file_path: 待加载文件的路径。

    Returns:
        分块后的 Document 列表，每块元数据包含 source / page / chunk_index。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 文件格式不支持。
        RuntimeError: 加载或解析过程中出现异常。
    """
    if not os.path.isfile(file_path):
        raise DocumentLoadError(
            user_msg=f"文件不存在: {os.path.basename(file_path)}",
            detail=f"路径 '{file_path}' 不是有效的文件。",
        )

    logger.debug("开始解析文档")

    try:
        # 1. 创建加载器并读取原始文档
        loader = _create_loader(file_path)
        raw_docs: List[Document] = loader.load()
        logger.info("原始文档加载完成，共 %d 页/段", len(raw_docs))

        if raw_docs and file_path.lower().endswith(".pdf"):
            first = raw_docs[0]
            filename = public_name or os.path.basename(file_path)
            intro = "\n".join(doc.page_content for doc in raw_docs[1:4])
            aliases = "|".join(paper_aliases(filename, first.metadata.get("title"), first.page_content,
                                             introduction=intro))
            for doc in raw_docs:
                doc.metadata["paper_aliases"] = aliases
            raw_docs.extend(_pdf_table_views(file_path, raw_docs, aliases))

        # 2. 执行递归分块
        splitter = _create_splitter()
        chunks: List[Document] = splitter.split_documents([doc for doc in raw_docs
                    if doc.metadata.get("evidence_kind") != "pdf_table_grid"])
        chunks.extend(doc for doc in raw_docs if doc.metadata.get("evidence_kind") == "pdf_table_grid")
        logger.info("分块完成，共产生 %d 个文本块", len(chunks))

        # 3. 规范化元数据
        _normalize_metadata(chunks)

        return chunks

    except (UnsupportedFormatError, DocumentLoadError):
        raise
    except Exception as exc:
        logger.warning("解析文档失败: %s", type(exc).__name__)
        raise DocumentLoadError(
            user_msg=f"文档加载失败: {os.path.basename(file_path)}。请检查文件是否损坏或格式是否正确。",
            detail=f"load_single_file('{file_path}') 异常: {exc}",
        ) from exc


def load_all_documents(dir_path: str) -> List[Document]:
    """批量加载目录下所有支持的学术文档，汇总分块结果。

    递归扫描目录，跳过不支持的文件格式；单个文件加载失败时记录警告
    并继续处理剩余文件，不会中断整体流程。

    Args:
        dir_path: 目标目录路径（通常为 data/raw/）。

    Returns:
        所有成功加载并分块后的 Document 列表。
    """
    if not os.path.isdir(dir_path):
        raise NotADirectoryError(f"目录不存在: {dir_path}")

    all_chunks: List[Document] = []
    supported_exts = tuple(LOADER_MAP.keys())

    logger.info("开始批量加载文档，扫描目录: %s", dir_path)

    # 递归遍历目录
    for root, dirs, files in os.walk(dir_path):
        dirs.sort()
        files.sort()
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()

            # 跳过不支持的格式
            if ext not in supported_exts:
                logger.debug("跳过不支持的文件格式: %s", filename)
                continue

            file_path = os.path.join(root, filename)
            if os.path.islink(file_path):
                continue

            try:
                chunks = load_single_file(file_path)
                all_chunks.extend(chunks)
                logger.info("✔ 已加载: %s (%d 块)", filename, len(chunks))
            except Exception as exc:
                logger.warning("✘ 跳过文件 '%s': %s", filename, exc)
                continue

    logger.info("批量加载完成，总计 %d 个文本块", len(all_chunks))
    return all_chunks
