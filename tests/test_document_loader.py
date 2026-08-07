"""
document_loader 模块单元测试

覆盖：单文件加载、多文件批量加载、分块参数、元数据规范。
"""

from pathlib import Path
from typing import List

import pytest

from langchain_core.documents import Document

from src.document_loader import (
    LOADER_MAP,
    load_single_file,
    load_all_documents,
    _create_splitter,
    _normalize_metadata,
)
from src.exceptions import DocumentLoadError, UnsupportedFormatError


# ===================================================================
# 单文件加载
# ===================================================================

class TestLoadSingleFile:
    """单文件加载测试。"""

    def test_load_txt_file(self, sample_txt_file: Path) -> None:
        """能正确加载 .txt 文件并分块。"""
        chunks = load_single_file(str(sample_txt_file))
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        for doc in chunks:
            assert isinstance(doc, Document)
            assert len(doc.page_content) > 0

    def test_load_md_file(self, sample_md_file: Path) -> None:
        """能正确加载 .md 文件。"""
        chunks = load_single_file(str(sample_md_file))
        assert len(chunks) > 0

    def test_metadata_fields(self, sample_txt_file: Path) -> None:
        """每个文本块包含 source / page / chunk_index 元数据。"""
        chunks = load_single_file(str(sample_txt_file))
        for i, doc in enumerate(chunks):
            meta = doc.metadata
            assert "source" in meta, f"chunk {i} 缺少 source"
            assert "page" in meta, f"chunk {i} 缺少 page"
            assert meta["page"] is None, "非 PDF 文档 page 应为 None"
            assert meta["chunk_index"] == i, f"chunk_index 应为 {i}，实际为 {meta['chunk_index']}"

    def test_source_is_basename(self, sample_txt_file: Path) -> None:
        """source 字段是纯文件名而非完整路径。"""
        chunks = load_single_file(str(sample_txt_file))
        for doc in chunks:
            source = doc.metadata["source"]
            assert "/" not in source
            assert "\\" not in source
            assert source == sample_txt_file.name

    def test_nonexistent_file_raises(self) -> None:
        """加载不存在的文件抛出 DocumentLoadError。"""
        with pytest.raises(DocumentLoadError):
            load_single_file("/nonexistent/path/file.pdf")

    def test_unsupported_format_raises(self, temp_dir: Path) -> None:
        """不支持的文件格式抛出 UnsupportedFormatError。"""
        bad = temp_dir / "data.csv"
        bad.write_text("col1,col2\n1,2")
        with pytest.raises(UnsupportedFormatError):
            load_single_file(str(bad))


# ===================================================================
# 批量加载
# ===================================================================

class TestLoadAllDocuments:
    """批量目录加载测试。"""

    def test_loads_all_supported_files(self, multi_doc_dir: Path) -> None:
        """能加载目录下所有支持格式的文件。"""
        chunks = load_all_documents(str(multi_doc_dir))
        assert len(chunks) > 0

        sources = {doc.metadata["source"] for doc in chunks}
        assert "test_paper.txt" in sources
        assert "notes.md" in sources

    def test_skips_unsupported(self, temp_dir: Path, sample_txt_file: Path) -> None:
        """目录中含不支持的文件时不中断，仅跳过。"""
        # sample_txt_file 已存在，再创建一个不支持的文件
        bad = temp_dir / "image.png"
        bad.write_text("fake png")  # 实际为文本，但扩展名不支持
        chunks = load_all_documents(str(temp_dir))
        assert len(chunks) > 0

    def test_nonexistent_dir_raises(self) -> None:
        """目录不存在时抛出异常。"""
        with pytest.raises((NotADirectoryError, DocumentLoadError)):
            load_all_documents("/nonexistent_directory_path/")


# ===================================================================
# 分块参数
# ===================================================================

class TestChunking:
    """文本分块测试。"""

    def test_splitter_respects_config(self) -> None:
        """分块器使用 config 中的 CHUNK_SIZE / CHUNK_OVERLAP。"""
        from config import config

        splitter = _create_splitter()
        assert splitter._chunk_size == config.CHUNK_SIZE
        assert splitter._chunk_overlap == config.CHUNK_OVERLAP

    def test_chunk_size_boundary(self, sample_txt_file: Path) -> None:
        """分块后每个块的字符数不超过 chunk_size。"""
        from config import config

        chunks = load_single_file(str(sample_txt_file))
        for doc in chunks:
            assert len(doc.page_content) <= config.CHUNK_SIZE + config.CHUNK_OVERLAP + 50


# ===================================================================
# 元数据规范化
# ===================================================================

class TestNormalizeMetadata:
    """元数据规范化测试。"""

    def test_adds_chunk_index(self) -> None:
        """_normalize_metadata 按序写入 chunk_index。"""
        docs = [
            Document(page_content="doc A", metadata={"source": "a.txt"}),
            Document(page_content="doc B", metadata={"source": "b.txt"}),
            Document(page_content="doc C", metadata={"source": "c.txt"}),
        ]
        result = _normalize_metadata(docs)
        assert result[0].metadata["chunk_index"] == 0
        assert result[1].metadata["chunk_index"] == 1
        assert result[2].metadata["chunk_index"] == 2

    def test_adds_page_none_for_non_pdf(self) -> None:
        """非 PDF 文档 page 字段设为 None。"""
        docs = [Document(page_content="text", metadata={"source": "readme.md"})]
        result = _normalize_metadata(docs)
        assert result[0].metadata["page"] is None

    def test_preserves_pdf_page(self) -> None:
        """PDF 文档的 page 字段不被覆盖。"""
        docs = [Document(page_content="pdf content", metadata={"source": "paper.pdf", "page": 3})]
        result = _normalize_metadata(docs)
        assert result[0].metadata["page"] == 3

    def test_falls_back_unknown_source(self) -> None:
        """缺少 source 时设为 'unknown'。"""
        docs = [Document(page_content="no source", metadata={})]
        result = _normalize_metadata(docs)
        assert result[0].metadata["source"] == "unknown"


# ===================================================================
# LOADER_MAP
# ===================================================================

class TestLoaderMap:
    """支持格式映射测试。"""

    def test_all_supported_extensions(self) -> None:
        """LOADER_MAP 包含四种格式。"""
        assert ".pdf" in LOADER_MAP
        assert ".docx" in LOADER_MAP
        assert ".txt" in LOADER_MAP
        assert ".md" in LOADER_MAP
