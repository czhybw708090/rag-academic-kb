"""
rag_engine 模块单元测试

覆盖：引用解析、上下文构建、无文档兜底、异常入参。
"""

from typing import Any, Dict, List

import pytest

from langchain_core.documents import Document

from src.rag_engine import (
    _parse_citation_indices,
    _build_context,
    _NO_DOCS_ANSWER,
)
from src.exceptions import GenerationError


# ===================================================================
# 引用解析
# ===================================================================

class TestParseCitationIndices:
    """引用编号提取测试。"""

    def test_extracts_chinese_citations(self) -> None:
        """提取 [来源N] 格式。"""
        answer = "该方法使用 Transformer 架构 [来源1]。实验数据集包含 ImageNet [来源2]。"
        indices = _parse_citation_indices(answer)
        assert indices == [1, 2]

    def test_extracts_numeric_citations(self) -> None:
        """提取 [N] 格式。"""
        answer = "See reference [1] and [3] for more details."
        indices = _parse_citation_indices(answer)
        assert indices == [1, 3]

    def test_deduplicates(self) -> None:
        """重复引用的编号去重。"""
        answer = "As shown in [来源1], the method [来源1] is effective."
        indices = _parse_citation_indices(answer)
        assert indices == [1]

    def test_sorts_ascending(self) -> None:
        """返回的编号按升序排列。"""
        answer = "[来源3] [来源1] [来源2]"
        indices = _parse_citation_indices(answer)
        assert indices == [1, 2, 3]

    def test_ignores_out_of_range(self) -> None:
        """忽略超出合理范围的数字（>100）。"""
        answer = "[来源999] [来源1]"
        indices = _parse_citation_indices(answer)
        assert indices == [1]

    def test_no_citations(self) -> None:
        """无引用时返回空列表。"""
        answer = "这是一个没有引用的简单回答。"
        indices = _parse_citation_indices(answer)
        assert indices == []

    def test_empty_string(self) -> None:
        """空字符串返回空列表。"""
        indices = _parse_citation_indices("")
        assert indices == []

    def test_complex_academic_format(self) -> None:
        """学术格式回答中的引用提取。"""
        answer = (
            "📌 **核心结论** 该方法基于深度学习 [来源1]。\n\n"
            "📖 **详细阐述**\n"
            "- 点 1：模型使用 Transformer [来源1]。\n"
            "- 点 2：数据集包含 ImageNet [来源2]。\n\n"
            "📚 **参考来源**\n"
            "- [来源1] paper.pdf, 第3页\n"
            "- [来源2] supplement.pdf"
        )
        indices = _parse_citation_indices(answer)
        assert indices == [1, 2]


# ===================================================================
# 上下文构建
# ===================================================================

class TestBuildContext:
    """上下文拼接与来源元数据测试。"""

    def _make_docs(self, n: int = 3) -> List[Document]:
        """创建测试用文档列表。"""
        return [
            Document(
                page_content=f"这是文档 {i} 的完整内容。" * 10,
                metadata={"source": f"paper_{i}.pdf", "page": i},
            )
            for i in range(n)
        ]

    def test_context_contains_source_markers(self) -> None:
        """构建的上下文包含 [来源N] 标记。"""
        docs = self._make_docs(2)
        context_text, _ = _build_context(docs)
        assert "[来源1]" in context_text
        assert "[来源2]" in context_text

    def test_context_contains_filenames(self) -> None:
        """上下文包含文件名。"""
        docs = self._make_docs(2)
        context_text, _ = _build_context(docs)
        assert "paper_0.pdf" in context_text
        assert "paper_1.pdf" in context_text

    def test_sources_meta_structure(self) -> None:
        """来源元数据列表包含完整字段。"""
        docs = self._make_docs(2)
        _, sources = _build_context(docs)
        assert len(sources) == 2
        for src in sources:
            assert "index" in src
            assert "source" in src
            assert "page" in src
            assert "snippet" in src
            assert src["index"] in (1, 2)

    def test_page_is_one_indexed(self) -> None:
        """元数据中 page 字段是 1-indexed 显示。"""
        docs = [Document(page_content="content", metadata={"source": "a.pdf", "page": 3})]
        _, sources = _build_context(docs)
        assert sources[0]["page"] == 4  # 0-indexed → 1-indexed

    def test_page_none_for_non_pdf(self) -> None:
        """非 PDF 文档 page 为 None。"""
        docs = [Document(page_content="content", metadata={"source": "readme.md", "page": None})]
        context_text, sources = _build_context(docs)
        assert sources[0]["page"] is None

    def test_fallback_for_missing_source(self) -> None:
        """缺少 source 时回退为 '未知文件'。"""
        docs = [Document(page_content="content", metadata={})]
        context_text, _ = _build_context(docs)
        assert "未知文件" in context_text

    def test_snippet_truncation(self) -> None:
        """snippet 截取前 200 字符。"""
        long_content = "x" * 500
        docs = [Document(page_content=long_content, metadata={"source": "long.txt"})]
        _, sources = _build_context(docs)
        assert len(sources[0]["snippet"]) <= 200


# ===================================================================
# 无上下文兜底
# ===================================================================

class TestNoDocsFallback:
    """无检索结果兜底测试。"""

    def test_no_docs_answer_contains_hint(self) -> None:
        """无文档时的回答包含友好提示。"""
        assert "未找到" in _NO_DOCS_ANSWER
        assert "建议" in _NO_DOCS_ANSWER

    def test_no_docs_answer_is_non_empty(self) -> None:
        """兜底回答非空。"""
        assert len(_NO_DOCS_ANSWER) > 0


# ===================================================================
# 异常入参
# ===================================================================

class TestInvalidInputs:
    """异常入参处理测试。"""

    def test_empty_query_raises(self) -> None:
        """空查询抛出 ValueError。"""
        from src.rag_engine import generate_answer
        with pytest.raises(ValueError, match="查询字符串不能为空"):
            generate_answer("")

    def test_whitespace_query_raises(self) -> None:
        """纯空白查询抛出 ValueError。"""
        from src.rag_engine import generate_answer
        with pytest.raises(ValueError, match="查询字符串不能为空"):
            generate_answer("   ")

    def test_no_api_key_raises_generation_error(self) -> None:
        """缺少 API Key 时 _get_llm 抛出 GenerationError。"""
        from src.rag_engine import _get_llm
        from config import config

        # 保存原值
        original_provider = config.LLM_PROVIDER
        original_ds_key = config.DEEPSEEK_API_KEY
        try:
            config.LLM_PROVIDER = "deepseek"
            config.DEEPSEEK_API_KEY = ""
            import src.rag_engine as re_mod
            re_mod._llm = None  # 清除缓存
            with pytest.raises(GenerationError):
                _get_llm()
        finally:
            config.LLM_PROVIDER = original_provider
            config.DEEPSEEK_API_KEY = original_ds_key
            re_mod._llm = None


# ===================================================================
# System Prompt
# ===================================================================

class TestSystemPrompt:
    """系统提示词完整性测试。"""

    def test_prompt_contains_keywords(self) -> None:
        """提示词包含关键规范和结构要求。"""
        from src.rag_engine import SYSTEM_PROMPT
        assert "资料摘录助手" in SYSTEM_PROMPT
        assert "核心规则" in SYSTEM_PROMPT
        assert "来源引用" in SYSTEM_PROMPT
        assert "输出格式要求" in SYSTEM_PROMPT
        assert '"evidence"' in SYSTEM_PROMPT
        assert "不推测、不改写" in SYSTEM_PROMPT

    def test_prompt_has_no_empty_variables(self) -> None:
        """提示词中不含未填充的变量占位符。"""
        from src.rag_engine import SYSTEM_PROMPT
        assert "{context}" not in SYSTEM_PROMPT
        assert "{question}" not in SYSTEM_PROMPT
