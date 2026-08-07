"""
测试共享 Fixtures

提供各测试模块复用的配置、临时文件、mock 对象。
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Generator, List

import pytest

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 在导入项目模块前注入测试用环境变量
os.environ.setdefault("LLM_PROVIDER", "deepseek")
os.environ.setdefault("DEEPSEEK_API_KEY", "sk-test-dummy-key-for-unit-tests")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key-for-unit-tests")
os.environ.setdefault("EMBEDDING_PROVIDER", "local")
os.environ.setdefault("TOP_K", "4")
os.environ.setdefault("CHUNK_SIZE", "500")
os.environ.setdefault("CHUNK_OVERLAP", "100")
os.environ.setdefault("MEMORY_WINDOW", "3")


# ===================================================================
# 临时文件
# ===================================================================

@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """创建临时目录，测试结束后自动清理。"""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


@pytest.fixture
def sample_txt_file(temp_dir: Path) -> Path:
    """创建一个包含测试文本的 .txt 文件。"""
    content = (
        "第一章 引言\n\n"
        "深度学习是机器学习的一个重要分支。它使用多层神经网络来学习数据的层次化表示。\n\n"
        "第二章 方法\n\n"
        "Transformer 架构由 Vaswani 等人在 2017 年提出，基于自注意力机制。\n"
        "该架构在自然语言处理领域取得了突破性进展。\n\n"
        "第三章 实验\n\n"
        "我们在 ImageNet 数据集上进行了实验，取得了 85.2% 的 top-1 准确率。\n"
        "对比传统 CNN 方法提升了 3.5 个百分点。\n\n"
        "第四章 结论\n\n"
        "实验结果表明，Transformer 架构在图像分类任务上具有显著优势。\n"
        "未来的研究方向包括模型轻量化和跨模态迁移学习。"
    )
    path = temp_dir / "test_paper.txt"
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def sample_md_file(temp_dir: Path) -> Path:
    """创建一个包含 Markdown 格式的测试文件。"""
    content = (
        "# 研究笔记\n\n"
        "## 核心发现\n\n"
        "1. RAG 技术在知识密集型任务中表现优异。\n"
        "2. 结合重排序可进一步提升检索精度。\n\n"
        "## 参考文献\n\n"
        "- Lewis et al., 2020\n"
        "- Vaswani et al., 2017\n"
    )
    path = temp_dir / "notes.md"
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def multi_doc_dir(temp_dir: Path, sample_txt_file: Path, sample_md_file: Path) -> Path:
    """包含多个支持格式文件的目录。"""
    return temp_dir
