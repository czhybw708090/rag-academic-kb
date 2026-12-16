"""Rebuild into a NEW index from an operator-selected folder of original files."""
import argparse
from pathlib import Path
import sys

from config import config
from src.document_loader import LOADER_MAP
from src.exceptions import RAGException
from src.vector_store import ingest_file


def inventory(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in LOADER_MAP
        and p.resolve().is_relative_to(root)
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--apply", action="store_true", help="index into an empty/new destination")
    args = parser.parse_args(argv)
    root = args.folder.resolve()
    target = Path(config.CHROMA_PERSIST_DIR).resolve()
    if not root.is_dir():
        parser.error("源目录不存在")
    if target == root or target.is_relative_to(root) or root.is_relative_to(target):
        parser.error("原文件与索引必须位于不同目录，不得互相嵌套")
    files = inventory(root)
    print(f"发现 {len(files)} 个候选文件；索引目标：{target}")
    if not args.apply:
        print("仅预览，未读取文件正文，也未写入索引。")
        return 0
    if not files:
        print("没有支持的文件。", file=sys.stderr)
        return 1
    try:
        config.validate(require_generation=False)
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            print("为保护已有数据，目标必须是空目录或尚不存在。", file=sys.stderr)
            return 1
    except (OSError, RAGException) as exc:
        print(f"无法创建新索引：{exc}", file=sys.stderr)
        return 1

    failed = 0
    for p in files:
        try:
            with p.open("rb") as file:
                result = ingest_file(p.name, file.read(config.MAX_FILE_MB * 1024**2 + 1))
            print(f"{p.relative_to(root)}：{result.outcome}，新增 {result.added} 块")
        except (OSError, RAGException):
            failed += 1
            print(f"{p.relative_to(root)}：无法读取或入库", file=sys.stderr)
    print(f"已处理 {len(files)} 个文件，失败 {failed} 个。")
    if failed:
        print("部分文件导入失败；验证或重建后再切换。原索引未改动。", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
