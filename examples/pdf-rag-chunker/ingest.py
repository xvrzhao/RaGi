"""把 rag_output 中的 text / table chunks 入库到 Milvus 主 collection。

本次只入库主 collection（text + table），image collection 暂不入库：
- text / table 的 ``embedding_text`` 作为编码文本传给 ``MilvusOperator.insert_main_rows``，
  由该类内部调用 BGE-M3 生成 ``dense_embedding`` / ``sparse_embedding``；
- JSON 字段到主 collection schema 的映射在本脚本完成（``milvus.py`` 保持不读 JSON、
  不做字段拼接）；
- 当前假定 collection 尚不存在（调用前已删除旧 collection），直接建表后插入。

用法（在项目根目录执行）：
    # 只校验数据映射，不连接 Milvus、不加载模型
    python3 pdf-rag-chunker/ingest.py --dry-run

    # 真正入库（需要 Milvus 已启动）
    python3 pdf-rag-chunker/ingest.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

# 让脚本可以导入项目根目录下的 milvus.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from milvus import MilvusOperator  # noqa: E402


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "rag_output"


# ---------------------------------------------------------------------------
# JSON 字段 -> 主 collection row 字段的映射
# ---------------------------------------------------------------------------

def _join_heading_path(value: Any) -> str:
    """把 JSON 中的 heading_path（list[str]）拼成 schema 要求的字符串。

    例：["总览", "SSL 2 对比 SSL 2+"] -> "总览 > SSL 2 对比 SSL 2+"。
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " > ".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def _to_str_list(value: Any) -> list[str]:
    """把可选数组字段规范成 list[str]，避免 None 写入 ARRAY 字段。"""
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item) for item in value if item is not None]


def build_main_row_and_text(chunk: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """把一条 text/table chunk JSON 转成（主 collection 行，embedding 文本）。

    返回的 row 不包含向量字段，由 ``insert_main_rows`` 内部生成向量后写入。
    对 text 行，table 专属字段填 None；对 table 行，代码相关字段缺失时填默认值。
    """
    chunk_type = chunk.get("chunk_type")
    if chunk_type not in ("text", "table"):
        raise ValueError(f"主 collection 只接受 text/table，实际 chunk_type={chunk_type!r}")

    is_table = chunk_type == "table"

    row: dict[str, Any] = {
        # ---- 基础字段 ----
        "chunk_id": str(chunk["chunk_id"]),
        "doc_id": str(chunk["doc_id"]),
        "source_file": str(chunk["source_file"]),
        "chunk_type": chunk_type,
        "chunk_index": int(chunk["chunk_index"]),
        "page_start": int(chunk["page_start"]),
        "page_end": int(chunk["page_end"]),
        "book_page_start": chunk.get("book_page_start"),
        "book_page_end": chunk.get("book_page_end"),
        # Milvus schema 中 heading_path 是 VARCHAR，JSON 中是 list，需要 join
        "heading_path": _join_heading_path(chunk.get("heading_path")),
        # content 保留原始占位符 [表: ...] / [图: ...]
        "content": str(chunk["content"]),
        "prev_chunk_id": chunk.get("prev_chunk_id"),
        "next_chunk_id": chunk.get("next_chunk_id"),
        "related_chunk_ids": _to_str_list(chunk.get("related_chunk_ids")),
        # table JSON 中没有代码字段，按 schema 默认值补齐
        "contains_code": bool(chunk.get("contains_code", False)),
        "code_languages": _to_str_list(chunk.get("code_languages")),
        # ---- table 专属字段（text 行为 None）----
        "table_id": chunk.get("table_id") if is_table else None,
        "table_title": chunk.get("table_title") if is_table else None,
        "part_index": chunk.get("part_index") if is_table else None,
        "part_total": chunk.get("part_total") if is_table else None,
        "table_image_uri": chunk.get("table_image_uri") if is_table else None,
        # ---- 可选元数据 ----
        "token_count": chunk.get("token_count"),
        "content_hash": chunk.get("content_hash"),
        "parser_version": chunk.get("parser_version"),
        "is_ocr": chunk.get("is_ocr"),
        "ocr_confidence": chunk.get("ocr_confidence"),
    }

    # 编码文本：直接使用上游已拼好的 embedding_text（不在这里拼接字段）
    embedding_text = chunk.get("embedding_text")
    if not isinstance(embedding_text, str) or not embedding_text.strip():
        raise ValueError(f"chunk {row['chunk_id']} 缺少非空的 embedding_text")

    return row, embedding_text


def load_main_data(output_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """读取 text_chunks.json 与 table_chunks.json，组装 rows / texts。"""
    text_path = output_dir / "text_chunks.json"
    table_path = output_dir / "table_chunks.json"

    text_chunks = json.loads(text_path.read_text(encoding="utf-8"))
    table_chunks = json.loads(table_path.read_text(encoding="utf-8"))

    all_chunks = list(text_chunks) + list(table_chunks)
    # 按 chunk_index 排序，保证插入顺序与文档阅读顺序一致（便于人工排查）
    all_chunks.sort(key=lambda item: int(item.get("chunk_index", 0)))

    rows: list[dict[str, Any]] = []
    texts: list[str] = []
    seen_ids: set[str] = set()

    for chunk in all_chunks:
        row, embedding_text = build_main_row_and_text(chunk)
        if row["chunk_id"] in seen_ids:
            raise ValueError(f"发现重复 chunk_id: {row['chunk_id']}")
        seen_ids.add(row["chunk_id"])
        rows.append(row)
        texts.append(embedding_text)

    return rows, texts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 rag_output 的 text/table chunks 入库到 Milvus 主 collection",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="rag_output 目录路径（默认：脚本同级的 rag_output）",
    )
    parser.add_argument(
        "--uri",
        default="http://localhost:19530",
        help="Milvus 服务地址（默认：http://localhost:19530）",
    )
    parser.add_argument(
        "--collection",
        default="chunks",
        help="主 collection 名称（默认：chunks）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只读取 JSON 并校验字段映射，不连接 Milvus、不加载模型",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    rows, texts = load_main_data(args.output_dir)

    text_count = sum(1 for row in rows if row["chunk_type"] == "text")
    table_count = sum(1 for row in rows if row["chunk_type"] == "table")
    print(
        f">>> 读取完成: 共 {len(rows)} 条（text={text_count}, table={table_count}）, "
        f"texts={len(texts)}"
    )

    if args.dry_run:
        print(">>> dry-run: 跳过 Milvus 建表与写入")
        for row, text in zip(rows[:2], texts[:2]):
            print(
                f"    - {row['chunk_id']} | {row['chunk_type']} | "
                f"heading_path={row['heading_path']!r} | "
                f"content_len={len(row['content'])} | text_len={len(text)}"
            )
        return

    operator = MilvusOperator(
        main_collection_name=args.collection,
        uri=args.uri,
    )
    await operator.initialize()
    try:
        await operator.create_main_collection()
        inserted = await operator.insert_main_rows(rows, texts)
        print(f">>> 主 collection '{args.collection}' 入库完成: {inserted} 条")
    finally:
        await operator.close()


if __name__ == "__main__":
    asyncio.run(main())
