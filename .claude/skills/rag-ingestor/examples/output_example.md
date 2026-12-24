# 入库脚本示例（精简版）

示例仅用于对齐 `ingest.py` 的结构、字段映射和调用方式，不要照搬示例中的文档内容。
实际脚本固定写入目标文档目录的 `ingest_code/ingest.py`，例如
`pdf-rag-chunker-{hash8}/ingest_code/ingest.py`。

## 目录与执行

```text
pdf-rag-chunker-{hash8}/
├── chunker_code/               # 分块代码（ingest 不修改）
├── chunk_output/
│   ├── text_chunks.json
│   ├── table_chunks.json
│   ├── image_chunks.json
│   ├── report.json
│   ├── preview.md
│   └── assets/
│       ├── images/image-0742d295-0008.png
│       └── tables/table-0742d295-0017.png
└── ingest_code/
    └── ingest.py               # 本次生成的入库脚本
```

在项目根目录执行：

```bash
# 真实入库（默认读取文档目录下的 chunk_output）
.venv/bin/python pdf-rag-chunker-{hash8}/ingest_code/ingest.py

# 只校验数据与字段映射，不加载模型、不连 Milvus
.venv/bin/python pdf-rag-chunker-{hash8}/ingest_code/ingest.py --dry-run
```

## 脚本骨架

```python
"""把 chunk_output 中的 text/table/image chunks 入库到共享 Milvus collections。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (p for p in [SCRIPT_DIR, *SCRIPT_DIR.parents] if (p / "milvus.py").is_file()),
    SCRIPT_DIR.parent.parent,
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from milvus import MilvusOperator  # noqa: E402
from model_client import DefaultModelClient, ModelClient  # noqa: E402

DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "chunk_output"
TEXT_EMBED_DIM = 1024
TEXT_EMBED_BATCH_SIZE = 32
DESCRIPTION_PREFIX = "图片描述："
VLM_PROMPT = (
    "请用简洁、客观的中文描述这张图片的内容，重点说明画面主体、结构、界面或图表信息。"
    "只输出纯文本，不要使用 Markdown 格式（不要使用标题、加粗、列表符号、代码块或表格语法），"
    "不要推测图片中不存在的内容。"
)


load_dotenv(PROJECT_ROOT / ".env")  # 仅使用 env 默认值，CLI 可覆盖


def join_heading_path(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return " > ".join(str(x).strip() for x in value if str(x).strip())
    return "" if value is None else str(value).strip()


def normalize_asset_uri(
    output_dir: Path,
    uri: str,
    expected_relative: str,
    chunk_label: str,
) -> tuple[str, Path]:
    """校验资源命名符合 chunk_id 约定，并规范为相对项目根目录的 POSIX 路径。"""
    if uri != expected_relative:
        raise ValueError(
            f"{chunk_label} 的资源路径应为 {expected_relative!r}，实际为 {uri!r}"
        )
    if Path(uri).is_absolute():
        raise ValueError(f"{chunk_label} 的资源路径必须是相对路径: {uri!r}")
    resolved = (output_dir / uri).resolve()
    if not resolved.is_relative_to(output_dir) or not resolved.is_file():
        raise FileNotFoundError(f"{chunk_label} 的资源文件不存在或越界: {uri!r}")
    normalized = resolved.relative_to(PROJECT_ROOT).as_posix()
    return normalized, resolved


def load_inputs(output_dir: Path) -> tuple[list[dict], list[dict]]:
    """读取三类 JSON，完成字段/唯一性/占位符/图片文件校验，返回标量 rows 与图片 bytes。"""
    text_chunks = json.loads((output_dir / "text_chunks.json").read_text("utf-8"))
    table_chunks = json.loads((output_dir / "table_chunks.json").read_text("utf-8"))
    image_chunks = json.loads((output_dir / "image_chunks.json").read_text("utf-8"))
    # 1) 校验 chunk_type、必填字段、chunk_id 全局唯一；
    # 2) text/table 合并后按 chunk_index 排序，映射主 collection 标量 row：
    #    - heading_path = join_heading_path(...)
    #    - content 保留 [表: {chunk_id}] / [图: {chunk_id}] 占位符
    #    - related_chunk_ids/code_languages 默认 []
    #    - table_image_uri 非空时校验为 assets/tables/{chunk_id}.png 并 normalize_asset_uri(...)
    #    - 保留对应 embedding_text 供向量化
    # 3) image 按 chunk_index 排序；校验 [图: {chunk_id}] 恰好出现一次，
    #    image_uri 校验为 assets/images/{chunk_id}.png 并规范为相对项目根路径
    #    （如 "pdf-rag-chunker-0742d295/chunk_output/assets/images/image-0742d295-0008.png"），
    #    读取图片 bytes 并保留 embedding_text 供 caption 拼接。
    return main_rows, image_rows


def build_caption(embedding_text: str, chunk_id: str, description: str) -> str:
    """把 VLM 描述替换到 embedding_text 的图片占位符处，生成完整 caption。"""
    description = description.strip()
    if not description:
        raise ValueError(f"图片 {chunk_id} 的 VLM 描述为空")
    placeholder = f"[图: {chunk_id}]"
    if embedding_text.count(placeholder) != 1:
        raise ValueError(f"图片 {chunk_id} 的 embedding_text 占位符数量异常")
    return embedding_text.replace(placeholder, f"{DESCRIPTION_PREFIX}{description}", 1)


async def embed_texts_batched(
    model_client: ModelClient,
    texts: list[str],
    *,
    dense_dim: int = TEXT_EMBED_DIM,
) -> tuple[list[list[float]], list[dict[int, float]]]:
    dense_all: list[list[float]] = []
    sparse_all: list[dict[int, float]] = []
    for start in range(0, len(texts), TEXT_EMBED_BATCH_SIZE):
        batch = texts[start : start + TEXT_EMBED_BATCH_SIZE]
        result = await model_client.embed_texts(batch)
        if len(result.dense) != len(batch) or len(result.sparse) != len(batch):
            raise ValueError("embed_texts 返回数量与输入不一致")
        for dense, sparse in zip(result.dense, result.sparse):
            if len(dense) != dense_dim:
                raise ValueError(f"dense_embedding 维度异常: {len(dense)} != {dense_dim}")
            if not isinstance(sparse, dict):
                raise TypeError("sparse_embedding 必须是 dict[int, float]")
        dense_all.extend(result.dense)
        sparse_all.extend(result.sparse)
    return dense_all, sparse_all


async def prepare_image_rows(
    model_client: ModelClient,
    image_items: list[dict],
    *,
    multimodal_dim: int,
) -> None:
    """顺序生成 caption、caption 向量和 CLIP 图片向量，写入 image rows。"""
    captions = []
    for item in image_items:
        description = await model_client.describe_image(item["image_bytes"], VLM_PROMPT)
        captions.append(build_caption(item["embedding_text"], item["chunk_id"], description))
    # dense/sparse = await embed_texts_batched(model_client, captions)
    # image_vectors = await model_client.embed_clip_images(
    #     [item["image_bytes"] for item in image_items]
    # )
    # 校验 image_vectors 数量与维度 == multimodal_dim，然后把结果放入行：
    # item["row"]["caption"] = caption
    # item["row"]["dense_embedding"] = dense
    # item["row"]["sparse_embedding"] = sparse
    # item["row"]["image_embedding"] = image_vector


async def main_async(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    main_rows, image_items = load_inputs(output_dir)
    if args.dry_run:
        print(f">>> dry-run 校验通过: main={len(main_rows)}, image={len(image_items)}")
        return

    model_client = DefaultModelClient()
    operator = MilvusOperator(
        model_client=model_client,
        main_collection_name=args.main_collection,
        image_collection_name=args.image_collection,
        multimodal_dim=args.multimodal_dim,
        uri=args.uri,
    )
    try:
        # 1) 只读检查 collection 是否存在/主键是否为 chunk_id；
        # 2) await model_client.initialize();
        # 3) 准备 main/image 全部向量与 caption；
        #    准备失败直接抛出，不能提前建表或写入；
        # 4) 仅对不存在的 collection 调用 create_main_collection/create_image_collection；
        # 5) insert_main_rows(rows) / insert_image_rows(rows)，打印写入数量。
        pass
    finally:
        try:
            await operator.close()
        finally:
            await model_client.close()


if __name__ == "__main__":
    # argparse: --output-dir / --uri / --main-collection /
    #           --image-collection / --multimodal-dim / --dry-run
    # 默认值取 .env 的 MILVUS_URI、MAIN_COLLECTION_NAME、IMAGE_COLLECTION_NAME、MULTIMODAL_DIM
    pass
```

## 行数据示例

主 collection（table 行，省略向量；text 行的 table 专属字段为 `None`）：

```json
{
  "chunk_id": "table-0742d295-0017",
  "doc_id": "0742d2952dd0474f0bd8d913674f5b9aa991abaf71bcf84cb8851236de2ec2ed",
  "source_file": "示例文档.pdf",
  "chunk_type": "table",
  "chunk_index": 17,
  "page_start": 7,
  "page_end": 7,
  "book_page_start": 7,
  "book_page_end": 7,
  "heading_path": "规格 > 最大声压级",
  "content": "[表: table-0742d295-0017]\n表题：最大声压级\n行数据：\n- 衰减开关：衰减开启 | 负载阻抗：5000 欧姆负载 | 最大声压级：170 dB",
  "prev_chunk_id": "text-0742d295-0016",
  "next_chunk_id": null,
  "related_chunk_ids": ["text-0742d295-0016"],
  "contains_code": false,
  "code_languages": [],
  "table_title": "最大声压级",
  "table_image_uri": "pdf-rag-chunker-0742d295/chunk_output/assets/tables/table-0742d295-0017.png",
  "token_count": 254,
  "content_hash": "…",
  "parser_version": "1.0.0",
  "is_ocr": false,
  "ocr_confidence": null,
  "dense_embedding": [0.01],
  "sparse_embedding": {"12": 0.5}
}
```

image collection（`caption` 由 `embedding_text` 替换占位符生成）：

```json
{
  "chunk_id": "image-0742d295-0008",
  "doc_id": "0742d2952dd0474f0bd8d913674f5b9aa991abaf71bcf84cb8851236de2ec2ed",
  "source_file": "示例文档.pdf",
  "chunk_index": 8,
  "image_uri": "pdf-rag-chunker-0742d295/chunk_output/assets/images/image-0742d295-0008.png",
  "caption": "选择低频响应\n图片描述：图中是一条频率响应曲线……\n图内文字：……\n前文：……",
  "heading_path": "选择低频响应",
  "page_start": 5,
  "page_end": 5,
  "book_page_start": 5,
  "book_page_end": 5,
  "token_count": 105,
  "content_hash": "…",
  "parser_version": "1.0.0",
  "is_ocr": true,
  "ocr_confidence": 0.72,
  "dense_embedding": [0.01],
  "sparse_embedding": {"12": 0.5},
  "image_embedding": [0.02]
}
```
