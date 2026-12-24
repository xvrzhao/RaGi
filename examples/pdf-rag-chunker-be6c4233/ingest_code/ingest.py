"""把 chunk_output 中的 text/table/image chunks 入库到共享 Milvus collections。"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (p for p in [SCRIPT_DIR, *SCRIPT_DIR.parents] if (p / "milvus.py").is_file()),
    SCRIPT_DIR.parent.parent,
).resolve()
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

INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
MAX_CHUNK_ID = 64
MAX_DOC_ID = 64
MAX_SOURCE_FILE = 255
MAX_HEADING_PATH = 512
MAX_CONTENT = 65535
MAX_RELATED_ITEMS = 64
MAX_CODE_LANGUAGES = 16
MAX_CODE_LANGUAGE = 32
MAX_TABLE_TITLE = 512
MAX_ASSET_URI = 512
MAX_CONTENT_HASH = 64
MAX_PARSER_VERSION = 16

load_dotenv(PROJECT_ROOT / ".env")  # 仅使用 env 默认值，CLI 可覆盖


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    return raw or default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f".env 中 {name} 必须是整数，实际为 {raw!r}") from exc


def _check_bytes_length(label: str, value: str, max_bytes: int) -> None:
    length = len(value.encode("utf-8"))
    if length > max_bytes:
        raise ValueError(f"{label} 的 UTF-8 长度 {length} 字节超过上限 {max_bytes}")


def _require_str(
    value: Any,
    label: str,
    *,
    allow_empty: bool = False,
    max_bytes: int | None = None,
    nullable: bool = False,
) -> str | None:
    if value is None:
        if nullable:
            return None
        raise ValueError(f"{label} 不能为空")
    if not isinstance(value, str):
        raise TypeError(f"{label} 必须是字符串，实际为 {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{label} 不能为空字符串")
    if max_bytes is not None:
        _check_bytes_length(label, value, max_bytes)
    return value


def _optional_str(
    value: Any,
    label: str,
    *,
    max_bytes: int,
    allow_empty: bool = True,
) -> str | None:
    if value is None:
        return None
    result = _require_str(
        value,
        label,
        allow_empty=allow_empty,
        max_bytes=max_bytes,
        nullable=True,
    )
    assert result is not None
    return result


def _require_int(value: Any, label: str, *, nullable: bool = False) -> int | None:
    if value is None:
        if nullable:
            return None
        raise ValueError(f"{label} 不能为空")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} 必须是整数，实际为 {type(value).__name__}")
    if not INT32_MIN <= value <= INT32_MAX:
        raise ValueError(f"{label} 超出 INT32 范围: {value}")
    return value


def _optional_bool(value: Any, label: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"{label} 必须是布尔值，实际为 {type(value).__name__}")
    return value


def _optional_float(value: Any, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} 必须是数字，实际为 {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} 必须是有限数值，实际为 {value!r}")
    return result


def join_heading_path(value: Any, label: str) -> str:
    """把字符串或字符串数组形式的 heading_path 统一为 ' > ' 拼接文本。"""
    if value is None:
        path = ""
    elif isinstance(value, str):
        path = value.strip()
    elif isinstance(value, (list, tuple)):
        parts: list[str] = []
        for index, item in enumerate(value):
            if not isinstance(item, str):
                raise TypeError(
                    f"{label}[{index}] 必须是字符串，实际为 {type(item).__name__}"
                )
            stripped = item.strip()
            if stripped:
                parts.append(stripped)
        path = " > ".join(parts)
    else:
        raise TypeError(
            f"{label} 必须是字符串或字符串数组，实际为 {type(value).__name__}"
        )
    _check_bytes_length(label, path, MAX_HEADING_PATH)
    return path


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
    if not resolved.is_relative_to(output_dir):
        raise ValueError(f"{chunk_label} 的资源路径越出输出目录: {uri!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{chunk_label} 的资源文件不存在: {uri!r}")
    if resolved.stat().st_size <= 0:
        raise ValueError(f"{chunk_label} 的资源文件为空: {uri!r}")

    try:
        normalized = resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"{chunk_label} 的资源文件不在项目根目录内: {resolved}"
        ) from exc
    _check_bytes_length(f"{chunk_label} 的资源路径", normalized, MAX_ASSET_URI)
    return normalized, resolved


def _load_json_array(path: Path) -> list[Any]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少分块 JSON 文件: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"分块 JSON 不是有效的 UTF-8: {path}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"分块 JSON 解析失败: {path}: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"分块 JSON 顶层必须是数组: {path}")
    return data


def _validate_chunk_type(chunk: dict[str, Any], expected_type: str, location: str) -> None:
    actual = chunk.get("chunk_type")
    if actual != expected_type:
        raise ValueError(
            f"{location}.chunk_type 应为 {expected_type!r}，实际为 {actual!r}"
        )


def _validate_chunk_id(chunk_id: str, label: str) -> None:
    if any(ch in chunk_id for ch in ("/", "\\", "\x00")) or chunk_id in {".", ".."}:
        raise ValueError(f"{label}.chunk_id 含非法路径字符: {chunk_id!r}")


def _collect_related(chunk: dict[str, Any], label: str) -> list[str]:
    raw = chunk.get("related_chunk_ids", [])
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise TypeError(
            f"{label}.related_chunk_ids 必须是数组，实际为 {type(raw).__name__}"
        )
    if len(raw) > MAX_RELATED_ITEMS:
        raise ValueError(
            f"{label}.related_chunk_ids 数量 {len(raw)} 超过上限 {MAX_RELATED_ITEMS}"
        )
    result: list[str] = []
    for index, item in enumerate(raw):
        value = _require_str(
            item,
            f"{label}.related_chunk_ids[{index}]",
            max_bytes=MAX_CHUNK_ID,
        )
        assert value is not None
        result.append(value)
    return result


def _collect_code_languages(chunk: dict[str, Any], label: str) -> list[str]:
    raw = chunk.get("code_languages", [])
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise TypeError(
            f"{label}.code_languages 必须是数组，实际为 {type(raw).__name__}"
        )
    if len(raw) > MAX_CODE_LANGUAGES:
        raise ValueError(
            f"{label}.code_languages 数量 {len(raw)} 超过上限 {MAX_CODE_LANGUAGES}"
        )
    result: list[str] = []
    for index, item in enumerate(raw):
        value = _require_str(
            item,
            f"{label}.code_languages[{index}]",
            max_bytes=MAX_CODE_LANGUAGE,
        )
        assert value is not None
        result.append(value)
    return result


def _base_fields(chunk: dict[str, Any], label: str) -> dict[str, Any]:
    doc_id = _require_str(
        chunk.get("doc_id"), f"{label}.doc_id", max_bytes=MAX_DOC_ID
    )
    source_file = _require_str(
        chunk.get("source_file"), f"{label}.source_file", max_bytes=MAX_SOURCE_FILE
    )
    assert doc_id is not None and source_file is not None
    return {
        "doc_id": doc_id,
        "source_file": source_file,
        "chunk_index": _require_int(chunk.get("chunk_index"), f"{label}.chunk_index"),
        "page_start": _require_int(chunk.get("page_start"), f"{label}.page_start"),
        "page_end": _require_int(chunk.get("page_end"), f"{label}.page_end"),
        "book_page_start": _require_int(
            chunk.get("book_page_start"), f"{label}.book_page_start", nullable=True
        ),
        "book_page_end": _require_int(
            chunk.get("book_page_end"), f"{label}.book_page_end", nullable=True
        ),
        "heading_path": join_heading_path(
            chunk.get("heading_path"), f"{label}.heading_path"
        ),
    }


def _metadata_fields(chunk: dict[str, Any], label: str) -> dict[str, Any]:
    return {
        "token_count": _require_int(
            chunk.get("token_count"), f"{label}.token_count", nullable=True
        ),
        "content_hash": _optional_str(
            chunk.get("content_hash"),
            f"{label}.content_hash",
            max_bytes=MAX_CONTENT_HASH,
        ),
        "parser_version": _optional_str(
            chunk.get("parser_version"),
            f"{label}.parser_version",
            max_bytes=MAX_PARSER_VERSION,
        ),
        "is_ocr": _optional_bool(chunk.get("is_ocr"), f"{label}.is_ocr"),
        "ocr_confidence": _optional_float(
            chunk.get("ocr_confidence"), f"{label}.ocr_confidence"
        ),
    }


def build_main_item(
    chunk: Any,
    expected_type: str,
    output_dir: Path,
    location: str,
) -> dict[str, Any]:
    """校验单条 text/table chunk，并组装主 collection 的标量 row。"""
    if not isinstance(chunk, dict):
        raise TypeError(f"{location} 必须是 JSON 对象，实际为 {type(chunk).__name__}")

    _validate_chunk_type(chunk, expected_type, location)
    chunk_id_value = _require_str(
        chunk.get("chunk_id"), f"{location}.chunk_id", max_bytes=MAX_CHUNK_ID
    )
    assert chunk_id_value is not None
    _validate_chunk_id(chunk_id_value, location)
    label = f"{location}（chunk_id={chunk_id_value}）"

    base = _base_fields(chunk, label)
    content = _require_str(
        chunk.get("content"),
        f"{label}.content",
        allow_empty=True,
        max_bytes=MAX_CONTENT,
    )
    embedding_text = _require_str(
        chunk.get("embedding_text"), f"{label}.embedding_text"
    )
    assert content is not None and embedding_text is not None

    prev_chunk_id = _optional_str(
        chunk.get("prev_chunk_id"),
        f"{label}.prev_chunk_id",
        max_bytes=MAX_CHUNK_ID,
        allow_empty=False,
    )
    next_chunk_id = _optional_str(
        chunk.get("next_chunk_id"),
        f"{label}.next_chunk_id",
        max_bytes=MAX_CHUNK_ID,
        allow_empty=False,
    )
    related_chunk_ids = _collect_related(chunk, label)

    if expected_type == "text":
        contains_code = chunk.get("contains_code", False)
        if not isinstance(contains_code, bool):
            raise TypeError(
                f"{label}.contains_code 必须是布尔值，实际为 {type(contains_code).__name__}"
            )
        code_languages = _collect_code_languages(chunk, label)
        table_title = None
        table_image_uri = None
    else:
        contains_code = False
        code_languages = []

        raw_table_title = chunk.get("table_title")
        if raw_table_title is None:
            table_title = None
        else:
            table_title = _require_str(
                raw_table_title,
                f"{label}.table_title",
                allow_empty=True,
                max_bytes=MAX_TABLE_TITLE,
            )

        raw_table_uri = chunk.get("table_image_uri")
        if raw_table_uri is None or raw_table_uri == "":
            table_image_uri = None
        else:
            table_uri_value = _require_str(
                raw_table_uri, f"{label}.table_image_uri"
            )
            assert table_uri_value is not None
            table_image_uri, _ = normalize_asset_uri(
                output_dir,
                table_uri_value,
                f"assets/tables/{chunk_id_value}.png",
                f"{label}.table_image_uri",
            )

    metadata = _metadata_fields(chunk, label)
    row: dict[str, Any] = {
        "chunk_id": chunk_id_value,
        "doc_id": base["doc_id"],
        "source_file": base["source_file"],
        "chunk_type": expected_type,
        "chunk_index": base["chunk_index"],
        "page_start": base["page_start"],
        "page_end": base["page_end"],
        "book_page_start": base["book_page_start"],
        "book_page_end": base["book_page_end"],
        "heading_path": base["heading_path"],
        "content": content,
        "prev_chunk_id": prev_chunk_id,
        "next_chunk_id": next_chunk_id,
        "related_chunk_ids": related_chunk_ids,
        "contains_code": contains_code,
        "code_languages": code_languages,
        "table_title": table_title,
        "table_image_uri": table_image_uri,
        "token_count": metadata["token_count"],
        "content_hash": metadata["content_hash"],
        "parser_version": metadata["parser_version"],
        "is_ocr": metadata["is_ocr"],
        "ocr_confidence": metadata["ocr_confidence"],
    }
    return {
        "row": row,
        "embedding_text": embedding_text,
        "location": location,
    }


def build_image_item(
    chunk: Any,
    output_dir: Path,
    location: str,
) -> dict[str, Any]:
    """校验单条 image chunk，读取图片字节，并组装 image collection 标量 row。"""
    if not isinstance(chunk, dict):
        raise TypeError(f"{location} 必须是 JSON 对象，实际为 {type(chunk).__name__}")

    _validate_chunk_type(chunk, "image", location)
    chunk_id_value = _require_str(
        chunk.get("chunk_id"), f"{location}.chunk_id", max_bytes=MAX_CHUNK_ID
    )
    assert chunk_id_value is not None
    _validate_chunk_id(chunk_id_value, location)
    label = f"{location}（chunk_id={chunk_id_value}）"

    base = _base_fields(chunk, label)
    embedding_text = _require_str(
        chunk.get("embedding_text"), f"{label}.embedding_text"
    )
    assert embedding_text is not None

    placeholder = f"[图: {chunk_id_value}]"
    placeholder_count = embedding_text.count(placeholder)
    if placeholder_count != 1:
        raise ValueError(
            f"{label}.embedding_text 中占位符 {placeholder} 必须恰好出现 1 次，"
            f"实际为 {placeholder_count} 次"
        )

    raw_image_uri = _require_str(chunk.get("image_uri"), f"{label}.image_uri")
    assert raw_image_uri is not None
    image_uri, image_path = normalize_asset_uri(
        output_dir,
        raw_image_uri,
        f"assets/images/{chunk_id_value}.png",
        f"{label}.image_uri",
    )
    try:
        image_bytes = image_path.read_bytes()
    except OSError as exc:
        raise OSError(f"{label} 读取图片失败: {raw_image_uri!r}: {exc}") from exc
    if not image_bytes:
        raise ValueError(f"{label} 的图片文件为空: {raw_image_uri!r}")

    metadata = _metadata_fields(chunk, label)
    row: dict[str, Any] = {
        "chunk_id": chunk_id_value,
        "doc_id": base["doc_id"],
        "source_file": base["source_file"],
        "chunk_index": base["chunk_index"],
        "image_uri": image_uri,
        "caption": "",
        "heading_path": base["heading_path"],
        "page_start": base["page_start"],
        "page_end": base["page_end"],
        "book_page_start": base["book_page_start"],
        "book_page_end": base["book_page_end"],
        "token_count": metadata["token_count"],
        "content_hash": metadata["content_hash"],
        "parser_version": metadata["parser_version"],
        "is_ocr": metadata["is_ocr"],
        "ocr_confidence": metadata["ocr_confidence"],
    }
    return {
        "row": row,
        "embedding_text": embedding_text,
        "image_bytes": image_bytes,
        "image_path": image_path,
        "location": location,
    }


def load_inputs(output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """读取三类 JSON，完成字段/唯一性/占位符/资源文件校验，返回排序后的 items。"""
    output_dir = output_dir.resolve()
    if not output_dir.is_dir():
        raise NotADirectoryError(f"输出目录不存在: {output_dir}")

    filenames = ("text_chunks.json", "table_chunks.json", "image_chunks.json")
    missing = [str(output_dir / name) for name in filenames if not (output_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("缺少分块 JSON 文件: " + ", ".join(missing))

    text_raw = _load_json_array(output_dir / "text_chunks.json")
    table_raw = _load_json_array(output_dir / "table_chunks.json")
    image_raw = _load_json_array(output_dir / "image_chunks.json")

    seen_ids: dict[str, str] = {}

    def register(item: dict[str, Any]) -> None:
        chunk_id = item["row"]["chunk_id"]
        location = item["location"]
        if chunk_id in seen_ids:
            raise ValueError(
                f"chunk_id 全局重复: {chunk_id!r}（{seen_ids[chunk_id]} 与 {location}）"
            )
        seen_ids[chunk_id] = location

    text_items: list[dict[str, Any]] = []
    for index, chunk in enumerate(text_raw):
        location = f"text_chunks.json[{index}]"
        item = build_main_item(chunk, "text", output_dir, location)
        register(item)
        text_items.append(item)

    table_items: list[dict[str, Any]] = []
    for index, chunk in enumerate(table_raw):
        location = f"table_chunks.json[{index}]"
        item = build_main_item(chunk, "table", output_dir, location)
        register(item)
        table_items.append(item)

    image_items: list[dict[str, Any]] = []
    for index, chunk in enumerate(image_raw):
        location = f"image_chunks.json[{index}]"
        item = build_image_item(chunk, output_dir, location)
        register(item)
        image_items.append(item)

    main_items = sorted(
        [*text_items, *table_items],
        key=lambda item: item["row"]["chunk_index"],
    )
    image_items.sort(key=lambda item: item["row"]["chunk_index"])
    return main_items, image_items


def build_caption(embedding_text: str, chunk_id: str, description: str) -> str:
    """把 VLM 描述替换到 embedding_text 的图片占位符处，生成完整 caption。"""
    if not isinstance(description, str):
        raise TypeError(
            f"图片 {chunk_id} 的 VLM 描述必须是字符串，实际为 {type(description).__name__}"
        )
    description = description.strip()
    if not description:
        raise ValueError(f"图片 {chunk_id} 的 VLM 描述为空")
    placeholder = f"[图: {chunk_id}]"
    count = embedding_text.count(placeholder)
    if count != 1:
        raise ValueError(
            f"图片 {chunk_id} 的 embedding_text 中占位符 {placeholder} 数量异常: {count}"
        )
    caption = embedding_text.replace(
        placeholder, f"{DESCRIPTION_PREFIX}{description}", 1
    )
    _check_bytes_length(f"图片 {chunk_id} 的 caption", caption, MAX_CONTENT)
    return caption


async def embed_texts_batched(
    model_client: ModelClient,
    texts: list[str],
    labels: list[str],
    *,
    dense_dim: int = TEXT_EMBED_DIM,
) -> tuple[list[list[float]], list[dict[int, float]]]:
    """按固定批次顺序生成 dense/sparse 向量并校验返回数量与维度。"""
    if len(texts) != len(labels):
        raise ValueError("embed_texts_batched 的 texts 与 labels 数量不一致")
    if not texts:
        return [], []

    dense_all: list[list[float]] = []
    sparse_all: list[dict[int, float]] = []
    for start in range(0, len(texts), TEXT_EMBED_BATCH_SIZE):
        batch = texts[start : start + TEXT_EMBED_BATCH_SIZE]
        batch_labels = labels[start : start + TEXT_EMBED_BATCH_SIZE]
        try:
            result = await model_client.embed_texts(batch)
        except Exception as exc:
            raise RuntimeError(
                f"embed_texts 调用失败（{batch_labels[0]}，本批 {len(batch)} 条）: {exc}"
            ) from exc

        dense_batch = getattr(result, "dense", None)
        sparse_batch = getattr(result, "sparse", None)
        if not isinstance(dense_batch, list) or not isinstance(sparse_batch, list):
            raise TypeError(
                f"embed_texts 返回格式异常（{batch_labels[0]} 等 {len(batch)} 条）"
            )
        if len(dense_batch) != len(batch) or len(sparse_batch) != len(batch):
            raise ValueError(
                f"embed_texts 返回数量与输入不一致（输入 {len(batch)} 条，"
                f"dense={len(dense_batch)}，sparse={len(sparse_batch)}，"
                f"首条 {batch_labels[0]}）"
            )

        for label, dense, sparse in zip(batch_labels, dense_batch, sparse_batch):
            if not isinstance(dense, list):
                raise TypeError(
                    f"{label} 的 dense_embedding 必须是 list，实际为 {type(dense).__name__}"
                )
            if len(dense) != dense_dim:
                raise ValueError(
                    f"{label} 的 dense_embedding 维度异常: {len(dense)} != {dense_dim}"
                )
            if not isinstance(sparse, dict):
                raise TypeError(
                    f"{label} 的 sparse_embedding 必须是 dict，实际为 {type(sparse).__name__}"
                )
            dense_all.append(dense)
            sparse_all.append(sparse)
    return dense_all, sparse_all


async def prepare_main_rows(
    model_client: ModelClient,
    main_items: list[dict[str, Any]],
) -> None:
    """为 text/table 主 rows 生成 embedding_text 向量并写入 row。"""
    if not main_items:
        return
    texts = [item["embedding_text"] for item in main_items]
    labels = [f"chunk_id={item['row']['chunk_id']}" for item in main_items]
    dense_all, sparse_all = await embed_texts_batched(model_client, texts, labels)
    for item, dense, sparse in zip(main_items, dense_all, sparse_all):
        item["row"]["dense_embedding"] = dense
        item["row"]["sparse_embedding"] = sparse


async def prepare_image_rows(
    model_client: ModelClient,
    image_items: list[dict[str, Any]],
    *,
    multimodal_dim: int,
) -> None:
    """顺序生成 VLM 描述、完整 caption、caption 向量和 CLIP 图片向量。"""
    if not image_items:
        return

    captions: list[str] = []
    for item in image_items:
        chunk_id = item["row"]["chunk_id"]
        try:
            description = await model_client.describe_image(
                item["image_bytes"], VLM_PROMPT
            )
        except Exception as exc:
            raise RuntimeError(
                f"图片 {chunk_id} 的 VLM 描述请求失败: {exc}"
            ) from exc
        caption = build_caption(item["embedding_text"], chunk_id, description)
        item["row"]["caption"] = caption
        captions.append(caption)

    labels = [f"chunk_id={item['row']['chunk_id']}" for item in image_items]
    dense_all, sparse_all = await embed_texts_batched(
        model_client, captions, labels
    )

    image_bytes_list = [item["image_bytes"] for item in image_items]
    try:
        image_vectors = await model_client.embed_clip_images(image_bytes_list)
    except Exception as exc:
        chunk_ids = ", ".join(item["row"]["chunk_id"] for item in image_items)
        raise RuntimeError(
            f"CLIP 图片向量请求失败（{chunk_ids}）: {exc}"
        ) from exc

    if not isinstance(image_vectors, list):
        raise TypeError(
            f"embed_clip_images 返回值必须是 list，实际为 {type(image_vectors).__name__}"
        )
    if len(image_vectors) != len(image_items):
        raise ValueError(
            f"embed_clip_images 返回数量与输入不一致: 期望 {len(image_items)}，"
            f"实际 {len(image_vectors)}"
        )

    normalized_vectors: list[list[float]] = []
    for item, vector in zip(image_items, image_vectors):
        chunk_id = item["row"]["chunk_id"]
        if not isinstance(vector, (list, tuple)):
            raise TypeError(
                f"图片 {chunk_id} 的 image_embedding 必须是向量列表，"
                f"实际为 {type(vector).__name__}"
            )
        if len(vector) != multimodal_dim:
            raise ValueError(
                f"图片 {chunk_id} 的 image_embedding 维度异常: "
                f"{len(vector)} != {multimodal_dim}"
            )
        normalized: list[float] = []
        for index, value in enumerate(vector):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"图片 {chunk_id} 的 image_embedding[{index}] 不是数值，"
                    f"实际为 {type(value).__name__}"
                )
            float_value = float(value)
            if not math.isfinite(float_value):
                raise ValueError(
                    f"图片 {chunk_id} 的 image_embedding[{index}] 不是有限数值: {value!r}"
                )
            normalized.append(float_value)
        normalized_vectors.append(normalized)

    for item, dense, sparse, image_vector in zip(
        image_items, dense_all, sparse_all, normalized_vectors
    ):
        item["row"]["dense_embedding"] = dense
        item["row"]["sparse_embedding"] = sparse
        item["row"]["image_embedding"] = image_vector


async def check_existing_collection(
    client: Any,
    collection_name: str,
    label: str,
) -> None:
    """只读检查已存在 collection 的主键是否为 chunk_id。"""
    try:
        description = await client.describe_collection(collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"{label} collection {collection_name!r} 的 describe_collection 失败: {exc}"
        ) from exc

    primary_name: str | None = None
    fields: Any = None
    if isinstance(description, dict):
        for key in ("primary_field", "primary_field_name"):
            candidate = description.get(key)
            if isinstance(candidate, str) and candidate:
                primary_name = candidate
                break
        fields = description.get("fields")

    field_list: list[dict[str, Any]] = []
    if isinstance(fields, list):
        for field in fields:
            if isinstance(field, dict):
                field_list.append(field)
    elif isinstance(fields, dict):
        for name, meta in fields.items():
            if isinstance(meta, dict):
                item = dict(meta)
                item.setdefault("name", name)
                field_list.append(item)

    for field in field_list:
        is_primary = bool(
            field.get("is_primary")
            or field.get("is_primary_key")
            or field.get("primary_key")
            or field.get("primary")
        )
        if is_primary:
            name = field.get("name") or field.get("field_name")
            if isinstance(name, str) and name:
                primary_name = name
                break

    if primary_name is None:
        raise RuntimeError(
            f"{label} collection {collection_name!r} 无法识别主键字段，"
            "期望主键为 'chunk_id'；请手工迁移/重建，脚本不会自动 drop 或 recreate"
        )
    if primary_name != "chunk_id":
        raise ValueError(
            f"{label} collection {collection_name!r} 的主键是 {primary_name!r}，"
            "与要求的主键 'chunk_id' 不兼容；请手工迁移/重建，"
            "脚本不会自动 drop 或 recreate"
        )


async def inspect_collections(
    operator: MilvusOperator,
    args: argparse.Namespace,
) -> tuple[bool, bool]:
    """只读检查两个 collection 是否存在，以及已存在 collection 的主键。"""
    client = operator.client
    if client is None:
        raise RuntimeError("MilvusOperator 已关闭")
    try:
        main_exists_raw = await client.has_collection(args.main_collection)
        image_exists_raw = await client.has_collection(args.image_collection)
    except Exception as exc:
        raise RuntimeError(
            f"连接/检查 Milvus 失败（uri={args.uri}）: {exc}"
        ) from exc

    main_exists = bool(main_exists_raw)
    image_exists = bool(image_exists_raw)
    if main_exists:
        await check_existing_collection(client, args.main_collection, "主")
    if image_exists:
        await check_existing_collection(client, args.image_collection, "image")
    return main_exists, image_exists


async def main_async(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    main_items, image_items = load_inputs(output_dir)

    text_count = sum(
        1 for item in main_items if item["row"]["chunk_type"] == "text"
    )
    table_count = sum(
        1 for item in main_items if item["row"]["chunk_type"] == "table"
    )
    image_count = len(image_items)

    if args.dry_run:
        print(
            f">>> dry-run 校验通过: text={text_count}, table={table_count}, "
            f"image={image_count}, main={len(main_items)}"
        )
        print("--- 主 collection 样例标量 row（不含向量） ---")
        if main_items:
            print(json.dumps(main_items[0]["row"], ensure_ascii=False, indent=2))
        else:
            print("(无)")
        print("--- image collection 样例标量 row（caption 待 VLM 生成，不含向量） ---")
        if image_items:
            print(json.dumps(image_items[0]["row"], ensure_ascii=False, indent=2))
        else:
            print("(无)")
        return

    print(
        f">>> 输入校验通过: text={text_count}, table={table_count}, "
        f"image={image_count}, main={len(main_items)}"
    )

    model_client = DefaultModelClient()
    operator = MilvusOperator(
        model_client=model_client,
        main_collection_name=args.main_collection,
        image_collection_name=args.image_collection,
        multimodal_dim=args.multimodal_dim,
        uri=args.uri,
    )
    try:
        try:
            main_exists, image_exists = await inspect_collections(operator, args)
        except Exception as exc:
            print(f"!!! 检查 Milvus collection 失败: {exc}", file=sys.stderr)
            raise

        try:
            await model_client.initialize()
        except Exception as exc:
            print(
                f"!!! 模型初始化失败，未创建 collection、未写入任何数据: {exc}",
                file=sys.stderr,
            )
            raise

        try:
            await prepare_main_rows(model_client, main_items)
            await prepare_image_rows(
                model_client,
                image_items,
                multimodal_dim=args.multimodal_dim,
            )
        except Exception as exc:
            print(
                f"!!! caption/向量准备失败，未创建 collection、未写入任何数据: {exc}",
                file=sys.stderr,
            )
            raise

        try:
            if main_exists:
                print(
                    f">>> 主 collection 已存在，跳过创建: {args.main_collection}"
                )
            else:
                await operator.create_main_collection()
            if image_exists:
                print(
                    f">>> image collection 已存在，跳过创建: {args.image_collection}"
                )
            else:
                await operator.create_image_collection()
        except Exception as exc:
            print(
                f"!!! 创建 collection 失败，尚未写入任何数据: {exc}",
                file=sys.stderr,
            )
            raise

        main_rows = [item["row"] for item in main_items]
        image_rows = [item["row"] for item in image_items]

        main_inserted = 0
        image_inserted = 0
        try:
            main_inserted = await operator.insert_main_rows(main_rows)
            print(
                f">>> 主 collection 写入完成: {main_inserted} 行 "
                f"({args.main_collection})"
            )
        except Exception as exc:
            print(
                f"!!! 写入主 collection {args.main_collection!r} 失败: {exc}；"
                "具体已写入行数未知（可能有部分批次已写入），"
                "image collection 尚未写入。",
                file=sys.stderr,
            )
            raise

        try:
            image_inserted = await operator.insert_image_rows(image_rows)
            print(
                f">>> image collection 写入完成: {image_inserted} 行 "
                f"({args.image_collection})"
            )
        except Exception as exc:
            print(
                f"!!! 写入 image collection {args.image_collection!r} 失败: {exc}；"
                f"主 collection 已写入 {main_inserted} 行，"
                "image collection 具体已写入行数未知（可能有部分批次已写入）。",
                file=sys.stderr,
            )
            raise

        total = main_inserted + image_inserted
        print(
            f">>> 入库完成: text={text_count}, table={table_count}, "
            f"image={image_count}; 主 collection 写入 {main_inserted} 行，"
            f"image collection 写入 {image_inserted} 行，总计 {total} 行"
        )
    finally:
        try:
            await operator.close()
        finally:
            await model_client.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 chunk_output 中的 text/table/image chunks 入库到共享 Milvus collections"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="分块输出目录（默认：脚本目录上一级的 chunk_output）",
    )
    parser.add_argument(
        "--uri",
        default=_env_str("MILVUS_URI", "http://localhost:19530"),
        help="Milvus 地址（默认读取 .env 的 MILVUS_URI）",
    )
    parser.add_argument(
        "--main-collection",
        default=_env_str("MAIN_COLLECTION_NAME", "chunks"),
        help="主 collection 名称（默认读取 .env 的 MAIN_COLLECTION_NAME）",
    )
    parser.add_argument(
        "--image-collection",
        default=_env_str("IMAGE_COLLECTION_NAME", "image_chunks"),
        help="image collection 名称（默认读取 .env 的 IMAGE_COLLECTION_NAME）",
    )
    try:
        default_dim = _env_int("MULTIMODAL_DIM", 512)
    except ValueError as exc:
        parser.error(str(exc))
    parser.add_argument(
        "--multimodal-dim",
        type=int,
        default=default_dim,
        help="图片多模态向量维度（默认读取 .env 的 MULTIMODAL_DIM，缺省 512）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只做输入校验与标量 row 组装，不加载模型、不连接 Milvus",
    )

    args = parser.parse_args(argv)
    if args.multimodal_dim <= 0:
        parser.error("--multimodal-dim 必须为正整数")
    for name in ("uri", "main_collection", "image_collection"):
        value = getattr(args, name)
        if not isinstance(value, str) or not value.strip():
            parser.error(f"--{name.replace('_', '-')} 不能为空")
        setattr(args, name, value.strip())
    return args


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
