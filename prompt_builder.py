"""
上下文拼接工具：把主 collection / image collection 的检索结果组装成
MCP tool 可以直接返回的 CallToolResult（内容块 + structuredContent 来源元数据）。

这个模块位于 Milvus 存储层之外，不直接访问数据库、不调用任何模型，只做纯数据
处理。检索结果是按 query 隔离的多 query 分组结构
``[{"query": 问题, "results": [...]}, ...]``，本模块按每个 query 独立处理：

1. ``complete_main_results_with_tables`` / ``complete_grouped_main_results_with_tables``：
   检索阶段补查表格。主 collection 的 text chunk 内容里可能出现
   ``[表: table_id]`` 占位符；如果对应的 table chunk 不在本次主检索结果里，
   调用传入的 ``table_fetcher``（通常就是 ``MilvusOperator.get_tables_by_ids``）
   把缺失的 table 行补进结果集。分组版本逐 query 处理，互不影响。

2. ``build_mcp_tool_result``：
   - 接收主检索分组 ``main_groups`` 与图片检索分组 ``image_groups``（按位置对齐）；
   - 每个 query 独立分段，先输出 ``问题：{query}``，再输出该 query 的参考资料；
   - 对当前分组图片结果按 score 阈值过滤、按 image_id 去重；
   - 把主结果 text 中的 ``[表: table_id]`` 替换为对应 table chunk 的内容；
   - 把主结果 text 中的 ``[图: image_id]`` 替换为 MCP ``ImageContent`` 图片块：
     * 优先从当前分组过滤后的高分图片结果中按 image_id 匹配（匹配到的图片不再追加到末尾）；
     * 高分结果里没有该 image_id 时，从 ``image_asset_dir`` 本地目录按
       ``{image_id}.png`` / .jpg / .jpeg / .webp 查找，读成 MCP ``ImageContent`` 插入；
     * 本地也找不到时保留原占位符文本并告警；
   - 当前分组未被占位符引用但 score 达标的高分图片追加到该分组末尾；
   - 不同 query 分组之间不去重，重复内容保留在各自分组中；
   - 为独立资料单元分配全局唯一序号，返回 ``CallToolResult``：
     * ``content`` 是 ``list[TextContent | ImageContent]``；
     * ``structuredContent`` 是 ``{"sources": {"1": 元数据, "2": 元数据, ...}}``；
   - 只有独立资料单元（text chunk、未嵌入 text 的 table、未嵌入 text 的
     image）才编号并写入 ``structuredContent``；嵌入在 text 中的 table/image
     不单独编号、不写入 sources；
   - 独立资料单元前使用单独的 ``TextContent`` 标记，例如 ``[资料1]``；
     同一来源在多个 query 中复用同一个序号，sources 只保留一份并记录 queries。

关于 MCP 内容块：
MCP 协议中 tool 的返回内容是一组 content blocks，本模块只使用其中两种：

    TextContent(type="text", text="参考资料：……")
    ImageContent(type="image", data="<纯 base64>", mimeType="image/png")

文本块和图片块按顺序排列，图片就能“穿插”在文本中间。注意 ``ImageContent.data``
必须是纯 base64 字符串，不能带 ``data:image/png;base64,`` 前缀；MIME 类型放在
``mimeType`` 字段中。由于图片最终要内联进 tool 返回值，本模块不会联网下载
``http(s)`` 图片；调用方可以通过 ``image_content_builder`` 自定义图片来源。
"""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
import re
from pathlib import Path
from typing import Any, Awaitable, Callable

from mcp.types import CallToolResult, ImageContent, TextContent

logger = logging.getLogger(__name__)

# 占位符正则：
# 例如 "[表: table_p03_01]" -> group(1) = "table_p03_01"
#      "[图: image_p04_01]" -> group(1) = "image_p04_01"
# 允许冒号后/右括号前有空格，取 group(1).strip() 得到 ID。
TABLE_PLACEHOLDER_PATTERN = re.compile(r"\[表:\s*([^\]]+?)\s*\]")
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[图:\s*([^\]]+?)\s*\]")

# 本地回退查找图片时依次尝试的扩展名
LOCAL_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")

# 混合检索结果中需要写入 structuredContent.sources 的分路分数字段与排名字段
_MAIN_ROUTE_SCORE_FIELDS = ("dense_score", "sparse_score")
_MAIN_ROUTE_RANK_FIELDS = ("dense_rank", "sparse_rank")
_IMAGE_ROUTE_SCORE_FIELDS = ("dense_score", "clip_score")
_IMAGE_ROUTE_RANK_FIELDS = ("dense_rank", "clip_rank")

# 分数越高越好，排名越小越好；同一来源重复出现时按该规则聚合
_MAX_SCORE_FIELDS = frozenset(
    {
        "score",
        "rrf_score",
        *_MAIN_ROUTE_SCORE_FIELDS,
        *_IMAGE_ROUTE_SCORE_FIELDS,
    }
)
_MIN_RANK_FIELDS = frozenset({*_MAIN_ROUTE_RANK_FIELDS, *_IMAGE_ROUTE_RANK_FIELDS})


# ---------------------------------------------------------------------------
# 一、检索阶段：补查表格
# ---------------------------------------------------------------------------

async def complete_main_results_with_tables(
    main_results: list[dict[str, Any]],
    table_fetcher: Callable[[list[str]], Awaitable[list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """扫描主检索结果中的 ``[表: table_id]`` 占位符，补查缺失的 table chunk。

    参数：
    - main_results: 主 collection 的检索结果列表（dict 列表）。
      本函数不修改传入的 list 和其中的 dict。
    - table_fetcher: 接收缺失的 table_id 列表、返回 table 行列表的异步回调；
      实际使用时可传 ``operator.get_tables_by_ids``。

    行为：
    1. 收集 main_results 中已有的 table chunk（``chunk_type == "table"`` 且有
       ``table_id``）；
    2. 扫描非 table 结果（text chunk）的 ``content``，找出 ``[表: table_id]``；
    3. 对“不存在于已有 table”的 table_id 去重后批量调用 ``table_fetcher``；
    4. 把返回的 table 行追加到结果尾部（按 chunk_id 去重）；
    5. 若仍找不到某个 table_id，只记录 warning 并保留原占位符，不删除任何内容。

    返回：新的结果列表（包含原始结果 + 补查到的 table 行）。
    """
    merged: list[dict[str, Any]] = list(main_results)

    # 已存在的 table_id（主检索结果里可能已经命中了 table chunk）
    existing_table_ids: set[str] = set()
    existing_chunk_ids: set[str] = set()
    for row in merged:
        if not isinstance(row, dict):
            continue
        if row.get("chunk_id") is not None:
            existing_chunk_ids.add(str(row["chunk_id"]))
        if row.get("chunk_type") == "table" and row.get("table_id"):
            existing_table_ids.add(str(row["table_id"]))

    # 扫描 text 内容中的表格占位符，收集缺失的 table_id（保持出现顺序、去重）
    missing_table_ids: list[str] = []
    seen_missing: set[str] = set()
    for row in merged:
        if not isinstance(row, dict):
            continue
        # 只扫描非 table 的结果（table chunk 内容自己也带 [表: ...] 首行标记）
        if row.get("chunk_type") == "table":
            continue
        content = row.get("content")
        if not isinstance(content, str):
            continue
        for match in TABLE_PLACEHOLDER_PATTERN.finditer(content):
            table_id = match.group(1).strip()
            if (
                table_id
                and table_id not in existing_table_ids
                and table_id not in seen_missing
            ):
                seen_missing.add(table_id)
                missing_table_ids.append(table_id)

    if not missing_table_ids:
        return merged

    # 批量补查缺失的表格
    fetched_rows = await table_fetcher(missing_table_ids) or []
    found_table_ids: set[str] = set(existing_table_ids)

    for row in fetched_rows:
        if not isinstance(row, dict):
            continue
        chunk_id = row.get("chunk_id")
        table_id = row.get("table_id")

        # 避免重复追加同一个 chunk
        if chunk_id is not None and str(chunk_id) in existing_chunk_ids:
            if table_id:
                found_table_ids.add(str(table_id))
            continue

        merged.append(row)
        if chunk_id is not None:
            existing_chunk_ids.add(str(chunk_id))
        if table_id:
            found_table_ids.add(str(table_id))

    unresolved = [tid for tid in missing_table_ids if tid not in found_table_ids]
    if unresolved:
        logger.warning(
            "主检索结果中以下表格占位符无法补查到 table chunk，将保留占位符: %s",
            unresolved,
        )

    return merged


def _validate_query_groups(
    groups: Any,
    name: str,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """校验多 query 分组结构 [{"query": str, "results": [...]}] 并返回 (query, results) 列表。"""
    if not isinstance(groups, list):
        raise TypeError(f"{name} 必须是列表，实际为 {type(groups).__name__}")

    normalized: list[tuple[str, list[dict[str, Any]]]] = []
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise TypeError(f"{name}[{index}] 必须是 dict，实际为 {type(group).__name__}")
        if "query" not in group or "results" not in group:
            raise ValueError(f"{name}[{index}] 必须包含 'query' 和 'results' 字段")
        query = group["query"]
        results = group["results"]
        if not isinstance(query, str):
            raise TypeError(f"{name}[{index}]['query'] 必须是字符串")
        if not isinstance(results, list):
            raise TypeError(f"{name}[{index}]['results'] 必须是列表")
        normalized.append((query, results))
    return normalized


async def complete_grouped_main_results_with_tables(
    query_groups: list[dict[str, Any]],
    table_fetcher: Callable[[list[str]], Awaitable[list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """多 query 分组版本：逐组补查主检索结果中的 ``[表: table_id]`` 对应 table chunk。

    参数：
    - query_groups: 形态为 ``[{"query": 问题, "results": [hit, ...]}, ...]``，
      与 ``MilvusOperator`` 的多 query 检索返回值一致。
    - table_fetcher: 同 ``complete_main_results_with_tables``，一般传
      ``MilvusOperator.get_tables_by_ids``。

    返回：新的分组列表，每组保留原来的 ``query`` 和其他字段，只把 ``results``
    替换为补查表格后的结果；不同 query 的组互不影响，不修改原对象。
    """
    normalized = _validate_query_groups(query_groups, "query_groups")
    completed_groups: list[dict[str, Any]] = []
    for group, (_, results) in zip(query_groups, normalized):
        new_group = dict(group)
        new_group["results"] = await complete_main_results_with_tables(
            results, table_fetcher
        )
        completed_groups.append(new_group)
    return completed_groups


# ---------------------------------------------------------------------------
# 二、内部辅助函数
# ---------------------------------------------------------------------------

def _to_number(value: Any) -> float:
    """把 score 转成 float；无法转成数字时返回负无穷，方便统一比较。"""
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


# ---------------------------------------------------------------------------
# 资料序号登记与元数据构造
# ---------------------------------------------------------------------------

class _SourceRegistry:
    """全局资料来源登记器：为独立资料单元分配序号并收集元数据。

    这里的“全局”指一次 tool 调用内的所有 query 分组共享同一个登记器：
    - 同一个来源（相同 source_type + id）在多个 query 中重复出现时复用同一个
      序号，``structuredContent.sources`` 只保留一份，``queries`` 记录所有关联
      的 query；
    - 新来源按首次出现顺序依次分配 1、2、3...；
    - 最终形成 ``{"sources": {"1": {...}, "2": {...}}}``，便于前端解析出
      ``[1]`` 这样的引用后直接按字符串 key 查找。
    """

    def __init__(self) -> None:
        self._key_to_index: dict[tuple[str, str], int] = {}
        self._sources: dict[str, dict[str, Any]] = {}
        self._next_index = 1

    def register(
        self,
        key: tuple[str, str],
        metadata: dict[str, Any],
        query: str,
    ) -> int:
        """登记一个来源并返回它的全局序号。

        - 首次出现：分配新序号，写入 metadata、index 和 queries；
        - 再次出现：复用序号，补充 queries，并用非空值补齐缺失字段；
        - 分数类字段取出现的最大值，排名类字段取最小值。
        """
        existing_index = self._key_to_index.get(key)
        if existing_index is None:
            index = self._next_index
            self._next_index += 1
            entry: dict[str, Any] = {
                "index": index,
                **metadata,
                "queries": [query],
            }
            self._sources[str(index)] = entry
            self._key_to_index[key] = index
            return index

        entry = self._sources[str(existing_index)]
        queries = entry.setdefault("queries", [])
        if query not in queries:
            queries.append(query)

        for field, value in metadata.items():
            if field in ("index", "queries") or value is None:
                continue
            if field in _MAX_SCORE_FIELDS:
                old_value = entry.get(field)
                if old_value is None or _to_number(value) > _to_number(old_value):
                    entry[field] = value
            elif field in _MIN_RANK_FIELDS:
                old_value = entry.get(field)
                if old_value is None or _to_number(value) < _to_number(old_value):
                    entry[field] = value
            elif entry.get(field) is None:
                entry[field] = value

        return existing_index

    def to_structured_content(self) -> dict[str, Any]:
        """生成 MCP structuredContent 的字典结构（JSON 可序列化）。"""
        sources: dict[str, dict[str, Any]] = {}
        for key, value in self._sources.items():
            entry = dict(value)
            entry["queries"] = list(value.get("queries", []))
            sources[key] = entry
        return {"sources": sources}


def _as_optional_str(value: Any) -> str | None:
    """把值转成字符串；None 或空字符串返回 None。"""
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


def _normalize_heading_path(value: Any) -> str | None:
    """把 heading_path 统一成字符串。

    Milvus 中 heading_path 存的是字符串（如 ``"总览 > SSL 2 对比 SSL 2+"``），
    但离线测试/本地 JSON 数据里可能是列表，这里统一用 ``" > "`` 拼接。
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return " > ".join(parts) if parts else None
    text = str(value).strip()
    return text or None


def _first_present(rows: list[dict[str, Any]], field: str) -> Any:
    """按顺序取第一个非 None 且非空字符串的字段值。"""
    for row in rows:
        value = row.get(field)
        if value is None:
            continue
        if isinstance(value, str) and value == "":
            continue
        return value
    return None


def _numeric_values(rows: list[dict[str, Any]], field: str) -> list[int | float]:
    """收集 rows 中某字段的数值（用于多 part 表格聚合页码）。"""
    values: list[int | float] = []
    for row in rows:
        value = row.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(value)
    return values


def _aggregate_score_field(rows: list[dict[str, Any]], field: str) -> Any:
    """取 rows 中某分数类字段的最大值；没有有效值时返回 None。"""
    valid_values = [
        row.get(field)
        for row in rows
        if row.get(field) is not None
        and _to_number(row.get(field)) != float("-inf")
    ]
    if not valid_values:
        return None
    return max(valid_values, key=_to_number)


def _aggregate_rank_field(rows: list[dict[str, Any]], field: str) -> Any:
    """取 rows 中某排名字段的最小值；没有有效值时返回 None。"""
    valid_values = [
        row.get(field)
        for row in rows
        if row.get(field) is not None
        and _to_number(row.get(field)) != float("-inf")
    ]
    if not valid_values:
        return None
    return min(valid_values, key=_to_number)


def _build_common_source_metadata(
    rows: list[dict[str, Any]],
    source_type: str,
    *,
    route_score_fields: tuple[str, ...] = (),
    route_rank_fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    """构造所有来源共有的 metadata 字段。

    rows 对 text/image 是单条结果，对多 part 表格是全部 part。
    缺省字段显式保留为 None，保证前端拿到的 sources 结构稳定。
    分数类字段取最大值，排名类字段取最小值。
    """
    page_starts = _numeric_values(rows, "page_start")
    page_ends = _numeric_values(rows, "page_end")
    book_page_starts = _numeric_values(rows, "book_page_start")
    book_page_ends = _numeric_values(rows, "book_page_end")

    metadata: dict[str, Any] = {
        "source_type": source_type,
        "chunk_id": _as_optional_str(_first_present(rows, "chunk_id")),
        "doc_id": _as_optional_str(_first_present(rows, "doc_id")),
        "source_file": _as_optional_str(_first_present(rows, "source_file")),
        "heading_path": _normalize_heading_path(_first_present(rows, "heading_path")),
        "page_start": min(page_starts) if page_starts else None,
        "page_end": max(page_ends) if page_ends else None,
        "book_page_start": min(book_page_starts) if book_page_starts else None,
        "book_page_end": max(book_page_ends) if book_page_ends else None,
        "score": _aggregate_score_field(rows, "score"),
        "rrf_score": _aggregate_score_field(rows, "rrf_score"),
    }

    for field in route_score_fields:
        metadata[field] = _aggregate_score_field(rows, field)
    for field in route_rank_fields:
        metadata[field] = _aggregate_rank_field(rows, field)

    return metadata


def _build_text_source_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """构造 text 来源的元数据（含原始 content）。"""
    metadata = _build_common_source_metadata(
        [row],
        "text",
        route_score_fields=_MAIN_ROUTE_SCORE_FIELDS,
        route_rank_fields=_MAIN_ROUTE_RANK_FIELDS,
    )
    content = row.get("content")
    metadata["content"] = content if isinstance(content, str) else None
    return metadata


def _build_table_source_metadata(
    parts: list[dict[str, Any]],
    table_id: Any,
) -> dict[str, Any]:
    """构造独立 table 来源的元数据。

    同一 table_id 的多 part 合并为一个来源：chunk_ids 记录全部 part，
    content 按 part 顺序拼接原始内容。
    """
    metadata = _build_common_source_metadata(
        parts,
        "table",
        route_score_fields=_MAIN_ROUTE_SCORE_FIELDS,
        route_rank_fields=_MAIN_ROUTE_RANK_FIELDS,
    )
    normalized_table_id = _as_optional_str(table_id) or _as_optional_str(
        _first_present(parts, "table_id")
    )
    chunk_ids = [
        str(part["chunk_id"])
        for part in parts
        if part.get("chunk_id") is not None and str(part.get("chunk_id")) != ""
    ]
    contents = [
        str(part.get("content"))
        for part in parts
        if part.get("content") is not None and str(part.get("content")) != ""
    ]

    metadata["table_id"] = normalized_table_id
    metadata["table_title"] = _as_optional_str(_first_present(parts, "table_title"))
    metadata["chunk_ids"] = chunk_ids
    metadata["content"] = "\n\n".join(contents) if contents else None
    return metadata


def _build_image_source_metadata(image_result: dict[str, Any]) -> dict[str, Any]:
    """构造独立 image 来源的元数据（不包含图片 base64）。"""
    metadata = _build_common_source_metadata(
        [image_result],
        "image",
        route_score_fields=_IMAGE_ROUTE_SCORE_FIELDS,
        route_rank_fields=_IMAGE_ROUTE_RANK_FIELDS,
    )
    metadata["image_id"] = _as_optional_str(image_result.get("image_id"))
    metadata["image_uri"] = _as_optional_str(image_result.get("image_uri"))
    metadata["caption"] = _as_optional_str(image_result.get("caption"))
    return metadata


def _text_source_key(row: dict[str, Any]) -> tuple[str, str]:
    chunk_id = _as_optional_str(row.get("chunk_id"))
    return ("text", chunk_id if chunk_id is not None else f"__anon_text_{id(row)}")


def _table_source_key(
    table_id: Any,
    parts: list[dict[str, Any]],
) -> tuple[str, str]:
    normalized_table_id = _as_optional_str(table_id) or _as_optional_str(
        _first_present(parts, "table_id")
    )
    if normalized_table_id is not None:
        return ("table", normalized_table_id)
    chunk_id = _as_optional_str(_first_present(parts, "chunk_id"))
    fallback_id = chunk_id if chunk_id is not None else f"__anon_table_{id(parts[0])}"
    return ("table", fallback_id)


def _image_source_key(image_id: str) -> tuple[str, str]:
    return ("image", image_id)


def _make_image_content(data: bytes | str, mime_type: str) -> ImageContent:
    """构造 MCP ImageContent。

    参数：
    - data: 图片原始字节，或已经 base64 编码的字符串（不能带 data URI 前缀）；
    - mime_type: 图片 MIME 类型，例如 ``image/png``。

    MCP 的 ImageContent 要求 ``data`` 是纯 base64、MIME 类型单独放在 mimeType
    字段中；因此这里统一转换成这种结构。
    """
    if isinstance(data, bytes):
        encoded = base64.b64encode(data).decode("ascii")
    else:
        encoded = data.strip()

    if not encoded:
        raise ValueError("图片 base64 数据不能为空")

    mime_type = mime_type.strip()
    if not mime_type:
        raise ValueError("图片 MIME 类型不能为空")

    # 注意：mcp 新版本字段名是 mime_type，但校验别名仍是 mimeType；
    # 使用 mimeType 关键字可以在新旧版本中构造同一个对象。
    return ImageContent(type="image", data=encoded, mimeType=mime_type)


def _parse_data_uri(data_uri: str) -> tuple[str, str]:
    """把 base64 data URI 拆成 (纯 base64 数据, MIME 类型)。

    仅支持 ``data:<mime>;base64,<payload>`` 形式；格式不合法时抛 ValueError。
    """
    if not data_uri.startswith("data:"):
        raise ValueError("不是 data URI")
    header, separator, payload = data_uri.partition(",")
    if not separator:
        raise ValueError("data URI 缺少逗号分隔符")

    meta_parts = header[len("data:") :].split(";")
    mime_type = meta_parts[0].strip().lower()
    is_base64 = any(part.strip().lower() == "base64" for part in meta_parts[1:])
    if not is_base64:
        raise ValueError("data URI 不是 base64 编码")
    if not mime_type:
        raise ValueError("data URI 缺少 MIME 类型")

    payload = payload.strip()
    if not payload:
        raise ValueError("data URI 的 base64 数据为空")
    return payload, mime_type


def _image_content_from_data_uri(data_uri: str) -> ImageContent:
    """把 base64 data URI 转成 MCP ImageContent。"""
    payload, mime_type = _parse_data_uri(data_uri)
    if not mime_type.startswith("image/"):
        raise ValueError(f"data URI 不是图片类型: {mime_type}")
    return _make_image_content(payload, mime_type)


async def _read_local_image_content(image_path: Path) -> ImageContent | None:
    """读取本地图片文件并转成 MCP ImageContent；读取失败返回 None。"""
    if not await asyncio.to_thread(image_path.is_file):
        logger.warning("本地图片文件不存在，无法加载: %s", image_path)
        return None

    try:
        data = await asyncio.to_thread(image_path.read_bytes)
    except OSError as exc:
        logger.warning("读取本地图片失败 %s: %s", image_path, exc)
        return None

    mime_type = mimetypes.guess_type(str(image_path))[0] or ""
    if not mime_type.startswith("image/"):
        logger.warning("无法识别图片 MIME 类型，跳过图片: %s", image_path)
        return None
    return _make_image_content(data, mime_type)


async def _default_image_content_builder(
    image_result: dict[str, Any],
) -> ImageContent | None:
    """未传入 builder 时的默认图片构造：只处理 data URI 和绝对本地路径。

    相对路径需要 base_dir 才能定位，因此建议调用方传入
    ``build_local_image_content_builder(base_dir)``。
    """
    image_uri = str(image_result.get("image_uri") or "").strip()
    if not image_uri:
        return None

    if image_uri.startswith("data:"):
        try:
            return _image_content_from_data_uri(image_uri)
        except ValueError as exc:
            logger.warning("解析图片 data URI 失败: %s", exc)
            return None

    if image_uri.startswith(("http://", "https://")):
        logger.warning(
            "image_uri 是网络地址，默认 builder 不会联网下载图片: %s", image_uri
        )
        return None

    image_path = Path(image_uri)
    if not image_path.is_absolute():
        logger.warning(
            "image_uri 是相对路径但未提供 image_content_builder，无法定位图片: %s",
            image_uri,
        )
        return None
    return await _read_local_image_content(image_path)


async def _load_local_image_content(
    image_asset_dir: Path,
    image_id: str,
) -> ImageContent | None:
    """在本地图片目录中按 image_id 查找图片并转成 MCP ImageContent。

    依次尝试 ``.png`` / ``.jpg`` / ``.jpeg`` / ``.webp``。
    找不到、image_id 含路径分隔符或读取失败时返回 None。
    """
    # 防止占位符里的 id 带路径分隔符导致越出图片目录
    if not image_id or Path(image_id).name != image_id:
        logger.warning("图片 image_id 不合法，跳过本地查找: %r", image_id)
        return None

    for extension in LOCAL_IMAGE_EXTENSIONS:
        image_path = image_asset_dir / f"{image_id}{extension}"
        if await asyncio.to_thread(image_path.is_file):
            return await _read_local_image_content(image_path)

    return None


def build_local_image_content_builder(
    base_dir: str | Path,
) -> Callable[[dict[str, Any]], Awaitable[ImageContent | None]]:
    """构造一个从本地目录读取图片并转成 MCP ImageContent 的 builder。

    使用场景：image collection 中存的 ``image_uri`` 是相对路径
    （例如 ``assets/images/image_p04_01.png``，相对于 ``rag_output``）。
    本模块需要把图片转成 MCP ImageContent 的纯 base64 数据，因此通过这个
    builder 把 ``image_uri`` 指向的本地文件读出来并编码。

    参数：
    - base_dir: 本地图片根目录，例如 ``pdf-rag-chunker/rag_output``；
      如果 ``image_uri`` 本身是绝对路径则直接使用该路径。

    返回：接收一条图片检索结果、返回 ImageContent 或 None 的回调。
    支持：
    - 本地相对/绝对路径；
    - ``data:image/...;base64,...``（会去掉 data URI 前缀）；
    - ``http(s)`` 网络地址不会在此联网下载，记录 warning 并返回 None，
      需要联网时请传入自定义 ``image_content_builder``。
    """
    root = Path(base_dir).resolve()

    async def builder(image_result: dict[str, Any]) -> ImageContent | None:
        image_uri = str(image_result.get("image_uri") or "").strip()
        if not image_uri:
            return None

        if image_uri.startswith("data:"):
            try:
                return _image_content_from_data_uri(image_uri)
            except ValueError as exc:
                logger.warning("解析图片 data URI 失败: %s", exc)
                return None

        if image_uri.startswith(("http://", "https://")):
            logger.warning(
                "image_uri 是网络地址，本地 builder 不会联网下载图片: %s",
                image_uri,
            )
            return None

        image_path = Path(image_uri)
        if not image_path.is_absolute():
            image_path = root / image_path
        return await _read_local_image_content(image_path.resolve())

    return builder


def _filter_and_dedupe_images(
    image_results: list[dict[str, Any]],
    image_score_threshold: float | None,
    score_key: str,
) -> dict[str, dict[str, Any]]:
    """按 score 阈值过滤图片检索结果，并按 image_id 去重（保留最高分）。

    返回：``{image_id: image_result}`` 字典。
    """
    by_id: dict[str, dict[str, Any]] = {}

    for result in image_results:
        if not isinstance(result, dict):
            continue
        image_id = result.get("image_id")
        if image_id is None or str(image_id).strip() == "":
            logger.warning("忽略缺少 image_id 的图片检索结果: %r", result)
            continue
        image_id = str(image_id)

        score = result.get(score_key)
        if image_score_threshold is not None:
            # 没有 score 或 score 无效时，无法判断是否达标，按不达标处理
            if _to_number(score) < image_score_threshold:
                continue

        existing = by_id.get(image_id)
        if existing is None or _to_number(score) > _to_number(existing.get(score_key)):
            by_id[image_id] = result

    return by_id


def _build_table_map(
    main_results: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """从主检索结果中收集 table chunk，按 table_id 分组。

    为什么用 list：一张表可能因为超长被拆成多个 part（共享 table_id，
    通过 part_index / part_total 标识），替换时需要把所有 part 按序拼起来。
    """
    table_map: dict[str, list[dict[str, Any]]] = {}
    for row in main_results:
        if not isinstance(row, dict):
            continue
        table_id = row.get("table_id")
        is_table = row.get("chunk_type") == "table" or bool(table_id)
        if not is_table or not table_id:
            continue
        table_map.setdefault(str(table_id), []).append(row)

    # 按 part_index（再按 chunk_index）排序，保证多 part 表格的顺序正确
    for parts in table_map.values():
        parts.sort(
            key=lambda r: (
                r.get("part_index") if isinstance(r.get("part_index"), int) else 1,
                r.get("chunk_index") if isinstance(r.get("chunk_index"), int) else 0,
            )
        )
    return table_map


def _clean_table_content(content: str, table_id: str) -> str:
    """去掉 table chunk 内容开头自指的 ``[表: table_id]`` 标记。

    table chunk 的 ``content`` 首行通常也是 ``[表: table_id]``（它自己是这张表）。
    当把 table 内容替换进 text 占位符时，去掉这一行，避免把占位标记带进 prompt，
    也避免后续逻辑误以为还有占位符需要继续替换。
    """
    if not isinstance(content, str):
        return ""
    pattern = re.compile(
        rf"^[ \t]*\[表:\s*{re.escape(str(table_id))}\s*\][ \t]*\r?\n?",
    )
    cleaned = pattern.sub("", content, count=1)
    return cleaned.strip()


def _build_table_texts(
    table_map: dict[str, list[dict[str, Any]]],
) -> dict[str, str]:
    """把每个 table_id 的所有 part 内容拼成一段可直接放进 prompt 的文本。"""
    table_texts: dict[str, str] = {}
    for table_id, parts in table_map.items():
        part_texts = []
        for part in parts:
            cleaned = _clean_table_content(part.get("content") or "", table_id)
            if cleaned:
                part_texts.append(cleaned)
        if part_texts:
            table_texts[table_id] = "\n\n".join(part_texts)
    return table_texts


def _make_text_block(text: str) -> TextContent:
    """构造 MCP 文本内容块。"""
    return TextContent(type="text", text=text)


def _make_source_marker(index: int) -> TextContent:
    """构造独立资料单元前的序号标记文本块，例如 ``[资料1]``。"""
    return _make_text_block(f"[资料{index}]")


# ---------------------------------------------------------------------------
# 三、上下文内容块拼接（MCP tool 返回值）
# ---------------------------------------------------------------------------

async def _build_query_group_blocks(
    main_results: list[dict[str, Any]],
    image_results: list[dict[str, Any]],
    *,
    query: str,
    source_registry: _SourceRegistry,
    image_score_threshold: float | None,
    score_key: str,
    image_content_builder: Callable[[dict[str, Any]], Awaitable[ImageContent | None]] | None,
    asset_dir: Path | None,
    local_image_cache: dict[str, ImageContent | None],
    warned_missing_images: set[str],
    warned_missing_tables: set[str],
) -> list[TextContent | ImageContent]:
    """为单个 query 分组生成参考资料 content blocks（不包含外层的“问题：...”标题）。

    每个 query 分组都有自己独立的 image_results / main_results：
    - 图片过滤、占位符匹配、表格替换、本地图片回退都在当前分组内完成；
    - 当前分组未引用的高分图片只追加到当前分组末尾；
    - 不同 query 分组之间不去重，同一 chunk/图片可在多个分组中重复出现；
    - 独立的 text / table / image 会在内容前插入 ``[资料N]`` 标记并登记到
      ``source_registry``（多个 query 共享同一个登记器）；
    - 嵌入在 text 中的 table（通过 ``[表: ...]`` 替换）和 image（通过
      ``[图: ...]`` 替换或本地回退）属于该 text 来源的一部分，不单独编号、
      不单独写入 structuredContent。
    """
    # ---------- 1) 图片结果过滤与去重 ----------
    image_by_id = _filter_and_dedupe_images(
        image_results,
        image_score_threshold=image_score_threshold,
        score_key=score_key,
    )

    # ---------- 2) 收集表格并拼接 table 文本 ----------
    table_map = _build_table_map(main_results)
    table_texts = _build_table_texts(table_map)

    # 先扫描所有非 table 结果，记录哪些 table_id 被 text 中的占位符引用。
    # 被引用的 table chunk 内容会在占位符位置替换出现，不单独作为资料单元输出。
    referenced_table_ids: set[str] = set()
    for row in main_results:
        if not isinstance(row, dict) or row.get("chunk_type") == "table":
            continue
        content = row.get("content")
        if isinstance(content, str):
            for match in TABLE_PLACEHOLDER_PATTERN.finditer(content):
                referenced_table_ids.add(match.group(1).strip())

    # ---------- 3) 开始构造当前 query 分组的内容块 ----------
    content_blocks: list[TextContent | ImageContent] = []

    # 记录已经通过占位符嵌入到 text 中的图片 ID：它们不是独立资料单元，
    # 后面也不应再作为“相关图片”追加。
    inserted_image_ids: set[str] = set()

    # 记录当前分组已经输出过的独立 table（table_id 或 chunk_id），
    # 避免同一张表的多 part / 重复行被输出多次。
    emitted_table_keys: set[tuple[str, str]] = set()

    # 记录是否已经开始输出参考资料（用于加一个简单的段落标题）
    has_context = False

    def ensure_context_heading() -> None:
        """首次输出 text/table 参考资料时加上段落标题。"""
        nonlocal has_context
        if not has_context:
            content_blocks.append(_make_text_block("参考资料："))
            has_context = True

    def append_text_block(text: str) -> None:
        """追加一个非空文本块。"""
        if text and text.strip():
            content_blocks.append(_make_text_block(text))

    async def resolve_image_content(
        image_result: dict[str, Any],
        image_id: str,
        content_builder: Callable[[dict[str, Any]], Awaitable[ImageContent | None]],
    ) -> ImageContent | None:
        """把图片结果构造成 ImageContent；失败时记录 warning 并返回 None。"""
        image_content = await content_builder(image_result)
        if image_content is None:
            logger.warning("图片 %s 的 image_content_builder 未返回图片内容，跳过图片块", image_id)
            return None
        if not isinstance(image_content, ImageContent):
            logger.warning(
                "图片 %s 的 image_content_builder 返回类型不是 ImageContent: %s",
                image_id,
                type(image_content).__name__,
            )
            return None
        return image_content

    async def append_image_block(
        image_result: dict[str, Any],
        image_id: str,
        content_builder: Callable[[dict[str, Any]], Awaitable[ImageContent | None]],
    ) -> bool:
        """把图片结果变成 ImageContent 并追加（用于嵌入 text 的图片，不编号）。"""
        image_content = await resolve_image_content(
            image_result, image_id, content_builder
        )
        if image_content is None:
            return False
        content_blocks.append(image_content)
        return True

    for row in main_results:
        if not isinstance(row, dict):
            continue

        is_table = row.get("chunk_type") == "table" or bool(row.get("table_id"))

        # ---------- 3a) 独立 table 资料单元 ----------
        if is_table:
            table_id = row.get("table_id")
            normalized_table_id = "" if table_id is None else str(table_id)
            # 如果这个 table 被某个 text 占位符引用，则在占位处替换，不单独编号
            if normalized_table_id and normalized_table_id in referenced_table_ids:
                continue

            if normalized_table_id:
                # 同一 table_id 的所有 part 合并为一个资料单元
                parts = table_map.get(normalized_table_id, [row])
                table_text = table_texts.get(normalized_table_id)
            else:
                parts = [row]
                table_text = _clean_table_content(
                    row.get("content") or "", normalized_table_id
                )

            if not table_text:
                continue

            table_key = _table_source_key(table_id, parts)
            if table_key in emitted_table_keys:
                continue
            emitted_table_keys.add(table_key)

            ensure_context_heading()
            metadata = _build_table_source_metadata(parts, table_id)
            index = source_registry.register(table_key, metadata, query)
            content_blocks.append(_make_source_marker(index))
            append_text_block(table_text)
            continue

        # ---------- 3b) text chunk：先登记为独立资料单元 ----------
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        ensure_context_heading()
        text_key = _text_source_key(row)
        metadata = _build_text_source_metadata(row)
        index = source_registry.register(text_key, metadata, query)
        content_blocks.append(_make_source_marker(index))

        def replace_table(match: re.Match[str]) -> str:
            table_id = match.group(1).strip()
            table_text = table_texts.get(table_id)
            if table_text is not None:
                return table_text
            if table_id not in warned_missing_tables:
                warned_missing_tables.add(table_id)
                logger.warning(
                    "遇到 [表: %s] 但没有可用的 table chunk，保留占位符原样",
                    table_id,
                )
            return match.group(0)

        # 先完成表格占位符替换；替换进去的 table 文本属于当前 text 来源，
        # 不再递归做图片占位符解析。
        text_after_table = TABLE_PLACEHOLDER_PATTERN.sub(replace_table, content)

        # ---------- 3c) text chunk：按 [图: image_id] 切分成文本块 + 图片块 ----------
        cursor = 0
        text_buffer: list[str] = []

        def flush_text_buffer() -> None:
            if text_buffer:
                append_text_block("".join(text_buffer))
                text_buffer.clear()

        for match in IMAGE_PLACEHOLDER_PATTERN.finditer(text_after_table):
            # 先把占位符前面的普通文本加入缓冲区
            text_buffer.append(text_after_table[cursor : match.start()])
            image_id = match.group(1).strip()
            image_result = image_by_id.get(image_id)

            if image_result is None:
                # 高分图片结果里没有该 image_id：尝试从本地图片目录回退加载
                local_image_content: ImageContent | None = None
                if asset_dir is not None:
                    if image_id in local_image_cache:
                        local_image_content = local_image_cache[image_id]
                    else:
                        local_image_content = await _load_local_image_content(
                            asset_dir, image_id
                        )
                        local_image_cache[image_id] = local_image_content

                if local_image_content is not None:
                    # 找到本地图片：嵌入当前 text 来源，不单独编号
                    flush_text_buffer()
                    content_blocks.append(local_image_content)
                else:
                    # 高分结果和本地文件都没有：保留原始占位符文本
                    if image_id not in warned_missing_images:
                        warned_missing_images.add(image_id)
                        if asset_dir is None:
                            logger.warning(
                                "图片占位符 [图: %s] 未匹配到高分图片结果，"
                                "且未提供 image_asset_dir，保留占位符文本",
                                image_id,
                            )
                        else:
                            logger.warning(
                                "图片占位符 [图: %s] 未匹配到高分图片结果，"
                                "且本地目录中未找到图片文件，保留占位符文本",
                                image_id,
                            )
                    text_buffer.append(match.group(0))
            else:
                # 匹配到高分图片：嵌入当前 text 来源，不单独编号
                flush_text_buffer()
                content_builder = (
                    image_content_builder or _default_image_content_builder
                )
                if await append_image_block(image_result, image_id, content_builder):
                    inserted_image_ids.add(image_id)
                else:
                    # 图片内容构造失败时保留占位符文本，不静默丢失
                    text_buffer.append(match.group(0))

            cursor = match.end()

        # 把最后一个图片占位符之后的文本加入缓冲区并输出
        text_buffer.append(text_after_table[cursor:])
        flush_text_buffer()

    # ---------- 4) 追加未被占位符引用的高分独立图片 ----------
    unreferenced_images = [
        (image_id, result)
        for image_id, result in image_by_id.items()
        if image_id not in inserted_image_ids
    ]
    # 按 score 从高到低排序；没有 score 的排在后面
    unreferenced_images.sort(
        key=lambda item: _to_number(item[1].get(score_key)),
        reverse=True,
    )

    if unreferenced_images:
        content_blocks.append(_make_text_block("相关图片："))
        content_builder = image_content_builder or _default_image_content_builder
        for image_id, image_result in unreferenced_images:
            # 先构造图片内容：构造失败就不分配序号、不写入 sources
            image_content = await resolve_image_content(
                image_result, image_id, content_builder
            )
            if image_content is None:
                append_text_block(f"[图片 {image_id} 未能生成可用的图片内容]")
                continue

            image_key = _image_source_key(image_id)
            metadata = _build_image_source_metadata(image_result)
            index = source_registry.register(image_key, metadata, query)
            content_blocks.append(_make_source_marker(index))

            # caption 只用于辅助检索，不加入给 LLM 的参考资料文本；只附加原始图片。
            content_blocks.append(image_content)

    # ---------- 5) 返回当前 query 分组的参考资料块 ----------
    return content_blocks


async def build_mcp_tool_result(
    main_groups: list[dict[str, Any]],
    image_groups: list[dict[str, Any]] | None = None,
    *,
    image_score_threshold: float | None = None,
    score_key: str = "score",
    image_content_builder: Callable[[dict[str, Any]], Awaitable[ImageContent | None]] | None = None,
    image_asset_dir: str | Path | None = None,
) -> CallToolResult:
    """把多 query 的主检索结果与图片检索结果拼成可直接返回的 MCP tool 结果。

    多 query 之间完全隔离：每个 query 独立分段、独立做表格/图片占位符替换，
    不同 query 召回到相同内容时会在各自分组中保留重复。

    返回 ``CallToolResult``：
    - ``content``：``list[TextContent | ImageContent]``。独立的 text chunk、
      独立 table（按 table_id 聚合多 part）、独立 image 前都会插入单独的
      ``TextContent`` 序号标记，如 ``[资料1]``；嵌入在 text 里的 table/image
      只作为该 text 内容的一部分，不额外编号；
    - ``structuredContent``：``{"sources": {"1": {...}, "2": {...}}}``。
      每个条目对应一个全局唯一序号，包含来源类型、关联 queries、chunk/table/
      image ID、文件、标题路径、页码、score、rrf_score、各路 score/rank、
      原文 content / caption 等元数据；同一来源在多个 query 中重复出现时复用
      同一个序号，sources 只保留一份（分数取最大值，排名取最小值）。

    参数：
    - main_groups: 主 collection 多 query 检索结果，形态为
      ``[{"query": 问题, "results": [main hit, ...]}, ...]``；建议先经过
      ``complete_grouped_main_results_with_tables`` 补齐缺失表格。
    - image_groups: image collection 多 query 检索结果，形态同上；每个分组
      的 ``query`` 必须与 ``main_groups`` 对应位置一致。传 None 或空列表表示
      所有 query 组都没有图片检索结果（仍会尝试从 image_asset_dir 本地回退）。
    - image_score_threshold: 图片 score 阈值；每个 query 分组内独立过滤。
    - score_key: 图片结果中用作 score 比较的字段名，默认 ``"score"``。
    - image_content_builder: 高分图片结果到 MCP ``ImageContent`` 的构造函数；
      一般传 ``build_local_image_content_builder(base_dir)``。不传时只能处理
      data URI 和绝对本地路径，无法定位相对路径或联网下载 HTTP 图片。
    - image_asset_dir: 本地图片目录（如 ``rag_output/assets/images``）；占位符在
      当前 query 分组的高分图片中匹配不到时，从该目录按 ``{image_id}.png/.jpg/
      .jpeg/.webp`` 查找并转成 MCP ``ImageContent`` 插入；找不到时保留占位符并告警。

    注意：LLM 回答中的引用格式（例如 ``[1]``）约定属于 MCP tool description 的
    职责，不在 content blocks 中额外插入说明文本；上下文中资料标记为
    ``[资料1]``，对应 ``structuredContent.sources["1"]``。
    """
    main_normalized = _validate_query_groups(main_groups, "main_groups")
    if not main_normalized:
        raise ValueError("main_groups 不能为空")

    if image_groups is None or image_groups == []:
        image_results_per_group: list[list[dict[str, Any]]] = [
            [] for _ in main_normalized
        ]
    else:
        image_normalized = _validate_query_groups(image_groups, "image_groups")
        if len(image_normalized) != len(main_normalized):
            raise ValueError(
                f"image_groups 数量 ({len(image_normalized)}) 必须与 main_groups "
                f"数量 ({len(main_normalized)}) 一致"
            )
        for index, ((main_query, _), (image_query, _)) in enumerate(
            zip(main_normalized, image_normalized)
        ):
            if main_query != image_query:
                raise ValueError(
                    f"第 {index} 组 query 不一致：main_groups={main_query!r}, "
                    f"image_groups={image_query!r}"
                )
        image_results_per_group = [
            results for _, results in image_normalized
        ]

    # 本地图片目录和缓存、告警去重集合在多个 query 组之间共享，
    # 但每个分组的占位符匹配与图片去重状态是独立的。
    asset_dir = Path(image_asset_dir).resolve() if image_asset_dir is not None else None
    local_image_cache: dict[str, ImageContent | None] = {}
    warned_missing_images: set[str] = set()
    warned_missing_tables: set[str] = set()

    # 所有 query 分组共享同一个来源登记器，实现全局连续编号与跨 query 复用
    source_registry = _SourceRegistry()

    content_blocks: list[TextContent | ImageContent] = []
    for (query, main_results), image_results in zip(
        main_normalized, image_results_per_group
    ):
        # 每个 query 独立分段：问题标题 + 该 query 自己的参考资料
        content_blocks.append(_make_text_block(f"问题：{query}"))
        content_blocks.extend(
            await _build_query_group_blocks(
                main_results,
                image_results,
                query=query,
                source_registry=source_registry,
                image_score_threshold=image_score_threshold,
                score_key=score_key,
                image_content_builder=image_content_builder,
                asset_dir=asset_dir,
                local_image_cache=local_image_cache,
                warned_missing_images=warned_missing_images,
                warned_missing_tables=warned_missing_tables,
            )
        )

    return CallToolResult(
        content=content_blocks,
        structuredContent=source_registry.to_structured_content(),
        isError=False,
    )
