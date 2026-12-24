"""
上下文拼接工具：把主 collection / image collection 的检索结果组装成
MCP tool 可以直接返回的 CallToolResult（内容块 + structuredContent 来源元数据）。

设计约定：
- 所有 chunk 统一使用 ``chunk_id`` 作为唯一标识；
- text 中的占位符为 ``[表: {chunk_id}]`` 与 ``[图: {chunk_id}]``；
- 图片来源优先使用当前 query 的图片检索结果（按 ``chunk_id`` 匹配），未命中时
  根据占位符中的 ``chunk_id`` 提取文档 hash8，按固定约定定位本地 PNG：
  ``pdf-rag-chunker-{hash8}/chunk_output/assets/images/{chunk_id}.png``；
- 项目根固定为 ``prompt_builder.py`` 所在目录；图片只从本地文件读取（纯 PNG）。

本模块位于 Milvus 存储层之外，不直接访问数据库、不调用任何模型，只做纯数据
处理。检索结果是按 query 隔离的多 query 分组结构
``[{"query": 问题, "results": [...]}, ...]``，本模块按每个 query 独立处理：

1. ``complete_main_results_with_tables`` / ``complete_grouped_main_results_with_tables``：
   主检索 text 中出现 ``[表: chunk_id]`` 占位符时，如果对应 table chunk 不在本次
   检索结果中，调用传入的 ``table_fetcher``（通常为
   ``MilvusOperator.get_tables_by_chunk_ids``）按 chunk_id 补查缺失表格。

2. ``build_mcp_tool_result``：
   - 接收主检索分组 ``main_groups`` 与可选的图片检索分组 ``image_groups``；
   - 每个 query 独立分段，先输出 ``问题：{query}``，再输出该 query 的参考资料；
   - 把主结果 text 中的 ``[表: chunk_id]`` 替换为对应 table chunk 内容；
   - 把主结果 text 中的 ``[图: chunk_id]`` 替换为 MCP ``ImageContent`` 图片块；
   - 未被占位符引用但出现在 image_groups 中且能加载的图片追加到分组末尾；
   - 为独立资料单元分配全局唯一序号：
     * ``content`` 是 ``list[TextContent | ImageContent]``；
     * ``structuredContent`` 是 ``{"sources": {"1": 元数据, "2": 元数据, ...}}``；
   - 只有独立资料单元（text chunk、独立 table、未嵌入 text 的 image）才编号并
     写入 sources；嵌入在 text 中的 table/image 不单独编号、不写入 sources；
   - caption 只用于图片检索和来源元数据，不加入给 LLM 的上下文正文。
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

# 固定项目根：prompt_builder.py 位于仓库根目录
PROJECT_ROOT = Path(__file__).resolve().parent

# 占位符正则：例如 "[表: table-be6c4233-0017]" -> group(1) = "table-be6c4233-0017"
TABLE_PLACEHOLDER_PATTERN = re.compile(r"\[表:\s*([^\]]+?)\s*\]")
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[图:\s*([^\]]+?)\s*\]")

# chunk_id 形如 {chunk_type}-{doc_id前8位}-{chunk_index:04d}
_DOC_HASH8_PATTERN = re.compile(r"^[A-Za-z0-9_]+-([0-9a-fA-F]{8})-\d+$")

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

def _row_chunk_id(row: dict[str, Any]) -> str:
    """取行的 chunk_id 字符串；缺失时返回空字符串。"""
    value = row.get("chunk_id")
    return "" if value is None else str(value).strip()


async def complete_main_results_with_tables(
    main_results: list[dict[str, Any]],
    table_fetcher: Callable[[list[str]], Awaitable[list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """扫描主检索结果中的 ``[表: chunk_id]`` 占位符，补查缺失的 table chunk。

    参数：
    - main_results: 主 collection 的检索结果列表（dict 列表）。
      本函数不修改传入的 list 和其中的 dict。
    - table_fetcher: 接收缺失的 chunk_id 列表、返回 table 行列表的异步回调；
      实际使用时可传 ``MilvusOperator.get_tables_by_chunk_ids``。

    行为：
    1. 收集 main_results 中已有的 table chunk_id；
    2. 扫描非 table 结果的 ``content``，收集缺失的 ``[表: chunk_id]``；
    3. 对缺失的 chunk_id 去重后批量调用 ``table_fetcher``；
    4. 把返回的 table 行追加到结果尾部（按 chunk_id 去重）；
    5. 若仍找不到某个引用，只记录 warning 并保留原占位符，不删除任何内容。

    返回：新的结果列表（包含原始结果 + 补查到的 table 行）。
    """
    merged: list[dict[str, Any]] = list(main_results)

    existing_chunk_ids: set[str] = set()
    existing_table_chunks: set[str] = set()
    for row in merged:
        if not isinstance(row, dict):
            continue
        chunk_id = _row_chunk_id(row)
        if chunk_id:
            existing_chunk_ids.add(chunk_id)
        if row.get("chunk_type") == "table" and chunk_id:
            existing_table_chunks.add(chunk_id)

    missing_ids: list[str] = []
    seen_missing: set[str] = set()
    for row in merged:
        if not isinstance(row, dict) or row.get("chunk_type") == "table":
            continue
        content = row.get("content")
        if not isinstance(content, str):
            continue
        for match in TABLE_PLACEHOLDER_PATTERN.finditer(content):
            table_chunk_id = match.group(1).strip()
            if (
                table_chunk_id
                and table_chunk_id not in existing_table_chunks
                and table_chunk_id not in seen_missing
            ):
                seen_missing.add(table_chunk_id)
                missing_ids.append(table_chunk_id)

    if not missing_ids:
        return merged

    fetched_rows = await table_fetcher(missing_ids) or []
    found_ids: set[str] = set(existing_table_chunks)

    for row in fetched_rows:
        if not isinstance(row, dict):
            continue
        chunk_id = _row_chunk_id(row)
        if chunk_id and chunk_id in existing_chunk_ids:
            found_ids.add(chunk_id)
            continue

        merged.append(row)
        if chunk_id:
            existing_chunk_ids.add(chunk_id)
            found_ids.add(chunk_id)

    unresolved = [chunk_id for chunk_id in missing_ids if chunk_id not in found_ids]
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
    """多 query 分组版本：逐组补查主检索结果中的 ``[表: chunk_id]`` 对应 table chunk。

    参数：
    - query_groups: 形态为 ``[{"query": 问题, "results": [hit, ...]}, ...]``，
      与 ``MilvusOperator`` 的多 query 检索返回值一致。
    - table_fetcher: 同 ``complete_main_results_with_tables``，一般传
      ``MilvusOperator.get_tables_by_chunk_ids``。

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
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


def _as_optional_str(value: Any) -> str | None:
    """把值转成字符串；None 或空字符串返回 None。"""
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


def _normalize_heading_path(value: Any) -> str | None:
    """把 heading_path 统一成字符串。

    Milvus 中 heading_path 存的是字符串（如 ``"规格 > 最大声压级"``），
    但离线测试/本地 JSON 数据里可能是列表，这里统一用 ``" > "`` 拼接。
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return " > ".join(parts) if parts else None
    text = str(value).strip()
    return text or None


def _optional_number(value: Any) -> int | float | None:
    """取数值字段；非数值返回 None。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def _doc_hash8_from_chunk_id(chunk_id: str) -> str | None:
    """从 chunk_id 中提取文档 hash8；格式不符合约定时返回 None。"""
    match = _DOC_HASH8_PATTERN.match(chunk_id.strip())
    return match.group(1) if match else None


def _placeholder_image_path(chunk_id: str) -> Path | None:
    """按占位符 chunk_id 推导本地图片路径。

    约定：chunk_id = ``{type}-{doc8}-{index:04d}``，图片保存于
    ``PROJECT_ROOT/pdf-rag-chunker-{doc8}/chunk_output/assets/images/{chunk_id}.png``。
    """
    doc_hash8 = _doc_hash8_from_chunk_id(chunk_id)
    if doc_hash8 is None:
        return None
    return (
        PROJECT_ROOT
        / f"pdf-rag-chunker-{doc_hash8}"
        / "chunk_output"
        / "assets"
        / "images"
        / f"{chunk_id}.png"
    )


def _image_path_from_uri(image_uri: str) -> Path | None:
    """把检索结果中的 image_uri 解析为本地路径。

    ``image_uri`` 约定为相对项目根的完整路径；同时兼容绝对本地路径。
    """
    value = image_uri.strip()
    if not value or value.startswith(("http://", "https://", "data:")):
        return None
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


async def _read_local_image(path: Path) -> ImageContent | None:
    """读取本地 PNG 文件并转成 MCP ImageContent；读取失败返回 None。"""
    if path.suffix.lower() != ".png":
        logger.warning("图片约定为 PNG 格式，跳过非 PNG 文件: %s", path)
        return None
    if not await asyncio.to_thread(path.is_file):
        logger.warning("本地图片文件不存在，无法加载: %s", path)
        return None

    try:
        data = await asyncio.to_thread(path.read_bytes)
    except OSError as exc:
        logger.warning("读取本地图片失败 %s: %s", path, exc)
        return None

    if not data:
        logger.warning("本地图片文件为空，跳过: %s", path)
        return None

    mime_type = mimetypes.guess_type(str(path))[0] or ""
    if not mime_type.startswith("image/"):
        logger.warning("无法识别图片 MIME 类型，跳过图片: %s", path)
        return None
    return _make_image_content(data, mime_type)


# ---------------------------------------------------------------------------
# 资料序号登记与元数据构造
# ---------------------------------------------------------------------------

class _SourceRegistry:
    """全局资料来源登记器：为独立资料单元分配序号并收集元数据。

    这里的“全局”指一次 tool 调用内的所有 query 分组共享同一个登记器：
    - 同一个来源（相同 source_type + chunk_id）在多个 query 中重复出现时复用
      同一个序号，``structuredContent.sources`` 只保留一份，``queries`` 记录所有
      关联的 query；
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


def _build_common_source_metadata(
    row: dict[str, Any],
    source_type: str,
    *,
    route_score_fields: tuple[str, ...] = (),
    route_rank_fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    """构造所有来源共有的 metadata 字段。"""
    metadata: dict[str, Any] = {
        "source_type": source_type,
        "chunk_id": _as_optional_str(row.get("chunk_id")),
        "doc_id": _as_optional_str(row.get("doc_id")),
        "source_file": _as_optional_str(row.get("source_file")),
        "heading_path": _normalize_heading_path(row.get("heading_path")),
        "page_start": _optional_number(row.get("page_start")),
        "page_end": _optional_number(row.get("page_end")),
        "book_page_start": _optional_number(row.get("book_page_start")),
        "book_page_end": _optional_number(row.get("book_page_end")),
        "score": _optional_number(row.get("score")),
        "rrf_score": _optional_number(row.get("rrf_score")),
    }

    for field in route_score_fields:
        metadata[field] = _optional_number(row.get(field))
    for field in route_rank_fields:
        metadata[field] = _optional_number(row.get(field))

    return metadata


def _build_text_source_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """构造 text 来源的元数据（含原始 content）。"""
    metadata = _build_common_source_metadata(
        row,
        "text",
        route_score_fields=_MAIN_ROUTE_SCORE_FIELDS,
        route_rank_fields=_MAIN_ROUTE_RANK_FIELDS,
    )
    content = row.get("content")
    metadata["content"] = content if isinstance(content, str) else None
    return metadata


def _build_table_source_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """构造独立 table 来源的元数据。"""
    metadata = _build_common_source_metadata(
        row,
        "table",
        route_score_fields=_MAIN_ROUTE_SCORE_FIELDS,
        route_rank_fields=_MAIN_ROUTE_RANK_FIELDS,
    )
    metadata["table_title"] = _as_optional_str(row.get("table_title"))
    content = row.get("content")
    metadata["content"] = content if isinstance(content, str) else None
    return metadata


def _build_image_source_metadata(image_result: dict[str, Any]) -> dict[str, Any]:
    """构造独立 image 来源的元数据（不包含图片 base64）。"""
    metadata = _build_common_source_metadata(
        image_result,
        "image",
        route_score_fields=_IMAGE_ROUTE_SCORE_FIELDS,
        route_rank_fields=_IMAGE_ROUTE_RANK_FIELDS,
    )
    metadata["image_uri"] = _as_optional_str(image_result.get("image_uri"))
    metadata["caption"] = _as_optional_str(image_result.get("caption"))
    return metadata


def _source_key(source_type: str, row: dict[str, Any]) -> tuple[str, str]:
    chunk_id = _as_optional_str(row.get("chunk_id"))
    return (source_type, chunk_id if chunk_id is not None else f"__anon_{source_type}_{id(row)}")


def _make_text_block(text: str) -> TextContent:
    """构造 MCP 文本内容块。"""
    return TextContent(type="text", text=text)


def _make_source_marker(index: int) -> TextContent:
    """构造独立资料单元前的序号标记文本块，例如 ``[资料1]``。"""
    return _make_text_block(f"[资料{index}]")


def _make_image_content(data: bytes | str, mime_type: str) -> ImageContent:
    """构造 MCP ImageContent。

    MCP 的 ImageContent 要求 ``data`` 是纯 base64、MIME 类型单独放在 mimeType
    字段中；``data`` 可以是原始字节或已经 base64 编码的字符串。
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

    return ImageContent(type="image", data=encoded, mimeType=mime_type)


def _clean_table_content(content: Any, chunk_id: str) -> str:
    """去掉 table chunk 内容开头自指的 ``[表: chunk_id]`` 标记。"""
    if not isinstance(content, str):
        return ""
    if chunk_id:
        pattern = re.compile(
            rf"^[ \t]*\[表:\s*{re.escape(chunk_id)}\s*\][ \t]*\r?\n?",
        )
        content = pattern.sub("", content, count=1)
    return content.strip()


def _dedupe_images_by_chunk_id(
    image_results: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """按 chunk_id 去重图片检索结果；同一 chunk_id 保留 score 更高的一条。"""
    by_id: dict[str, dict[str, Any]] = {}
    for result in image_results:
        if not isinstance(result, dict):
            continue
        chunk_id = _row_chunk_id(result)
        if not chunk_id:
            logger.warning("忽略缺少 chunk_id 的图片检索结果: %r", result)
            continue

        existing = by_id.get(chunk_id)
        if existing is None or _to_number(result.get("score")) > _to_number(
            existing.get("score")
        ):
            by_id[chunk_id] = result
    return by_id


# ---------------------------------------------------------------------------
# 三、上下文内容块拼接（MCP tool 返回值）
# ---------------------------------------------------------------------------

async def _build_query_group_blocks(
    main_results: list[dict[str, Any]],
    image_results: list[dict[str, Any]],
    *,
    query: str,
    source_registry: _SourceRegistry,
    warned_missing_images: set[str],
    warned_missing_tables: set[str],
) -> list[TextContent | ImageContent]:
    """为单个 query 分组生成参考资料 content blocks（不包含外层的“问题：...”标题）。"""
    image_by_chunk_id = _dedupe_images_by_chunk_id(image_results)

    # chunk_id -> 单条 table row（每个 table chunk 都是独立来源）
    table_map: dict[str, dict[str, Any]] = {}
    for row in main_results:
        if not isinstance(row, dict):
            continue
        if row.get("chunk_type") != "table":
            continue
        chunk_id = _row_chunk_id(row)
        if chunk_id:
            table_map[chunk_id] = row

    # 记录被 text 占位符引用的 table chunk_id：它们在占位处替换，不单独编号
    referenced_tables: set[str] = set()
    for row in main_results:
        if not isinstance(row, dict) or row.get("chunk_type") == "table":
            continue
        content = row.get("content")
        if isinstance(content, str):
            for match in TABLE_PLACEHOLDER_PATTERN.finditer(content):
                table_chunk_id = match.group(1).strip()
                if table_chunk_id:
                    referenced_tables.add(table_chunk_id)

    content_blocks: list[TextContent | ImageContent] = []
    inserted_images: set[str] = set()
    emitted_tables: set[str] = set()
    has_context = False

    def ensure_context_heading() -> None:
        nonlocal has_context
        if not has_context:
            content_blocks.append(_make_text_block("参考资料："))
            has_context = True

    def append_text_block(text: str) -> None:
        if text and text.strip():
            content_blocks.append(_make_text_block(text))

    async def load_image_for_chunk(
        chunk_id: str,
        image_result: dict[str, Any] | None,
    ) -> ImageContent | None:
        """按顺序尝试检索结果 image_uri、占位符约定路径读取本地图片。"""
        paths: list[Path] = []
        if image_result is not None:
            image_uri = _as_optional_str(image_result.get("image_uri"))
            if image_uri:
                path = _image_path_from_uri(image_uri)
                if path is not None:
                    paths.append(path)
        placeholder_path = _placeholder_image_path(chunk_id)
        if placeholder_path is not None and placeholder_path not in paths:
            paths.append(placeholder_path)

        for path in paths:
            image_content = await _read_local_image(path)
            if image_content is not None:
                return image_content
        return None

    async def append_image_block(
        chunk_id: str,
        image_result: dict[str, Any] | None,
    ) -> bool:
        image_content = await load_image_for_chunk(chunk_id, image_result)
        if image_content is None:
            return False
        content_blocks.append(image_content)
        return True

    for row in main_results:
        if not isinstance(row, dict):
            continue

        # ---------- 独立 table 资料单元 ----------
        if row.get("chunk_type") == "table":
            chunk_id = _row_chunk_id(row)
            if chunk_id and chunk_id in referenced_tables:
                continue

            table_text = _clean_table_content(row.get("content"), chunk_id)
            if not table_text:
                continue

            table_key = ("table", chunk_id or f"__anon_table_{id(row)}")
            if table_key in emitted_tables:
                continue
            emitted_tables.add(table_key)

            ensure_context_heading()
            metadata = _build_table_source_metadata(row)
            index = source_registry.register(table_key, metadata, query)
            content_blocks.append(_make_source_marker(index))
            append_text_block(table_text)
            continue

        # ---------- text chunk ----------
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        ensure_context_heading()
        text_key = _source_key("text", row)
        metadata = _build_text_source_metadata(row)
        index = source_registry.register(text_key, metadata, query)
        content_blocks.append(_make_source_marker(index))

        def replace_table(match: re.Match[str]) -> str:
            table_chunk_id = match.group(1).strip()
            table_row = table_map.get(table_chunk_id)
            if table_row is not None:
                table_text = _clean_table_content(
                    table_row.get("content"), table_chunk_id
                )
                if table_text:
                    return table_text
            if table_chunk_id not in warned_missing_tables:
                warned_missing_tables.add(table_chunk_id)
                logger.warning(
                    "遇到 [表: %s] 但没有可用的 table chunk，保留占位符原样",
                    table_chunk_id,
                )
            return match.group(0)

        # 先替换表格占位符；替换进去的 table 文本属于当前 text 来源，
        # 不再递归做图片占位符解析。
        text_after_table = TABLE_PLACEHOLDER_PATTERN.sub(replace_table, content)

        # 按 [图: chunk_id] 切分成文本块 + 图片块
        cursor = 0
        text_buffer: list[str] = []

        def flush_text_buffer() -> None:
            if text_buffer:
                append_text_block("".join(text_buffer))
                text_buffer.clear()

        for match in IMAGE_PLACEHOLDER_PATTERN.finditer(text_after_table):
            text_buffer.append(text_after_table[cursor : match.start()])
            image_chunk_id = match.group(1).strip()
            image_result = image_by_chunk_id.get(image_chunk_id)

            flush_text_buffer()
            if await append_image_block(image_chunk_id, image_result):
                inserted_images.add(image_chunk_id)
            else:
                if image_chunk_id not in warned_missing_images:
                    warned_missing_images.add(image_chunk_id)
                    logger.warning(
                        "图片占位符 [图: %s] 未能加载本地图片，保留占位符文本",
                        image_chunk_id,
                    )
                text_buffer.append(match.group(0))

            cursor = match.end()

        text_buffer.append(text_after_table[cursor:])
        flush_text_buffer()

    # ---------- 追加未被占位符引用的图片检索结果 ----------
    unreferenced_images = [
        (chunk_id, result)
        for chunk_id, result in image_by_chunk_id.items()
        if chunk_id not in inserted_images
    ]
    unreferenced_images.sort(
        key=lambda item: _to_number(item[1].get("score")),
        reverse=True,
    )

    if unreferenced_images:
        content_blocks.append(_make_text_block("相关图片："))
        for chunk_id, image_result in unreferenced_images:
            image_content = await load_image_for_chunk(chunk_id, image_result)
            if image_content is None:
                append_text_block(f"[图片 {chunk_id} 未能生成可用的图片内容]")
                continue

            image_key = _source_key("image", image_result)
            metadata = _build_image_source_metadata(image_result)
            index = source_registry.register(image_key, metadata, query)
            content_blocks.append(_make_source_marker(index))
            # caption 只用于辅助检索，不加入给 LLM 的参考资料文本；只附加原始图片。
            content_blocks.append(image_content)

    return content_blocks


async def build_mcp_tool_result(
    main_groups: list[dict[str, Any]],
    image_groups: list[dict[str, Any]] | None = None,
) -> CallToolResult:
    """把多 query 的主检索结果与可选图片检索结果拼成 MCP tool 结果。

    多 query 之间完全隔离：每个 query 独立分段、独立做表格/图片占位符替换，
    不同 query 召回到相同内容时会在各自分组中保留重复。

    返回 ``CallToolResult``：
    - ``content``：``list[TextContent | ImageContent]``。独立的 text chunk、
      独立 table、独立 image 前都会插入单独的 ``TextContent`` 序号标记，如
      ``[资料1]``；嵌入在 text 里的 table/image 只作为该 text 内容的一部分，
      不额外编号；
    - ``structuredContent``：``{"sources": {"1": {...}, "2": {...}}}``。
      每个条目对应一个全局唯一序号，包含来源类型、关联 queries、chunk_id、
      文件、标题路径、页码、score、rrf_score、各路 score/rank、
      原文 content / caption 等元数据；同一来源在多个 query 中重复出现时复用
      同一个序号，sources 只保留一份（分数取最大值，排名取最小值）。

    参数：
    - main_groups: 主 collection 多 query 检索结果，形态为
      ``[{"query": 问题, "results": [main hit, ...]}, ...]``；建议先经过
      ``complete_grouped_main_results_with_tables`` 补齐缺失表格。
    - image_groups: image collection 多 query 检索结果，形态同上；每个分组
      的 ``query`` 必须与 ``main_groups`` 对应位置一致。传 None 或空列表表示
      所有 query 组都没有图片检索结果。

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
        image_results_per_group = [results for _, results in image_normalized]

    warned_missing_images: set[str] = set()
    warned_missing_tables: set[str] = set()

    # 所有 query 分组共享同一个来源登记器，实现全局连续编号与跨 query 复用
    source_registry = _SourceRegistry()

    content_blocks: list[TextContent | ImageContent] = []
    for (query, main_results), image_results in zip(
        main_normalized, image_results_per_group
    ):
        content_blocks.append(_make_text_block(f"问题：{query}"))
        content_blocks.extend(
            await _build_query_group_blocks(
                main_results,
                image_results,
                query=query,
                source_registry=source_registry,
                warned_missing_images=warned_missing_images,
                warned_missing_tables=warned_missing_tables,
            )
        )

    return CallToolResult(
        content=content_blocks,
        structuredContent=source_registry.to_structured_content(),
        isError=False,
    )
