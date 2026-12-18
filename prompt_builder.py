"""
Prompt 拼接工具：把主 collection / image collection 的检索结果组装成
LangChain message list。

这个模块位于 Milvus 存储层之外，不直接访问数据库、不调用任何模型，只做纯数据
处理，职责有两块：

1. ``complete_main_results_with_tables``：
   检索阶段补查表格。主 collection 的 text chunk 内容里可能出现
   ``[表: table_id]`` 占位符；如果对应的 table chunk 不在本次主检索结果里，
   调用传入的 ``table_fetcher``（通常就是 ``MilvusOperator.get_tables_by_ids``）
   把缺失的 table 行补进结果集。

2. ``build_prompt_messages``：
   - 对 image collection 的检索结果按 score 阈值过滤、按 image_id 去重；
   - 把主结果 text 中的 ``[表: table_id]`` 替换为对应 table chunk 的内容；
   - 把主结果 text 中的 ``[图: image_id]`` 替换为 LangChain 多模态内容块：
     * 优先从过滤后的高分图片结果中按 image_id 匹配（匹配到的图片不再追加到末尾）；
     * 高分结果里没有该 image_id 时，从 ``image_asset_dir`` 本地目录按
       ``{image_id}.png`` / .jpg / .jpeg / .webp 查找，读成 base64 data URI 插入；
     * 本地也找不到时保留原占位符文本并告警；
   - 把未被占位符引用但 score 达标的高分图片追加到上下文末尾；
   - 最终返回 ``list[BaseMessage]``（SystemMessage + HumanMessage）。

关于 LangChain 多模态 message：
LLM 接收图片时，消息的 content 可以是一个“内容块列表”，例如：

    [
        {"type": "text", "text": "用户问题：……"},
        {"type": "text", "text": "参考资料：……"},
        {"type": "image_url", "image_url": {"url": "assets/images/xxx.png"}},
    ]

文本块和图片块按顺序排列，图片就能“穿插”在文本中间。不同模型服务商接受的
图片 URL 形式不同（本地路径、HTTP URL、base64 data URI 等），因此本模块提供
``image_url_builder`` 回调，让调用方自行决定如何把 image 结果转换成 url。
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import re
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

# 占位符正则：
# 例如 "[表: table_p03_01]" -> group(1) = "table_p03_01"
#      "[图: image_p04_01]" -> group(1) = "image_p04_01"
# 允许冒号后/右括号前有空格，取 group(1).strip() 得到 ID。
TABLE_PLACEHOLDER_PATTERN = re.compile(r"\[表:\s*([^\]]+?)\s*\]")
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[图:\s*([^\]]+?)\s*\]")

# 默认系统提示词；调用方可以通过 system_prompt 参数覆盖。
DEFAULT_SYSTEM_PROMPT = (
    "你是一个严谨的文档问答助手。请优先依据提供的参考资料回答用户问题，"
    "并在回答中尽量注明参考的页码或章节。若某些图片或表格占位符未能解析，"
    "请根据已有文字信息作答，必要时说明信息缺失，不要编造不存在的内容。"
)

# 本地回退查找图片时依次尝试的扩展名
LOCAL_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


# ---------------------------------------------------------------------------
# 一、检索阶段：补查表格
# ---------------------------------------------------------------------------

def complete_main_results_with_tables(
    main_results: list[dict[str, Any]],
    table_fetcher: Callable[[list[str]], list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """扫描主检索结果中的 ``[表: table_id]`` 占位符，补查缺失的 table chunk。

    参数：
    - main_results: 主 collection 的检索结果列表（dict 列表）。
      本函数不修改传入的 list 和其中的 dict。
    - table_fetcher: 接收缺失的 table_id 列表、返回 table 行列表的回调；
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
    fetched_rows = table_fetcher(missing_table_ids) or []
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


def _default_image_url(image_result: dict[str, Any]) -> str:
    """默认图片 URL 构造：直接返回 image 结果里的 image_uri。"""
    return str(image_result.get("image_uri") or "")


def _load_local_image_data_uri(
    image_asset_dir: Path,
    image_id: str,
) -> str | None:
    """在本地图片目录中按 image_id 查找图片并转成 base64 data URI。

    依次尝试 ``.png`` / ``.jpg`` / ``.jpeg`` / ``.webp``。
    找不到、image_id 含路径分隔符或读取失败时返回 None。
    """
    # 防止占位符里的 id 带路径分隔符导致越出图片目录
    if not image_id or Path(image_id).name != image_id:
        logger.warning("图片 image_id 不合法，跳过本地查找: %r", image_id)
        return None

    for extension in LOCAL_IMAGE_EXTENSIONS:
        image_path = image_asset_dir / f"{image_id}{extension}"
        if not image_path.is_file():
            continue
        try:
            data = image_path.read_bytes()
        except OSError as exc:
            logger.warning("读取本地图片失败 %s: %s", image_path, exc)
            return None
        mime_type = (
            mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
        )
        encoded = base64.b64encode(data).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    return None


def build_local_image_url_builder(
    base_dir: str | Path,
    *,
    as_data_uri: bool = True,
) -> Callable[[dict[str, Any]], str]:
    """构造一个从本地目录读取图片的 ``image_url_builder``。

    使用场景：image collection 中存的 ``image_uri`` 是相对路径
    （例如 ``assets/images/image_p04_01.png``，相对于 ``rag_output``）。
    多数 LLM API 不能直接访问本地相对路径，因此这里把图片文件读成 base64
    data URI，作为 ``image_url`` 内容块的 url 传给 LLM。

    参数：
    - base_dir: 本地图片根目录，例如 ``pdf-rag-chunker/rag_output``；
      如果 ``image_uri`` 本身是绝对路径则直接使用该路径。
    - as_data_uri: True 返回 ``data:image/png;base64,...``；False 返回解析后的
      绝对路径字符串。

    返回：接收一条图片检索结果、返回 url 字符串的回调；文件不存在或读取失败时
    记录 warning 并返回空字符串（``build_prompt_messages`` 会保留占位符）。
    """
    root = Path(base_dir).resolve()

    def builder(image_result: dict[str, Any]) -> str:
        image_uri = str(image_result.get("image_uri") or "").strip()
        if not image_uri:
            return ""

        # 已经是网络 URL / data URI 时直接透传
        if image_uri.startswith(("http://", "https://", "data:")):
            return image_uri

        image_path = Path(image_uri)
        if not image_path.is_absolute():
            image_path = root / image_path
        image_path = image_path.resolve()

        if not image_path.is_file():
            logger.warning("本地图片文件不存在，无法加载: %s", image_path)
            return ""

        if not as_data_uri:
            return str(image_path)

        try:
            data = image_path.read_bytes()
        except OSError as exc:
            logger.warning("读取本地图片失败 %s: %s", image_path, exc)
            return ""

        mime_type = mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
        encoded = base64.b64encode(data).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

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


def _make_text_block(text: str) -> dict[str, str]:
    """构造 LangChain 文本内容块。"""
    return {"type": "text", "text": text}


def _make_image_block(url: str) -> dict[str, Any]:
    """构造 LangChain 图片内容块（OpenAI-style image_url 块）。

    说明：LangChain 的 HumanMessage(content=[...]) 支持这种 content block 列表；
    具体 URL 能否被接受取决于使用的 LLM 服务商，因此 url 由 image_url_builder 决定。
    """
    return {"type": "image_url", "image_url": {"url": url}}


# ---------------------------------------------------------------------------
# 三、Prompt / Message 拼接
# ---------------------------------------------------------------------------

def build_prompt_messages(
    query: str,
    main_results: list[dict[str, Any]],
    image_results: list[dict[str, Any]],
    *,
    image_score_threshold: float | None = None,
    score_key: str = "score",
    system_prompt: str | None = None,
    image_url_builder: Callable[[dict[str, Any]], str] | None = None,
    image_asset_dir: str | Path | None = None,
) -> list[BaseMessage]:
    """把主 collection 与 image collection 的检索结果拼成 LangChain messages。

    参数：
    - query: 用户问题文本。
    - main_results: 主 collection 检索结果（text / table chunk 的 dict 列表）。
      建议先经过 ``complete_main_results_with_tables`` 补齐缺失表格。
    - image_results: image collection 检索结果（dict 列表，至少包含 image_id、
      image_uri、caption、score 等字段）。
    - image_score_threshold: 图片 score 阈值；只有 ``image_result[score_key] >=
      image_score_threshold`` 的图片才会用于占位符替换或追加到 prompt。
      传 None 表示不过滤。
    - score_key: 图片结果中用作 score 比较的字段名，默认 ``"score"``。
    - system_prompt: 自定义系统提示词；不传使用 ``DEFAULT_SYSTEM_PROMPT``。
    - image_url_builder: 自定义图片 URL 构造函数，输入一条图片结果，返回字符串 url
      （例如用 ``build_local_image_url_builder(rag_output_dir)`` 把本地相对路径转成
      base64 data URI）。默认直接返回 ``image_uri``。只用于高分图片结果的图片块。
    - image_asset_dir: 本地图片目录（例如 ``rag_output/assets/images``）。
      当 text 中的 ``[图: image_id]`` 在高分图片结果里找不到对应 image_id 时，
      会在这个目录按 ``{image_id}.png/.jpg/.jpeg/.webp`` 查找并转成 base64
      data URI 插入；目录中也没有时保留原占位符并告警。传 None 表示不做本地回退。

    处理步骤：
    1. 过滤并把 image_results 按 image_id 去重（保留最高分）；
    2. 从 main_results 中收集 table 内容，按 table_id 建索引；
    3. 遍历 main_results：
       - table chunk：如果它的 table_id 被某个 text 结果中的 ``[表: ...]`` 引用，
         则跳过独立输出（会在占位处替换出现）；否则单独输出其内容；
       - text chunk：先把 ``[表: table_id]`` 替换成 table 内容（找不到则保留占位符
         并打 warning）；再把 ``[图: image_id]`` 按位置拆成文本块/图片块：
         * 优先匹配过滤后的高分图片结果，匹配到就插入对应图片块，且该图片不再追加到末尾；
         * 高分结果中没有该 id 时，尝试从 image_asset_dir 本地目录加载图片并转成
           base64 data URI 插入；
         * 本地也找不到时保留原占位符文本并告警；
    4. 过滤后仍未被任何占位符引用的高分图片，按 score 从高到低追加到末尾；
    5. 返回 ``[SystemMessage, HumanMessage]``：
       SystemMessage 放系统指令；
       HumanMessage.content 是 content block 列表：用户问题 + 参考资料文本块 +
       穿插/追加的图片块。

    注意：本函数不调用 Milvus、不编码、不出网；所有数据都来自传入的检索结果与本地图片文件。
    """
    # ---------- 1) 图片结果过滤与去重 ----------
    image_by_id = _filter_and_dedupe_images(
        image_results,
        image_score_threshold=image_score_threshold,
        score_key=score_key,
    )

    # 本地回退目录；同一 image_id 在多个占位符出现时缓存读取结果，避免重复读文件
    asset_dir = Path(image_asset_dir).resolve() if image_asset_dir is not None else None
    local_image_cache: dict[str, str | None] = {}

    # ---------- 2) 收集表格并拼接 table 文本 ----------
    table_map = _build_table_map(main_results)
    table_texts = _build_table_texts(table_map)

    # 先扫描所有非 table 结果，记录哪些 table_id 被 text 中的占位符引用。
    # 被引用的 table chunk 内容会在占位符位置替换出现，不需要作为独立结果重复输出。
    referenced_table_ids: set[str] = set()
    for row in main_results:
        if not isinstance(row, dict) or row.get("chunk_type") == "table":
            continue
        content = row.get("content")
        if isinstance(content, str):
            for match in TABLE_PLACEHOLDER_PATTERN.finditer(content):
                referenced_table_ids.add(match.group(1).strip())

    # ---------- 3) 开始构造 HumanMessage 的内容块 ----------
    content_blocks: list[dict[str, Any]] = []

    # 用户问题放在最前面
    content_blocks.append(_make_text_block(f"用户问题：{query}"))

    # 记录已经通过占位符插入过的图片 ID（避免后面重复追加）
    inserted_image_ids: set[str] = set()
    warned_missing_images: set[str] = set()
    warned_missing_tables: set[str] = set()

    # 记录是否已经开始输出参考资料（用于加一个简单的段落标题）
    has_context = False

    def append_text_block(text: str) -> None:
        """追加一个非空文本块。"""
        if text and text.strip():
            content_blocks.append(_make_text_block(text))

    def append_image_block(
        image_result: dict[str, Any],
        image_id: str,
        url_builder: Callable[[dict[str, Any]], str],
    ) -> bool:
        """按构造器把一条图片结果变成 image_url 块并追加；url 为空时返回 False。"""
        url = url_builder(image_result)
        if not url:
            logger.warning("图片 %s 的 image_url_builder 返回空字符串，跳过图片块", image_id)
            return False
        content_blocks.append(_make_image_block(str(url)))
        return True

    for row in main_results:
        if not isinstance(row, dict):
            continue

        is_table = row.get("chunk_type") == "table" or bool(row.get("table_id"))

        # ---------- 3a) table chunk 作为独立结果 ----------
        if is_table:
            table_id = row.get("table_id")
            # 如果这个 table 被某个 text 占位符引用，则在占位处替换，避免重复
            if table_id and str(table_id) in referenced_table_ids:
                continue
            table_text = _clean_table_content(row.get("content") or "", str(table_id or ""))
            if table_text:
                if not has_context:
                    content_blocks.append(_make_text_block("参考资料："))
                    has_context = True
                append_text_block(table_text)
            continue

        # ---------- 3b) text chunk：替换 table 占位符 ----------
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        if not has_context:
            content_blocks.append(_make_text_block("参考资料："))
            has_context = True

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

        # 先完成表格占位符替换；替换进去的 table 文本不再递归做图片占位符解析
        # （table 内容中通常没有图片占位符；为了避免误伤，下面只扫描原 text 内容中的图片）
        # 为了不把替换进来的 table 文本误当成原文本的图片占位符，这里先按原始文本
        # 扫描图片占位符，再对文本片段做表格替换——不过表格占位符可能跨段。
        # 更直接的做法：先替换表格，然后只把结果中属于 table 的文本块当普通文本；
        # 这里采用“先替换 table，再切分图片占位符”，因为 table 内容里不含 [图: ...]。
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
                local_url: str | None = None
                if asset_dir is not None:
                    if image_id in local_image_cache:
                        local_url = local_image_cache[image_id]
                    else:
                        local_url = _load_local_image_data_uri(asset_dir, image_id)
                        local_image_cache[image_id] = local_url

                if local_url:
                    # 找到本地图片：和命中高分图片一样，在占位符位置插入图片块
                    flush_text_buffer()
                    content_blocks.append(_make_image_block(local_url))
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
                # 匹配到高分图片：先冲出前面的文本，再插入图片块
                flush_text_buffer()
                url_builder = image_url_builder or _default_image_url
                if append_image_block(image_result, image_id, url_builder):
                    inserted_image_ids.add(image_id)
                else:
                    # 图片 URL 构造失败时保留占位符文本，不静默丢失
                    text_buffer.append(match.group(0))

            cursor = match.end()

        # 把最后一个图片占位符之后的文本加入缓冲区并输出
        text_buffer.append(text_after_table[cursor:])
        flush_text_buffer()

        # 记录被替换过的 table（后面可扩展日志/调试；目前仅用于标记）

    # ---------- 4) 追加未被占位符引用的高分图片 ----------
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
        url_builder = image_url_builder or _default_image_url
        for image_id, image_result in unreferenced_images:
            caption = str(image_result.get("caption") or "").strip()
            # 有 caption 时用文本块补充说明（便于不支持图片的模型/调试时阅读）
            if caption:
                append_text_block(f"图片 {image_id}：{caption}")
            if not append_image_block(image_result, image_id, url_builder):
                # 图片块构造失败，至少保留图片 ID 文本，避免内容丢失
                append_text_block(f"[图片 {image_id} 未能生成可用的图片 URL]")

    # ---------- 5) 组装 LangChain messages ----------
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt or DEFAULT_SYSTEM_PROMPT),
        HumanMessage(content=content_blocks),
    ]
    return messages
