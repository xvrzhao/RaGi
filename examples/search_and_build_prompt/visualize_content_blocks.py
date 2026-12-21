"""把 MCP tool 返回结果渲染成可在浏览器中查看的 HTML 页面。

用途：调试 RAG 的上下文拼接结果，直观查看：
- CallToolResult.content 中每个 MCP 内容块（TextContent / ImageContent）的顺序与类型；
- 资料序号标记 [资料N] 和文本块中的 [图: ...] / [表: ...] 占位符替换情况；
- ImageContent 的纯 base64 数据能否还原为图片并正常显示；
- structuredContent.sources 中每个序号对应的来源元数据。

本模块只做展示，不调用模型、不访问 Milvus。
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Sequence

PLACEHOLDER_PATTERN = re.compile(r"(\[(?:图|表):[^\]]+\])")


def _get_field(block: Any, name: str, default: Any = None) -> Any:
    """同时兼容 MCP 类型对象（TextContent/ImageContent）和 dict。"""
    if isinstance(block, dict):
        return block.get(name, default)
    return getattr(block, name, default)


def _block_to_dict(block: Any) -> Any:
    """把 MCP 类型对象转成可 JSON 序列化的字典，便于展示未知块类型。"""
    if isinstance(block, dict):
        return block
    model_dump = getattr(block, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="json", by_alias=True, exclude_none=True)
        except TypeError:
            return model_dump()
    return block


def _highlight_placeholders(text: str) -> str:
    """转义 HTML 后高亮 [图: ...] / [表: ...] 占位符。"""
    escaped = html.escape(text)
    return PLACEHOLDER_PATTERN.sub(
        r'<span class="placeholder">\1</span>',
        escaped,
    )


def _render_image_block(data: str, mime_type: str) -> str:
    """渲染 MCP ImageContent：把 base64 还原成 data URI 供浏览器显示。"""
    if not data:
        return (
            '<div class="image-block missing">'
            '<div class="meta">ImageContent 缺少 data 字段</div>'
            "</div>"
        )

    if data.startswith("data:"):
        # 正常 MCP ImageContent 不会带 data: 前缀；如果出现，按原样展示并提示
        src = data
        meta = f"MIME：{html.escape(mime_type or '未知')}（data 含 data: 前缀，不符合规范）"
    else:
        mime_type = mime_type or "application/octet-stream"
        src = f"data:{mime_type};base64,{data}"
        meta = f"MIME：{html.escape(mime_type)} · base64 长度：{len(data)}"

    return (
        '<div class="image-block">'
        f'<img src="{html.escape(src, quote=True)}" alt="MCP image block" loading="lazy" />'
        f'<div class="meta">{meta}</div>'
        "</div>"
    )


def _render_block(block: Any, index: int) -> str:
    """渲染单个 MCP content block。"""
    block_type = str(_get_field(block, "type", "unknown"))
    header = (
        '<div class="block-header">'
        f'<span class="type">{html.escape(block_type)}</span>'
        f'<span class="index">block #{index}</span>'
        "</div>"
    )

    if block_type == "text":
        text = str(_get_field(block, "text", "") or "")
        return (
            '<div class="block text-block">'
            f"{header}"
            f'<div class="text">{_highlight_placeholders(text)}</div>'
            "</div>"
        )

    if block_type == "image":
        data = str(_get_field(block, "data", "") or "")
        # mcp 不同版本字段名可能是 mimeType 或 mime_type，两种都兼容
        mime_type = str(
            _get_field(block, "mimeType")
            or _get_field(block, "mime_type")
            or ""
        )
        return (
            '<div class="block">'
            f"{header}{_render_image_block(data, mime_type)}"
            "</div>"
        )

    payload = html.escape(
        json.dumps(_block_to_dict(block), ensure_ascii=False, indent=2, default=str)
    )
    return f'<div class="block">{header}<pre>{payload}</pre></div>'


def _extract_mcp_result(result: Any) -> tuple[list[Any], Any | None]:
    """从 CallToolResult / dict / content block 列表中提取 content 和 structuredContent。"""
    if isinstance(result, dict) and "content" in result:
        structured = result.get("structuredContent")
        if structured is None:
            structured = result.get("structured_content")
        return list(result.get("content") or []), structured

    if not isinstance(result, (str, bytes, list, tuple)) and hasattr(result, "content"):
        structured = getattr(result, "structured_content", None)
        if structured is None:
            structured = getattr(result, "structuredContent", None)
        return list(getattr(result, "content", None) or []), structured

    return list(result), None


def _render_structured_content(structured_content: Any) -> str:
    """渲染 structuredContent（重点是 sources 序号与元数据映射）。"""
    if structured_content is None:
        return ""

    payload = html.escape(
        json.dumps(
            _block_to_dict(structured_content),
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    return (
        '<section class="structured-section">'
        '<div class="block-header">'
        '<span class="type">structuredContent</span>'
        "</div>"
        f"<pre>{payload}</pre>"
        "</section>"
    )


def content_blocks_to_html(
    content_blocks: Sequence[Any],
    *,
    title: str = "MCP Content Blocks 可视化",
    structured_content: Any = None,
) -> str:
    """把 MCP content block 列表渲染为完整 HTML 字符串。"""
    blocks = list(content_blocks)
    text_blocks = 0
    image_blocks = 0
    placeholder_count = 0

    for block in blocks:
        block_type = _get_field(block, "type")
        if block_type == "text":
            text_blocks += 1
            text = str(_get_field(block, "text", "") or "")
            placeholder_count += len(PLACEHOLDER_PATTERN.findall(text))
        elif block_type == "image":
            image_blocks += 1

    cards = "\n".join(
        _render_block(block, i) for i, block in enumerate(blocks, start=1)
    )
    structured_html = _render_structured_content(structured_content)
    if structured_content is not None:
        sources = (
            structured_content.get("sources")
            if isinstance(structured_content, dict)
            else None
        )
        source_count = len(sources) if isinstance(sources, dict) else 0
        source_summary = f"<span>sources: {source_count}</span>"
    else:
        source_summary = ""

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #f5f7fb;
    --card: #ffffff;
    --text: #1f2937;
    --muted: #6b7280;
    --border: #e5e7eb;
    --placeholder-bg: #fef3c7;
    --placeholder-text: #92400e;
    --code-bg: #f3f4f6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 16px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
      "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    line-height: 1.65;
  }}
  .page {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 8px; }}
  .summary {{
    display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 20px;
    color: var(--muted); font-size: 13px;
  }}
  .summary span {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 999px; padding: 3px 10px;
  }}
  .block {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; margin: 0 0 14px; padding: 14px;
    box-shadow: 0 1px 2px rgba(0,0,0,.04);
  }}
  .block-header {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 8px; font-size: 11px; color: var(--muted);
  }}
  .type {{
    background: var(--code-bg); border-radius: 4px; padding: 1px 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .text {{ white-space: pre-wrap; word-break: break-word; }}
  .text-block .text {{
    border-left: 3px solid var(--border); padding-left: 10px;
  }}
  .placeholder {{
    background: var(--placeholder-bg); color: var(--placeholder-text);
    border-radius: 4px; padding: 0 3px; font-weight: 600;
  }}
  .image-block {{ border: 1px dashed var(--border); border-radius: 8px; padding: 10px; }}
  .image-block.missing {{ background: #fff7ed; }}
  .image-block img {{
    display: block; max-width: 100%; height: auto;
    border-radius: 6px; background: #fafafa;
  }}
  .image-block .meta {{ margin-top: 6px; word-break: break-all; font-size: 12px; color: var(--muted); }}
  code {{
    background: var(--code-bg); padding: 1px 4px; border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
  }}
  pre {{
    margin: 0; background: var(--code-bg); padding: 10px;
    border-radius: 6px; overflow: auto; font-size: 12px;
  }}
  .structured-section {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; margin: 0 0 18px; padding: 14px;
    box-shadow: 0 1px 2px rgba(0,0,0,.04);
  }}
  .structured-section pre {{ max-height: 520px; overflow: auto; }}
</style>
</head>
<body>
<div class="page">
  <h1>{html.escape(title)}</h1>
  <div class="summary">
    <span>content blocks: {len(blocks)}</span>
    <span>text blocks: {text_blocks}</span>
    <span>image blocks: {image_blocks}</span>
    {source_summary}
    <span>未替换占位符: {placeholder_count}</span>
  </div>
  {structured_html}
  {cards}
</div>
</body>
</html>
"""


def mcp_result_to_html(
    result: Any,
    *,
    title: str = "MCP Tool Result 可视化",
) -> str:
    """把 CallToolResult（或等价 dict / content block 列表）渲染为 HTML。"""
    content_blocks, structured_content = _extract_mcp_result(result)
    return content_blocks_to_html(
        content_blocks,
        title=title,
        structured_content=structured_content,
    )


def save_mcp_result_html(
    result: Any,
    output_path: str | Path = "mcp_result_preview.html",
    *,
    title: str = "MCP Tool Result 可视化",
) -> Path:
    """把 MCP tool 结果渲染为 HTML 文件并返回输出路径。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(mcp_result_to_html(result, title=title), encoding="utf-8")
    return path


__all__ = [
    "content_blocks_to_html",
    "mcp_result_to_html",
    "save_mcp_result_html",
]
