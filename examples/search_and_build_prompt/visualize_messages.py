"""把 LangChain message list 渲染成可在浏览器中查看的 HTML 页面。

用途：调试 RAG 的 prompt 拼接结果，直观查看：
- 每条 message 的角色（system / human / ai 等）；
- HumanMessage.content 中每个内容块（文本块 / image_url 图片块）的顺序与内容；
- 文本块中的 [图: ...] / [表: ...] 占位符是否被替换；
- 图片块是否成功加载（data URI 会直接显示图片，否则显示 URL/路径）。

本模块只做展示，不调用模型、不访问 Milvus。
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage

PLACEHOLDER_PATTERN = re.compile(r"(\[(?:图|表):[^\]]+\])")


def _message_role(message: BaseMessage) -> str:
    """取 message 的角色名（如 system / human / ai）。"""
    role = getattr(message, "type", None)
    if role:
        return str(role)
    return message.__class__.__name__.lower()


def _highlight_placeholders(text: str) -> str:
    """转义 HTML 后高亮 [图: ...] / [表: ...] 占位符。"""
    escaped = html.escape(text)
    return PLACEHOLDER_PATTERN.sub(
        r'<span class="placeholder">\1</span>',
        escaped,
    )


def _render_image_block(url: str) -> str:
    """渲染 image_url 内容块：data URI / http(s) URL 尝试直接显示图片。"""
    safe_url = html.escape(url, quote=True)
    display_url = url if len(url) <= 180 else url[:180] + "... (已截断)"
    safe_display = html.escape(display_url)
    is_remote = url.startswith(("http://", "https://", "data:image/"))

    if is_remote:
        return (
            '<div class="image-block">'
            f'<img src="{safe_url}" alt="image block" loading="lazy" />'
            f'<div class="meta">图片 URL：<code>{safe_display}</code></div>'
            "</div>"
        )

    return (
        '<div class="image-block missing">'
        f'<div class="meta">image_url（非 data/http URL，浏览器可能无法加载）：'
        f"<code>{safe_display}</code></div>"
        "</div>"
    )


def _render_content_block(block: Any, index: int) -> str:
    """渲染单个 content block。"""
    if not isinstance(block, dict):
        return (
            '<div class="block">'
            f'<div class="block-header"><span class="type">block #{index}</span></div>'
            f"<pre>{_highlight_placeholders(str(block))}</pre>"
            "</div>"
        )

    block_type = block.get("type", "unknown")
    header = (
        '<div class="block-header">'
        f'<span class="type">{html.escape(str(block_type))}</span>'
        f'<span class="index">block #{index}</span>'
        "</div>"
    )

    if block_type == "text":
        text = str(block.get("text") or "")
        return (
            '<div class="block text-block">'
            f"{header}"
            f'<div class="text">{_highlight_placeholders(text)}</div>'
            "</div>"
        )

    if block_type == "image_url":
        image_url = block.get("image_url")
        if isinstance(image_url, dict):
            url = str(image_url.get("url") or "")
        else:
            url = str(image_url or "")
        return f'<div class="block">{header}{_render_image_block(url)}</div>'

    payload = html.escape(json.dumps(block, ensure_ascii=False, indent=2))
    return f'<div class="block">{header}<pre>{payload}</pre></div>'


def _render_message(message: BaseMessage, index: int) -> str:
    """渲染单条 message。"""
    role = _message_role(message)
    content = message.content
    if isinstance(content, str):
        body = f'<div class="text">{_highlight_placeholders(content)}</div>'
        block_count = 1
    elif isinstance(content, list):
        body = "".join(
            _render_content_block(block, i)
            for i, block in enumerate(content, start=1)
        )
        block_count = len(content)
    else:
        body = f"<pre>{html.escape(str(content))}</pre>"
        block_count = 1

    return (
        f'<section class="message role-{html.escape(role)}">'
        '<div class="message-header">'
        f'<span class="role">{html.escape(role.upper())}</span>'
        f'<span class="meta">message #{index} · {block_count} 个内容块</span>'
        "</div>"
        f'<div class="message-body">{body}</div>'
        "</section>"
    )


def messages_to_html(
    messages: list[BaseMessage],
    *,
    title: str = "Messages 可视化",
) -> str:
    """把 message list 渲染为完整 HTML 字符串。"""
    total_blocks = 0
    image_blocks = 0
    placeholder_count = 0

    for message in messages:
        content = message.content
        if isinstance(content, list):
            total_blocks += len(content)
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "image_url":
                        image_blocks += 1
                    elif block.get("type") == "text":
                        placeholder_count += len(
                            PLACEHOLDER_PATTERN.findall(str(block.get("text") or ""))
                        )
        else:
            total_blocks += 1
            placeholder_count += len(PLACEHOLDER_PATTERN.findall(str(content)))

    cards = "\n".join(
        _render_message(message, i) for i, message in enumerate(messages, start=1)
    )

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
    --system: #0f766e;
    --human: #1d4ed8;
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
  .message {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; margin: 0 0 18px; overflow: hidden;
    box-shadow: 0 1px 2px rgba(0,0,0,.04);
  }}
  .message-header {{
    display: flex; align-items: center; gap: 10px;
    padding: 10px 14px; border-bottom: 1px solid var(--border);
    background: #fafafa;
  }}
  .role {{
    font-weight: 700; font-size: 12px; letter-spacing: .04em;
    padding: 2px 8px; border-radius: 6px; color: #fff;
  }}
  .role-system .role {{ background: var(--system); }}
  .role-human .role {{ background: var(--human); }}
  .role-ai .role {{ background: #7c3aed; }}
  .meta {{ color: var(--muted); font-size: 12px; }}
  .message-body {{ padding: 14px; }}
  .text {{ white-space: pre-wrap; word-break: break-word; }}
  .block {{ margin: 0 0 12px; }}
  .block:last-child {{ margin-bottom: 0; }}
  .block-header {{
    display: flex; justify-content: space-between; margin-bottom: 4px;
    font-size: 11px; color: var(--muted);
  }}
  .type {{
    background: var(--code-bg); border-radius: 4px; padding: 1px 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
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
  .image-block .meta {{ margin-top: 6px; word-break: break-all; }}
  code {{
    background: var(--code-bg); padding: 1px 4px; border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
  }}
  pre {{
    margin: 0; background: var(--code-bg); padding: 10px;
    border-radius: 6px; overflow: auto; font-size: 12px;
  }}
</style>
</head>
<body>
<div class="page">
  <h1>{html.escape(title)}</h1>
  <div class="summary">
    <span>messages: {len(messages)}</span>
    <span>content blocks: {total_blocks}</span>
    <span>image blocks: {image_blocks}</span>
    <span>未替换占位符: {placeholder_count}</span>
  </div>
  {cards}
</div>
</body>
</html>
"""


def save_messages_html(
    messages: list[BaseMessage],
    output_path: str | Path = "messages_preview.html",
    *,
    title: str = "Messages 可视化",
) -> Path:
    """把 messages 渲染为 HTML 文件并返回输出路径。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(messages_to_html(messages, title=title), encoding="utf-8")
    return path


__all__ = ["messages_to_html", "save_messages_html"]
