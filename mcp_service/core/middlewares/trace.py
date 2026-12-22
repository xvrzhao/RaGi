"""trace 标记与工具调用日志中间件。

两层协作：
1. ``TraceMiddleware``：纯 ASGI HTTP 中间件，从 ``X-Trace-Id`` 请求头读取或生成
   trace id，写入 ContextVar，并把同一个值回写到 HTTP 响应头；
2. ``TraceLoggingMiddleware``：FastMCP MCP 层中间件，为每条 MCP 消息 / tool 调用
   确保 ContextVar 中有正确的 trace id，并记录 tool 名称、query 数量、耗时与结果。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Awaitable, Callable
from uuid import uuid4

from fastmcp.server.dependencies import get_http_headers
from fastmcp.server.middleware import Middleware, MiddlewareContext
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from mcp_service.core import ctx

logger = logging.getLogger(__name__)

TRACE_ID_HEADER = "X-Trace-Id"


def _resolve_trace_id() -> str:
    """优先取 HTTP 请求头，其次取已有 ContextVar，最后生成新的 uuid4。"""
    headers = get_http_headers(include={TRACE_ID_HEADER})
    trace_id = headers.get(TRACE_ID_HEADER.lower())
    if trace_id:
        return trace_id

    current = ctx.get_trace_id()
    if current and current != ctx.DEFAULT_TRACE_ID:
        return current
    return str(uuid4())


class TraceMiddleware:
    """纯 ASGI trace 中间件。

    相比 ``BaseHTTPMiddleware``，纯 ASGI 不会缓冲/包裹流式响应，适合
    Streamable HTTP 的 SSE 响应。每个 HTTP 请求独立设置并最终重置 ContextVar。
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        trace_id = headers.get(TRACE_ID_HEADER) or str(uuid4())
        token = ctx.set_trace_id(trace_id)

        async def send_with_trace(message: Message) -> None:
            if message["type"] == "http.response.start":
                mutable_headers = MutableHeaders(scope=message)
                mutable_headers[TRACE_ID_HEADER] = trace_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_trace)
        finally:
            ctx.reset_trace_id(token)


class TraceLoggingMiddleware(Middleware):
    """FastMCP 中间件：确保每个消息/tool 调用都有 trace id 并记录耗时。"""

    async def on_message(
        self,
        context: MiddlewareContext[Any],
        call_next: Callable[[MiddlewareContext[Any]], Awaitable[Any]],
    ) -> Any:
        token = ctx.set_trace_id(_resolve_trace_id())
        try:
            return await call_next(context)
        finally:
            ctx.reset_trace_id(token)

    async def on_call_tool(
        self,
        context: MiddlewareContext[Any],
        call_next: Callable[[MiddlewareContext[Any]], Awaitable[Any]],
    ) -> Any:
        message = context.message
        tool_name = getattr(message, "name", None) or "unknown"
        arguments = getattr(message, "arguments", None) or {}
        query_count = len(arguments.get("queries") or []) if isinstance(arguments, dict) else 0

        logger.info("tool 调用开始: tool=%s queries=%d", tool_name, query_count)
        started = time.perf_counter()
        try:
            result = await call_next(context)
        except Exception:
            elapsed = time.perf_counter() - started
            logger.exception(
                "tool 调用异常: tool=%s queries=%d duration=%.3fs",
                tool_name,
                query_count,
                elapsed,
            )
            raise

        elapsed = time.perf_counter() - started
        is_error = bool(getattr(result, "is_error", False))
        structured_content = getattr(result, "structured_content", None)
        sources_count = 0
        if isinstance(structured_content, dict):
            sources = structured_content.get("sources")
            if isinstance(sources, dict):
                sources_count = len(sources)

        if is_error:
            logger.warning(
                "tool 调用返回错误: tool=%s queries=%d duration=%.3fs",
                tool_name,
                query_count,
                elapsed,
            )
        else:
            logger.info(
                "tool 调用完成: tool=%s queries=%d sources=%d duration=%.3fs",
                tool_name,
                query_count,
                sources_count,
                elapsed,
            )
        return result
