"""请求级上下文：保存当前异步任务链路的 trace id。"""

from __future__ import annotations

from contextvars import ContextVar, Token

DEFAULT_TRACE_ID = "-"

trace_id_var: ContextVar[str] = ContextVar("trace_id", default=DEFAULT_TRACE_ID)


def set_trace_id(trace_id: str) -> Token[str]:
    """设置当前任务的 trace id，并返回可用于恢复上下文的 token。"""
    return trace_id_var.set(trace_id)


def reset_trace_id(token: Token[str]) -> None:
    """恢复 set_trace_id 之前的 trace id，避免请求上下文泄漏。"""
    trace_id_var.reset(token)


def get_trace_id() -> str:
    """获取当前任务的 trace id；没有设置时返回 ``-``。"""
    return trace_id_var.get()
