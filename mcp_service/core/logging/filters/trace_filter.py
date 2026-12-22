"""日志过滤器：把当前请求的 trace id 注入每条日志记录。"""

from __future__ import annotations

import logging

from mcp_service.core import ctx


class TraceFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = ctx.get_trace_id()
        return super().filter(record)
