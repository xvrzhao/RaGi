"""MCP 服务入口：配置日志、挂载 ASGI trace 中间件并启动 Uvicorn。"""

from __future__ import annotations

import uvicorn
from starlette.middleware import Middleware

from mcp_service.app import create_server
from mcp_service.core.config import settings
from mcp_service.core.logging import setup_logging
from mcp_service.core.middlewares.trace import TraceMiddleware


def build_asgi_app():
    mcp = create_server(settings)
    return mcp.http_app(
        path=settings.MCP_PATH,
        middleware=[Middleware(TraceMiddleware)],
    )


def main() -> None:
    setup_logging()
    app = build_asgi_app()
    uvicorn.run(
        app,
        host=settings.MCP_HOST,
        port=settings.MCP_PORT,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
