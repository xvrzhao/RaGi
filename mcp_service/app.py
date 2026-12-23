"""FastMCP 服务定义：lifespan、中间件与 search_knowledge_base tool。"""

from __future__ import annotations

import logging

from fastmcp import Context, FastMCP
from fastmcp.server.lifespan import lifespan
from mcp.types import CallToolResult, TextContent

from milvus import MilvusOperator
from model_client import DefaultModelClient
from mcp_service.core import ctx
from mcp_service.core.config import Settings, settings
from mcp_service.core.middlewares.trace import TraceLoggingMiddleware
from mcp_service.service import QueryValidationError, RetrievalService
from mcp_service.tool_description import TOOL_DESCRIPTION, TOOL_NAME

logger = logging.getLogger(__name__)


def _error_result(message: str) -> CallToolResult:
    trace_id = ctx.get_trace_id()
    return CallToolResult(
        content=[
            TextContent(
                type="text",
                text=f"{message}（trace_id: {trace_id}）",
            )
        ],
        structuredContent={"sources": {}},
        isError=True,
    )


def create_server(cfg: Settings | None = None) -> FastMCP:
    """创建并配置 FastMCP 服务实例。"""
    cfg = cfg or settings

    @lifespan
    async def app_lifespan(server: FastMCP):
        logger.info(
            "初始化检索服务: milvus_uri=%s main_collection=%s",
            cfg.MILVUS_URI,
            cfg.MAIN_COLLECTION_NAME,
        )
        model_client = DefaultModelClient()
        await model_client.initialize()
        operator: MilvusOperator | None = None
        try:
            operator = MilvusOperator(
                model_client=model_client,
                main_collection_name=cfg.MAIN_COLLECTION_NAME,
                image_collection_name=cfg.IMAGE_COLLECTION_NAME,
                multimodal_dim=cfg.MULTIMODAL_DIM,
                uri=cfg.MILVUS_URI,
            )
            service = RetrievalService(operator, cfg)
            logger.info("检索服务初始化完成")
            yield {"service": service, "operator": operator}
        finally:
            logger.info("正在关闭检索服务")
            if operator is not None:
                await operator.close()
            await model_client.close()

    mcp = FastMCP(
        cfg.APP_NAME,
        lifespan=app_lifespan,
    )
    mcp.add_middleware(TraceLoggingMiddleware())

    @mcp.tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        annotations={"readOnlyHint": True, "idempotentHint": True},
    )
    async def search_knowledge_base(queries: list[str], ctx: Context) -> CallToolResult:
        service: RetrievalService = ctx.lifespan_context["service"]
        try:
            return await service.search(queries)
        except QueryValidationError as exc:
            logger.warning("参数校验失败: %s", exc)
            return _error_result(f"参数错误：{exc}")
        except Exception:
            logger.exception("知识库检索失败")
            return _error_result("知识库检索失败，请稍后重试")

    return mcp
