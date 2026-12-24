"""检索业务编排：多 query 检索 → 补查表格 → 构建 MCP tool 结果。"""

from __future__ import annotations

import logging

from mcp.types import CallToolResult

from milvus import MilvusOperator
from prompt_builder import (
    build_local_image_content_builder,
    build_mcp_tool_result,
    complete_grouped_main_results_with_tables,
)
from mcp_service.core.config import Settings

logger = logging.getLogger(__name__)


class QueryValidationError(ValueError):
    """调用方传入的 queries 不合法。"""


class RetrievalService:
    """封装一次知识库检索的完整异步流程。"""

    def __init__(self, operator: MilvusOperator, settings: Settings) -> None:
        self.operator = operator
        self.settings = settings
        self.image_content_builder = build_local_image_content_builder(
            settings.image_base_path
        )

    @staticmethod
    def _normalize_queries(queries: list[str]) -> list[str]:
        if not isinstance(queries, list) or not queries:
            raise QueryValidationError("queries 必须是非空字符串列表")

        normalized: list[str] = []
        for index, query in enumerate(queries):
            if not isinstance(query, str) or not query.strip():
                raise QueryValidationError(f"第 {index + 1} 个 query 必须是非空字符串")
            normalized.append(query.strip())
        return normalized

    async def search(self, queries: list[str]) -> CallToolResult:
        query_list = self._normalize_queries(queries)
        settings = self.settings

        logger.info(
            "开始检索: query_count=%d top_k=%d rrf_k=%d",
            len(query_list),
            settings.RETRIEVAL_TOP_K,
            settings.RETRIEVAL_RRF_K,
        )

        main_groups = await self.operator.main_hybrid_search(
            query_list,
            top_k=settings.RETRIEVAL_TOP_K,
            candidate_k=settings.RETRIEVAL_CANDIDATE_K,
            rrf_k=settings.RETRIEVAL_RRF_K,
        )

        main_groups = await complete_grouped_main_results_with_tables(
            main_groups,
            self.operator.get_tables_by_ids,
        )

        # 图片检索结果相关性并不好，暂时不进行图片的检索
        # image_groups = await self.operator.image_hybrid_search(
        #     query_list,
        #     top_k=settings.RETRIEVAL_TOP_K,
        #     candidate_k=settings.RETRIEVAL_CANDIDATE_K,
        #     rrf_k=settings.RETRIEVAL_RRF_K,
        # )

        # 本次仅使用主集合检索结果；text 中的图片占位符通过本地图片回退加载。
        result = await build_mcp_tool_result(
            main_groups,
            # image_groups,
            [],
            image_score_threshold=settings.IMAGE_SCORE_THRESHOLD,
            image_content_builder=self.image_content_builder,
            image_asset_dir=settings.image_asset_path,
        )

        sources = (result.structured_content or {}).get("sources", {})
        logger.info(
            "检索完成: query_count=%d content_blocks=%d sources=%d",
            len(query_list),
            len(result.content),
            len(sources),
        )
        return result
