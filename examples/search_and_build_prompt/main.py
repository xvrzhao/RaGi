import asyncio
from os import path

from examples.search_and_build_prompt.visualize_content_blocks import save_mcp_result_html
from milvus import MilvusOperator
from model_client import DefaultModelClient
from prompt_builder import (
    build_mcp_tool_result,
    complete_grouped_main_results_with_tables,
)

# 示例查询：可按当前已入库文档替换
user_query_1 = "如何设置低频响应"
user_query_2 = "KSM137 有哪些功能部件"

# 支持多 query：每个 query 独立检索、独立输出参考资料
queries = [user_query_1, user_query_2]


async def main() -> None:

    model_client = DefaultModelClient()
    await model_client.initialize()

    operator = MilvusOperator(model_client=model_client)

    try:
        # 默认使用客户端手动 RRF（dense + sparse）；返回每个 query 独立的分组
        main_groups = await operator.main_hybrid_search(queries)

        # 逐组补查 [表: chunk_id] 占位符对应的 table chunk（不同 query 互不影响）
        main_groups = await complete_grouped_main_results_with_tables(
            main_groups, operator.get_tables_by_chunk_ids
        )

        # 暂不启用图片检索；text 中的 [图: chunk_id] 占位符会按 chunk_id 约定
        # 自动加载本地 PNG。若传入 image_groups，builder 会优先使用其中的图片结果。
        tool_result = await build_mcp_tool_result(main_groups)

        # 返回的 CallToolResult 可直接作为 MCP tool 的返回值：
        # - content 中是带 [资料N] 标记的文本/图片块；
        # - structuredContent.sources["N"] 保存序号对应的来源元数据。
        # 示例里渲染成 HTML 方便检查内容、编号和来源映射。
        preview_path = save_mcp_result_html(
            tool_result,
            path.join(path.dirname(__file__), "mcp_result_preview.html"),
        )
        print(f">>> MCP tool result 已渲染到: {preview_path.resolve()}")
        
    finally:
        await operator.close()
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())
