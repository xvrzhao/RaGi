import asyncio, json
from os import path

from milvus import MilvusOperator
from model_client import DefaultModelClient
from prompt_builder import (
    build_local_image_content_builder,
    build_mcp_tool_result,
    complete_grouped_main_results_with_tables,
)
from examples.search_and_build_prompt.visualize_content_blocks import (
    save_mcp_result_html,
)

user_query_1 = "如何设置监听耳机音量"
user_query_2 = "SSL2 和 SSL2+ 有什么区别"

# 支持多 query：这里先用原始问题作为单个 query，后续可传入 query 改写后的多个子问题
queries = [user_query_1, user_query_2]


async def main() -> None:
    model_client = DefaultModelClient()
    await model_client.initialize()
    operator = MilvusOperator(model_client=model_client)
    try:
        # 默认使用客户端手动 RRF（dense + sparse）；返回每个 query 独立的分组
        main_groups = await operator.main_hybrid_search(queries)

        # 逐组补查 [表: ...] 占位符对应的 table chunk（不同 query 互不影响）
        main_groups = await complete_grouped_main_results_with_tables(
            main_groups, operator.get_tables_by_ids
        )

        image_groups = await operator.image_hybrid_search(queries)

        # image collection 尚未入库，image_groups 传空列表：
        # text 中的 [图: ...] 占位符会回退到 image_asset_dir 从本地文件系统加载图片（MCP ImageContent）。
        # 后续 image collection 入库并完成图片检索后，把高分图片分组结果传入，会优先使用检索结果。
        tool_result = await build_mcp_tool_result(
            main_groups,
            image_groups,
            image_content_builder=build_local_image_content_builder(
                "./examples/pdf-rag-chunker/rag_output"
            ),
            image_asset_dir="./examples/pdf-rag-chunker/rag_output/assets/images",
        )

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
