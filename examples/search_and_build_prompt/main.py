from os import path
from milvus import MilvusOperator
from prompt_builder import (
    build_local_image_url_builder,
    build_prompt_messages,
    complete_grouped_main_results_with_tables,
)
from examples.search_and_build_prompt.visualize_messages import save_messages_html

user_query_1 = "如何设置监听耳机音量"
user_query_2 = "SSL2 和 SSL2+ 有什么区别"

# 支持多 query：这里先用原始问题作为单个 query，后续可传入 query 改写后的多个子问题
queries = [user_query_1, user_query_2]

operator = MilvusOperator()
# 默认使用 Milvus 内置 hybrid_search + RRFRanker；返回每个 query 独立的分组
main_groups = operator.main_hybrid_search(queries)

# 逐组补查 [表: ...] 占位符对应的 table chunk（不同 query 互不影响）
main_groups = complete_grouped_main_results_with_tables(main_groups, operator.get_tables_by_ids)

# image collection 尚未入库，image_groups 传空列表：
# text 中的 [图: ...] 占位符会回退到 image_asset_dir 从本地文件系统加载图片（base64 data URI）。
# 后续 image collection 入库并完成图片检索后，把高分图片分组结果传入，会优先使用检索结果。
messages = build_prompt_messages(
    main_groups,
    [],
    image_url_builder=build_local_image_url_builder("./examples/pdf-rag-chunker/rag_output"),
    image_asset_dir="./examples/pdf-rag-chunker/rag_output/assets/images",
)

preview_path = save_messages_html(messages, path.join(path.dirname(__file__), "messages_preview.html"))
print(f">>> messages 已渲染到: {preview_path.resolve()}")
