from os import path
from milvus import MilvusOperator
from prompt_builder import (
    build_local_image_url_builder,
    build_prompt_messages,
    complete_main_results_with_tables,
)
from examples.search_and_build_prompt.visualize_messages import save_messages_html

user_query = "如何设置监听耳机音量"
# user_query = "SSL2 和 SSL2+ 有什么区别"

operator = MilvusOperator()
main_results = operator.main_hybrid_search_native(user_query)

# 补查主检索结果中 [表: ...] 占位符对应的 table chunk
main_results = complete_main_results_with_tables(main_results, operator.get_tables_by_ids)

# image collection 尚未入库，image_results 传空列表：
# text 中的 [图: ...] 占位符会回退到 image_asset_dir 从本地文件系统加载图片（base64 data URI）。
# 后续 image collection 入库并完成图片检索后，把高分图片结果传入，会优先使用检索结果。
messages = build_prompt_messages(
    user_query,
    main_results,
    [],
    image_url_builder=build_local_image_url_builder("./pdf-rag-chunker/rag_output"),
    image_asset_dir="./pdf-rag-chunker/rag_output/assets/images",
)

preview_path = save_messages_html(messages, path.join(path.dirname(__file__), "messages_preview.html"))
print(f">>> messages 已渲染到: {preview_path.resolve()}")
