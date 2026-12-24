根据用户问题混合检索并构建可直接作为 MCP tool 返回值的 `CallToolResult`：

- `content`：带 `[资料N]` 序号标记的文本块与图片块；
- `structuredContent`：`{"sources": {"1": {...}, ...}}`，保存每个序号对应的来源元数据。
- 表格/图片占位符统一使用 `chunk_id`；图片按项目根相对路径和
  `pdf-rag-chunker-{hash8}/chunk_output/assets/images/{chunk_id}.png` 约定定位本地 PNG。

在项目根目录下执行：

```bash
python -m examples.search_and_build_prompt.main
```

运行后会生成 `mcp_result_preview.html`，用于检查内容块、序号标记、图片加载和来源元数据。
