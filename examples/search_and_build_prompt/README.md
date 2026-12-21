根据用户问题混合检索并构建可直接作为 MCP tool 返回值的上下文内容块（`list[TextContent | ImageContent]`）。

在项目根目录下执行：

```bash
python -m examples.search_and_build_prompt.main
```

运行后会生成 `content_blocks_preview.html`，用于检查每个 query 的参考资料、占位符替换和图片加载情况。
