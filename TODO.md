## 需求迭代

- [x] 支持多 query 检索，方便后续 query 优化时，将用户 query 细分为多个 query 进行召回
- [x] 外层构建 MCP 服务
  - [x] 封装 MCP tool 时在 tool description 中写明引用规则：上下文资料标记为 `[资料N]`，LLM 回答引用使用 `[N]` 格式，序号对应 `structuredContent.sources["N"]`
- [x] 支持 LLM 回答句子或段落后包含参考资料引用
- [ ] embedding model、vlm、clip 模型均改为调用外部 Ollama 服务