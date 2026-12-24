# 知识库检索 MCP 服务

基于 FastMCP 4（Streamable HTTP）封装的异步检索服务，对外提供 `search_knowledge_base` tool。

## 启动

项目根目录已准备 `.venv`，安装依赖见 `requirements.txt`：

```bash
.venv/bin/python -m mcp_service.main
```

默认监听 `http://127.0.0.1:8000/mcp`。启动前需要保证本地 Ollama（`gemma3:4b`）和 CLIP 服务（`http://localhost:8001`）已启动。lifespan 会创建 `DefaultModelClient` 并执行启动健康检查：实际调用 text embedding、VLM、CLIP 文本和 CLIP 图片接口，任一模型不可用都会在启动阶段报错，而不是等到检索请求时才失败；服务关闭时释放模型客户端和 Milvus 连接。

配置通过环境变量或项目根目录 `.env` 提供，示例见根目录 `.env.example`。常用配置：

| 配置项 | 说明 | 默认值 |
| --- | --- | --- |
| `ENV` | `development` / `production`，影响日志格式 | `development` |
| `MCP_HOST` / `MCP_PORT` / `MCP_PATH` | HTTP 监听地址与 MCP 路径 | `127.0.0.1` / `8000` / `/mcp` |
| `MILVUS_URI` | Milvus 地址 | `http://localhost:19530` |
| `MAIN_COLLECTION_NAME` | 主 collection | `chunks` |
| `RETRIEVAL_TOP_K` | 每个 query 返回数量 | `3` |
| `RETRIEVAL_CANDIDATE_K` | 每路候选数量；留空为 `top_k * 4` | 空 |
| `RETRIEVAL_RRF_K` | RRF 参数 | `60` |
| `IMAGE_BASE_DIR` | 本地图片 builder 根目录 | `./examples/pdf-rag-chunker/rag_output` |
| `IMAGE_ASSET_DIR` | 占位符本地图片回退目录 | `./examples/pdf-rag-chunker/rag_output/assets/images` |
| `IMAGE_SCORE_THRESHOLD` | 图片分数阈值 | 空 |
| `LOG_DIR` / `LOG_FILE_NAME` | 日志目录与文件名（生产环境写文件） | `logs` / `mcp.log` |

## tool 输入

```json
{
  "queries": ["用户原始问题", "优化后的子查询 1", "优化后的子查询 2"]
}
```

- 仅暴露 `queries`，其余检索参数由服务端配置控制。
- tool description 已写明多 query 优化策略（首项保留原始问题、指代消解、复合问题拆分、同义词/术语扩展、控制数量、单次调用合并）以及回答引用规则。
- 每个 query 独立检索与输出，不做 query 间融合。

## tool 返回

返回 MCP `CallToolResult`：

- `content`：`TextContent` 与 `ImageContent` 列表。每个独立资料单元前有单独的 `[资料N]` 标记；嵌入在 text 中的 table/image 不单独编号。
- `structuredContent`：

```json
{
  "sources": {
    "1": {
      "index": 1,
      "source_type": "text",
      "queries": ["..."],
      "chunk_id": "...",
      "doc_id": "...",
      "source_file": "...",
      "heading_path": "...",
      "page_start": 1,
      "page_end": 1,
      "book_page_start": 1,
      "book_page_end": 1,
      "score": 0.03278688524590164,
      "rrf_score": 0.03278688524590164,
      "dense_score": 0.82,
      "sparse_score": 0.45,
      "dense_rank": 1,
      "sparse_rank": 2,
      "content": "..."
    }
  }
}
```

主检索来源保留 `dense_score`、`sparse_score` 与对应排名；image 来源保留 `dense_score`、`clip_score` 与对应排名；两者都保留 `score` 和 `rrf_score`（`score == rrf_score`）。

同一来源跨 query 重复出现时复用同一序号，`sources` 只保留一份，`queries` 合并记录。LLM 回答引用格式为 `[N]`，多个来源写成 `[1][2]`。

检索失败时返回 `isError=True` 的 `CallToolResult`，错误文本带 `trace_id`，`structuredContent` 为 `{"sources": {}}`。

## Trace 与日志

- 支持请求头 `X-Trace-Id`；未提供时为每个 HTTP 请求自动生成 uuid4，并在响应头回写同一个 `X-Trace-Id`。
- MCP 层中间件为每次消息/tool 调用保证 trace id 存在于异步上下文，工具日志自动携带 `trace-id-...`。
- tool 调用日志记录 tool 名称、query 数量、耗时、来源数量和错误堆栈，不记录完整资料正文和图片 base64。
- 开发环境输出彩色文本日志；生产环境（`ENV=production`）输出 JSON 日志并写入 `logs/mcp.log`（轮转文件）。
