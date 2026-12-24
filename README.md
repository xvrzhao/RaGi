# Embedding RAG MCP Service

一个本地部署的多模态 RAG 检索后端：把 PDF 等文档拆分为文本、表格和图片 chunk 并写入 Milvus，再通过基于 FastMCP 的异步检索服务，把召回内容、表格和图片组装成带来源编号的 MCP tool 结果，供 LLM/Agent 直接使用。

核心流程：

```text
PDF
 │
 │  阶段一：pdf-rag-chunker skill（只解析、分块，不调用 VLM/向量模型）
 ▼
pdf-rag-chunker-{hash8}/
 ├── chunker_code/                 # 本文档专用的解析与分块代码
 └── chunk_output/
     ├── text_chunks.json
     ├── table_chunks.json
     ├── image_chunks.json
     ├── preview.md / report.json
     └── assets/{images,tables}/{chunk_id}.png
 │
 │  阶段二：rag-ingestor skill（校验 → 向量化/VLM → 写入 Milvus）
 ▼
Milvus
 ├── chunks        # text + table：BGE-M3 dense/sparse
 └── image_chunks  # image：caption 文本向量 + CLIP 图片向量
 │
 │  阶段三：mcp_service（多 query 混合检索 + 表格补查 + 上下文构建）
 ▼
MCP tool: search_knowledge_base(queries)
 └── CallToolResult: content（文本/图片块） + structuredContent.sources（引用来源）
```

## 核心能力

- **多模态知识库**：统一处理 text、table、image 三类内容，表格保留结构化行文本与截图，图片保留 OCR/描述与本地原图。
- **多 query 检索**：一次 tool 调用可传多个 query，每个 query 独立检索与输出，互不融合。
- **混合检索**：主 collection 使用 BGE-M3 dense + sparse 两路检索手动 RRF 融合；image collection 使用 caption dense + CLIP 文本搜图两路 RRF 融合，并保留分路分数与排名。
- **按需补查表格**：文本中的 `[表: {chunk_id}]` 占位符会按 `chunk_id` 批量补查未召回的 table chunk。
- **图文混排返回**：`[图: {chunk_id}]` 会解析为 MCP `ImageContent`，图片也只以原始图片块进入 LLM 上下文，不把 caption 混入正文。
- **引用可追溯**：每个独立资料单元标记为 `[资料N]`，对应 `structuredContent.sources["N"]`；同一来源跨 query 复用同一序号。
- **模型接口抽象**：`ModelClient` 统一封装 text embedding、VLM 和 CLIP，替换模型实现时不影响检索和入库流程。
- **可观测性**：支持 `X-Trace-Id`、开发环境彩色日志、生产环境 JSON 日志与文件轮转。

## 目录结构

```text
.
├── model_client.py              # ModelClient 接口与 DefaultModelClient 默认实现
├── milvus.py                    # MilvusOperator：schema、建表、插入、检索、表格补查
├── prompt_builder.py            # 表格补查、占位符替换、图片加载、MCP 结果构建
├── mcp_service/                 # FastMCP 服务、配置、日志、trace 中间件
│   ├── main.py                  # Uvicorn 启动入口
│   ├── app.py                   # FastMCP server、lifespan、search_knowledge_base
│   ├── service.py               # 检索业务编排
│   ├── tool_description.py      # 暴露给 LLM 的 tool 描述与引用规则
│   └── core/                    # 配置、日志、trace 中间件
├── .claude/skills/
│   ├── pdf-rag-chunker/         # 阶段一 skill：PDF 版面分析与分块规范
│   └── rag-ingestor/            # 阶段二 skill：分块结果入库规范
├── examples/
│   ├── pdf-rag-chunker-be6c4233/  # 已完成的 KSM137 示例（代码 + 分块输出 + 入库脚本）
│   └── search_and_build_prompt/   # 检索并构建 MCP tool 结果的可视化调试示例
├── requirements.txt             # 入库与 MCP 服务所需 Python 依赖
├── .env.example                 # 环境变量示例
└── TODO.md                      # 后续迭代记录
```

实际处理一份新文档时，`pdf-rag-chunker` skill 会在项目根目录生成 `pdf-rag-chunker-{hash8}/`，并在其中保留 `chunker_code/`、`chunk_output/`，入库后再生成 `ingest_code/ingest.py`。`examples/` 下的目录是一份可参考的完整示例。

## 快速开始

### 1. 前置环境

- **Python**：建议 Python 3.10+（当前验证环境为 3.14）。
- **Milvus**：默认连接 `http://localhost:19530`，需提前启动可访问的 Milvus 实例。
- **Ollama（VLM）**：默认调用 `http://localhost:11434` 的 `gemma3:4b` 模型，用于图片描述生成。确保 Ollama 已启动并已拉取模型：

  ```bash
  ollama pull gemma3:4b
  ```

- **CLIP 服务**：默认调用 `http://localhost:8001` 的 `chinese-clip` 服务，本仓库不包含该服务实现，需要单独启动。接口约定：
  - `POST /embed/text`：请求 `{"input": ["文本1", ...]}`，返回 `{"embeddings": [[...], ...]}`（默认 512 维）；
  - `POST /embed/image`：multipart 图片上传，返回 `{"embeddings": [[...]]}` 或单条 `{"embeddings": [...]}`（默认 512 维）。
- **BGE-M3**：由 `DefaultModelClient` 在进程内通过 `FlagEmbedding` 加载 `BAAI/bge-m3` 生成 dense（1024 维）+ sparse 向量；首次启动会从 Hugging Face 下载/加载模型，无需额外服务。

> 当前默认模型地址写在 `model_client.py` 的 `DefaultModelClient` 中；需要更换模型服务时修改该实现类即可，调用方只依赖 `ModelClient` 接口。

### 2. 安装与配置

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# 按实际环境修改 .env
```

项目根目录的 `.env` 会被 MCP 服务、入库脚本等读取。常用配置见下文[配置说明](#配置说明)。

### 3. 跑通三个阶段

```bash
# 阶段一：在 Claude Code 中对 PDF 执行分块 skill（生成 ./pdf-rag-chunker-{hash8}/）
/pdf-rag-chunker @KSM137-user-guide.pdf

# 阶段二：对分块结果编写并执行入库脚本
/rag-ingestor @pdf-rag-chunker-be6c4233/

# 也可以手动校验和入库（路径按实际文档目录替换）
.venv/bin/python pdf-rag-chunker-be6c4233/ingest_code/ingest.py --dry-run
.venv/bin/python pdf-rag-chunker-be6c4233/ingest_code/ingest.py

# 阶段三：先用示例脚本检查检索与上下文构建
.venv/bin/python -m examples.search_and_build_prompt.main

# 启动 MCP 服务
.venv/bin/python -m mcp_service.main
```

首次入库时，脚本会自动创建 Milvus 中不存在的 `chunks` / `image_chunks` collection 与索引；已存在的 collection 会复用并检查主键必须为 `chunk_id`，不会自动删除或重建。

## 阶段一：PDF 解析与分块

阶段一只做版面分析、清理、分块、素材提取与输出校验，**不入库、不生成向量、不调用 VLM**，结果供人工检查和后续入库使用。

在 Claude Code 中调用：

```text
/pdf-rag-chunker @<pdf路径>
```

处理规则：

- 工作目录由 PDF 内容 SHA-256 的前 8 位决定：`pdf-rag-chunker-{hash8}/`；
- 分块代码保留在 `chunker_code/`，可复现本次输出（具体解析库选型与运行命令见该目录 README，额外依赖见其 `requirements.txt`）；
- 所有输出写入 `chunk_output/`：
  - `text_chunks.json`、`table_chunks.json`、`image_chunks.json`
  - `preview.md`：便于人工检查的分块预览
  - `report.json`：文档特征、处理说明、统计、警告和自动校验结果
  - `assets/images/{chunk_id}.png`、`assets/tables/{chunk_id}.png`
- 所有 chunk 标识统一使用 `chunk_id`，格式为 `{chunk_type}-{doc_id[:8]}-{chunk_index:04d}`；
- 文本中的引用占位符为 `[表: {chunk_id}]`、`[图: {chunk_id}]`，表格/图片截图和 `related_chunk_ids` 也全部使用 `chunk_id`；
- 详细输出字段和校验规则见 [.claude/skills/pdf-rag-chunker/chunking-spec.md](.claude/skills/pdf-rag-chunker/chunking-spec.md)。

当前仓库的 `examples/pdf-rag-chunker-be6c4233/` 是一份完整的 KSM137 示例，可用于对照字段结构、输出文件和分块代码。

## 阶段二：Chunk 入库

在 Claude Code 中调用：

```text
/rag-ingestor @<文档目录>/
```

skill 会在文档目录下生成固定脚本 `ingest_code/ingest.py`，并立即执行真实入库。脚本也可以手动运行：

```bash
# 仅校验输入 JSON、字段映射与资源路径，不加载模型、不连接 Milvus
.venv/bin/python pdf-rag-chunker-{hash8}/ingest_code/ingest.py --dry-run

# 真实入库（默认读取脚本上一级的 chunk_output/）
.venv/bin/python pdf-rag-chunker-{hash8}/ingest_code/ingest.py
```

支持参数：`--output-dir`、`--uri`、`--main-collection`、`--image-collection`、`--multimodal-dim`、`--dry-run`；默认值来自 `.env`。

执行流程：

1. **输入校验**：检查三类 JSON、字段类型与长度、`chunk_id` 全局唯一性、图片占位符恰好出现一次、图片/表格资源文件存在且符合 `assets/images|tables/{chunk_id}.png` 约定；将资源路径规范化为相对项目根目录的 POSIX 路径；
2. **只读检查 collection**：存在则检查主键为 `chunk_id`，不兼容直接报错，不自动 drop / recreate；
3. **模型准备**：
   - text/table：按批次调用 `ModelClient.embed_texts` 编码 `embedding_text`，写入 `dense_embedding` / `sparse_embedding`；
   - image：按 `chunk_index` 顺序逐张调用 VLM 生成描述，替换 `embedding_text` 中 `[图: {chunk_id}]` 生成完整 `caption`；再对 caption 生成 dense/sparse 向量，并调用 CLIP 生成 `image_embedding`；
   - 准备阶段任何失败都在建表和写入前中止；
4. **建表与写入**：仅创建不存在的 collection，然后先写主 collection，再写 image collection，并打印行数。

注意事项：

- 入库不修改源 JSON、`chunker_code/`、`model_client.py`、`milvus.py`；
- collection 支持多文档共享，脚本假设每次入库的是新文档，不做同一 `doc_id` 的覆盖/去重；
- 入库后 `image_uri` / `table_image_uri` 保存的是相对项目根目录的路径（如 `pdf-rag-chunker-be6c4233/chunk_output/assets/images/image-be6c4233-0008.png`），**入库后不要随意移动文档目录**，否则数据库中的资源路径会失效；图片占位符兜底加载也约定在项目根目录的 `pdf-rag-chunker-{hash8}/` 下查找；
- 详细字段映射、caption 拼接规则见 [.claude/skills/rag-ingestor/ingestion-spec.md](.claude/skills/rag-ingestor/ingestion-spec.md)。

## 阶段三：调试与启动服务

### 1. 检索与上下文构建调试

```bash
.venv/bin/python -m examples.search_and_build_prompt.main
```

该示例会连接 Milvus、加载模型，对 `examples/search_and_build_prompt/main.py` 中的示例查询执行：

1. `main_hybrid_search`：主检索；
2. `complete_grouped_main_results_with_tables`：按需补查表格；
3. `build_mcp_tool_result`：构建 MCP tool 结果；
4. 渲染生成 `examples/search_and_build_prompt/mcp_result_preview.html`，用于人工检查内容块、`[资料N]` 编号、图片加载和来源元数据。

### 2. 启动 MCP 服务

```bash
.venv/bin/python -m mcp_service.main
```

- 默认监听：`127.0.0.1:8000`
- MCP 路径：`/mcp`
- 传输方式：Streamable HTTP（FastMCP 4）
- 接入 MCP 客户端时填写完整地址：`http://127.0.0.1:8000/mcp`

服务 lifespan 启动时会创建 `DefaultModelClient` 并执行健康检查：实际调用 text embedding、VLM、CLIP 文本向量和 CLIP 图片向量接口，任一能力不可用都会在启动阶段报错，而不是等到检索时才失败；关闭服务时会依次关闭 Milvus 客户端与模型资源。

## MCP Tool 说明

服务对外只暴露一个只读 tool：`search_knowledge_base`。

### 输入

```json
{
  "queries": [
    "用户原始问题",
    "优化后的子查询 1",
    "优化后的子查询 2"
  ]
}
```

- `queries` 必须是非空字符串列表；其余检索参数全部由服务端 `.env` 控制，不通过 tool 暴露。
- tool description 中约定了多 query 构造策略（首项保留原始问题、指代消解、复合问题拆分、同义词/术语扩展、控制数量、同一次问题合并调用等）以及回答引用规则，调用方 LLM 会按该描述构造查询。
- 每个 query 独立检索与输出，不做 query 间融合。

### 返回

返回 MCP `CallToolResult`：

- `content`：`TextContent` 与 `ImageContent` 列表。
  - 每个 query 以 `问题：...` 开头；
  - 每个独立资料单元（独立 text、独立 table、独立 image）前插入 `[资料N]` 标记；
  - 嵌入在 text 中的 table/image 属于该 text 的一部分，不单独编号；
  - 图片以原始 `ImageContent` 返回，caption 不进入给 LLM 的上下文正文。
- `structuredContent`：

```json
{
  "sources": {
    "1": {
      "index": 1,
      "source_type": "text",
      "queries": ["..."],
      "chunk_id": "text-be6c4233-0000",
      "doc_id": "be6c423316c8360620261f6c815eb3957ad1d5e5c62393adb82a4f86ad22c05e",
      "source_file": "KSM137-user-guide.pdf",
      "heading_path": "简要说明",
      "page_start": 3,
      "page_end": 3,
      "book_page_start": 3,
      "book_page_end": 3,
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

- 主检索来源（text/table）携带 `dense_score`、`sparse_score` 及对应排名；图片检索来源携带 `dense_score`、`clip_score` 及对应排名；所有来源都包含 `score` 与 `rrf_score`（`score == rrf_score`）。
- table 来源额外包含 `table_title`；image 来源额外包含 `image_uri`、`caption`。
- 一次调用内所有 query 共享同一套资料序号：同一来源（同类型 + 同 `chunk_id`）跨 query 重复出现时复用序号，`sources` 只保留一份，`queries` 合并记录，分数取最大值、排名取最小值。
- LLM 回答引用格式为 `[N]`（多个来源写成 `[1][2]`），与 `structuredContent.sources["N"]` 对应；上下文中的 `[资料N]` 标记不照抄到回答正文。

### 错误处理

检索失败或 `queries` 校验失败时返回 `isError=True` 的 `CallToolResult`，错误文本包含 `trace_id`，`structuredContent` 为 `{"sources": {}}`。

## 数据模型与检索逻辑

### Chunk 标识与占位符约定

- `doc_id`：文档内容 SHA-256；
- `chunk_id`：`{chunk_type}-{doc_id[:8]}-{chunk_index:04d}`，全局唯一、确定性生成，同时作为两个 collection 的主键；
- 文本占位符：`[表: {chunk_id}]`、`[图: {chunk_id}]`；
- 图片/表格资源：`chunk_output/assets/images/{chunk_id}.png`、`chunk_output/assets/tables/{chunk_id}.png`。

### Milvus Collection 设计

两个 collection 都支持多文档共享，主键均为 `chunk_id`；需要按文档过滤时可在检索层传入 `doc_id` 等 Milvus filter 表达式。

#### 主 collection（默认 `chunks`，只存 text / table）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `chunk_id` | VARCHAR(64) PK | 全局唯一 chunk 标识 |
| `doc_id` | VARCHAR(64) | 文档内容哈希 |
| `source_file` | VARCHAR(255) | 源文件名 |
| `chunk_type` | VARCHAR(16) | `text` / `table` |
| `chunk_index` | INT32 | 全文阅读顺序 |
| `page_start` / `page_end` | INT32 | PDF 页码 |
| `book_page_start` / `book_page_end` | INT32 可空 | 印刷页码 |
| `heading_path` | VARCHAR(512) | 标题路径，`" > "` 拼接 |
| `content` | VARCHAR(65535) | 原始内容，保留 `[表: ...]` / `[图: ...]` 占位符 |
| `prev_chunk_id` / `next_chunk_id` | VARCHAR(64) 可空 | 相邻 chunk |
| `related_chunk_ids` | ARRAY<VARCHAR(64)> | 关联 chunk，最多 64 项 |
| `contains_code` | BOOL | 是否包含代码 |
| `code_languages` | ARRAY<VARCHAR(32)> | 代码语言，最多 16 项 |
| `table_title` | VARCHAR(512) 可空 | 仅 table 行填写 |
| `table_image_uri` | VARCHAR(512) 可空 | 表格截图的项目根相对路径，仅 table 行填写 |
| `token_count` | INT32 可空 | `embedding_text` token 数 |
| `content_hash` | VARCHAR(64) 可空 | 内容哈希 |
| `parser_version` | VARCHAR(16) 可空 | 解析器版本 |
| `is_ocr` | BOOL 可空 | 是否包含 OCR 内容 |
| `ocr_confidence` | FLOAT 可空 | OCR 置信度 |
| `dense_embedding` | FLOAT_VECTOR(1024) | `embedding_text` 稠密向量，HNSW + COSINE |
| `sparse_embedding` | SPARSE_FLOAT_VECTOR | `embedding_text` 稀疏向量，倒排 + IP |

#### Image collection（默认 `image_chunks`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `chunk_id` | VARCHAR(64) PK | 与主 collection 同一套 chunk_id |
| `doc_id` | VARCHAR(64) | 文档内容哈希 |
| `source_file` | VARCHAR(255) | 源文件名 |
| `chunk_index` | INT32 | 与主 collection 对齐的阅读顺序 |
| `image_uri` | VARCHAR(512) | 图片的项目根相对路径 |
| `caption` | VARCHAR(65535) | `embedding_text` 中图片占位符替换为 VLM 描述后的完整文本 |
| `heading_path` | VARCHAR(512) | 标题路径 |
| `page_start` / `page_end` | INT32 | PDF 页码 |
| `book_page_start` / `book_page_end` | INT32 可空 | 印刷页码 |
| `token_count` / `content_hash` / `parser_version` / `is_ocr` / `ocr_confidence` | 同上 | 元数据 |
| `dense_embedding` | FLOAT_VECTOR(1024) | caption 稠密向量，HNSW + COSINE |
| `sparse_embedding` | SPARSE_FLOAT_VECTOR | caption 稀疏向量（schema 保留；当前 image hybrid 不使用该路） |
| `image_embedding` | FLOAT_VECTOR(MULTIMODAL_DIM) | 图片 CLIP 向量，默认 512 维，HNSW + COSINE |

### 检索与结果构建流程

1. **输入规范化**：`RetrievalService` 校验 `queries` 非空且每项为有效字符串，并去掉首尾空白。
2. **主检索**：`MilvusOperator.main_hybrid_search` 用 BGE-M3 对全部 query 批量编码，分别检索 dense / sparse 两路（每路 `candidate_k`，默认 `top_k * 4`），在客户端对每个 query 独立做手动 RRF（`rrf_k` 默认 60），保留分路 score/rank。
3. **图片检索**：`MilvusOperator.image_hybrid_search` 对每个 query 使用 caption 的 BGE-M3 稠密向量与 CLIP 文本向量分别检索 `image_chunks`，再做两路 RRF；结果同样按 query 分组。
4. **表格补查**：`complete_grouped_main_results_with_tables` 扫描主结果文本中的 `[表: {chunk_id}]`，对未召回的表格调用 `get_tables_by_chunk_ids` 批量补齐；仍找不到时记录 warning 并保留占位符。
5. **上下文构建**：`build_mcp_tool_result` 按 query 输出：
   - 将 `[表: {chunk_id}]` 替换为 table chunk 的内容；
   - 将 `[图: {chunk_id}]` 替换为 `ImageContent`：优先使用当前 query 图片检索结果中同 `chunk_id` 的图片，否则按 `pdf-rag-chunker-{hash8}/chunk_output/assets/images/{chunk_id}.png` 读取本地 PNG；
   - 未被占位符引用但出现在图片检索结果中的图片，追加到分组末尾；
   - 为独立资料单元分配全局资料序号并写入 `sources`。

## 配置说明

配置通过 `.env` 或环境变量提供，示例见 `.env.example`：

| 配置项 | 说明 | 默认值 |
| --- | --- | --- |
| `ENV` | `development` / `production`，影响日志格式与文件输出 | `development` |
| `APP_NAME` | FastMCP 服务名称 | `Embedding RAG MCP` |
| `MCP_HOST` / `MCP_PORT` / `MCP_PATH` | MCP HTTP 监听配置 | `127.0.0.1` / `8000` / `/mcp` |
| `MILVUS_URI` | Milvus 地址 | `http://localhost:19530` |
| `MAIN_COLLECTION_NAME` | 主 collection 名 | `chunks` |
| `IMAGE_COLLECTION_NAME` | image collection 名 | `image_chunks` |
| `MULTIMODAL_DIM` | 图片向量维度，需与 CLIP 服务输出一致 | `512` |
| `RETRIEVAL_TOP_K` | 每个 query 返回的结果数 | `3` |
| `RETRIEVAL_CANDIDATE_K` | 每路检索候选数；留空时使用 `top_k * 4` | 空 |
| `RETRIEVAL_RRF_K` | RRF 参数 k | `60` |
| `LOG_DIR` / `LOG_FILE_NAME` | 日志目录与文件名（生产环境写文件） | `logs` / `mcp.log` |
| `LOG_MAX_BYTES` / `LOG_BACKUP_COUNT` | 日志轮转大小与备份数量 | 500 MB / 10 |

## 日志与 Trace

- 支持请求头 `X-Trace-Id`；未提供时为每个 HTTP 请求生成 uuid4，并在响应头回写同一个 `X-Trace-Id`。
- MCP 层中间件保证每条消息和 tool 调用的异步上下文中都有 trace id，日志自动携带 `trace-id-...`。
- tool 调用日志记录 tool 名称、query 数量、耗时、来源数量和错误堆栈，不记录完整资料正文与图片 base64。
- 开发环境输出彩色文本日志；生产环境（`ENV=production`）同时输出 JSON 日志到控制台和 `logs/mcp.log`（轮转文件）。

## 开发提示

- 想先确认输入数据是否合规，执行一次 `ingest.py --dry-run`（不连 Milvus、不加载模型）；想确认模型是否可用，启动 MCP 服务（lifespan 会对 text embedding、VLM、CLIP 文本和 CLIP 图片做健康检查）。
- 如果 MCP 服务启动失败，依次检查：Ollama `gemma3:4b` 是否可用、CLIP 服务 `localhost:8001` 的 `/embed/text` 与 `/embed/image` 是否可用、BGE-M3 模型是否已下载或缓存；如果服务能启动但检索报错，再检查 Milvus 是否可连接（Milvus 连接在检索时建立，不在服务启动健康检查内）。
- 调整 chunk 字段或约定时，需要同步更新 `.claude/skills/pdf-rag-chunker/chunking-spec.md`、`.claude/skills/rag-ingestor/ingestion-spec.md`、`milvus.py` schema 与 `prompt_builder.py` 的占位符处理逻辑；schema 变更后需手工迁移/重建 collection 并重新入库。
- 当前默认实现中，embedding 在进程内加载 BGE-M3，VLM 与 CLIP 通过 HTTP 调用；后续计划见 [TODO.md](TODO.md)。
