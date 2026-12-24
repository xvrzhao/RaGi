# 分块结果入库规范

本文定义 `rag-ingestor` skill 编写的 `ingest.py` 必须满足的职责划分、执行流程、字段映射与约束。所有路径相对于项目根目录；脚本只负责本次文档分块结果的入库，不修改源 JSON，不删除/重建已有 collection。

## 一、模块职责

### ModelClient（`model_client.py`）

`ModelClient` 是统一、可替换的模型请求接口（`Protocol`），脚本只依赖接口，不直接发 HTTP 请求、不直接加载模型文件。默认实现为 `DefaultModelClient`（进程内 BGE-M3 + Ollama `gemma3:4b` + CLIP 服务），具体服务地址和模型细节由实现类封装。

入库涉及的接口：

- `await initialize()`：加载模型并实际调用各模型接口做健康检查，任一模型不可用立即抛错；**使用前必须先调用**。
- `await close()`：释放模型和 HTTP 资源，放在 `finally` 中。
- `await embed_texts(texts) -> TextEmbeddingResult`：返回 `dense: list[list[float]]`（1024 维，已归一化）与 `sparse: list[dict[int, float]]`，顺序与入参一致。用于：
  - 主 collection 的 text/table：编码每条 `embedding_text`；
  - image collection：编码每条完整 `caption`。
- `await describe_image(image_bytes, prompt) -> str`：调用 VLM 描述图片，只返回模型文本。入库时按图片顺序**逐张顺序调用**，不要并发。
- `await embed_clip_images(images) -> list[list[float]]`：对图片字节编码，返回 512 维 CLIP 向量，用于 image collection 的 `image_embedding`。入库不使用 `embed_clip_texts`（那是检索时文本搜图用的）。

`ModelClient` 不访问 Milvus：入库所需的所有向量必须由脚本调用 `ModelClient` 生成并写入 row，再交给 `MilvusOperator` 插入。

### MilvusOperator（`milvus.py`）

`MilvusOperator` 封装 `AsyncMilvusClient` 与 schema/索引定义，构造时注入 `ModelClient`（入库脚本负责 `model_client.initialize()` 与 `close()`）。它不读 JSON、不拼字段、不生成入库向量，只接收准备好的 row。入库脚本使用：

- `await create_main_collection()`：创建主 collection（`chunks`）及索引；调用前应确认不存在。
- `await create_image_collection()`：创建 image collection（`image_chunks`）及索引；调用前应确认不存在。
- `await insert_main_rows(rows)`：校验向量字段后分批 insert + flush，返回写入行数。
- `await insert_image_rows(rows)`：校验三个向量字段后分批 insert + flush，返回写入行数。
- `await close()`：关闭 Milvus 客户端，放在 `finally` 中。
- 只读检查通过 `operator.client`（`AsyncMilvusClient`）：`has_collection(name)`、`describe_collection(name)`（用于确认已有 collection 的主键为 `chunk_id`）。

### 脚本位置与参数

- 标准路径：`./pdf-rag-chunker-{doc_id前8位}/ingest_code/ingest.py`，默认操作文档目录下的 `chunk_output/`（即 `<脚本目录>/../chunk_output`）。
- 项目根目录：脚本向上查找包含 `milvus.py` 的目录（标准布局为脚本目录的上上级目录）。
- CLI 参数：
  - `--output-dir`：分块输出目录，默认 `<脚本目录>/../chunk_output`；
  - `--uri`：Milvus 地址，默认读取项目根目录 `.env` 的 `MILVUS_URI`，缺省 `http://localhost:19530`；
  - `--main-collection`：默认 `.env` 的 `MAIN_COLLECTION_NAME`，缺省 `chunks`；
  - `--image-collection`：默认 `.env` 的 `IMAGE_COLLECTION_NAME`，缺省 `image_chunks`；
  - `--multimodal-dim`：默认 `.env` 的 `MULTIMODAL_DIM`，缺省 `512`；
  - `--dry-run`：只做输入校验与标量 row 组装，不加载模型、不连接 Milvus。
- `.env` 使用 `python-dotenv` 从项目根目录读取；CLI 显式参数优先级高于 `.env`。脚本不得直接读取 `.env` 里的其他服务配置或写回 `.env`。

## 二、collection 与 schema 字段

两个 collection 都支持**多文档共享**：`chunk_id` 是全局唯一且确定性的主键，格式为 `{chunk_type}-{doc_id[:8]}-{chunk_index:04d}`；`doc_id` 用于检索时按文档过滤。整个项目统一使用 `chunk_id` 作为唯一标识符，文本中的占位符为 `[表: {chunk_id}]`、`[图: {chunk_id}]`。

### 主 collection（默认 `chunks`，只存 text / table）

| 字段 | 类型 / 约束 | 含义与来源 |
| --- | --- | --- |
| `chunk_id` | VARCHAR(64)，主键 | JSON `chunk_id`，确定性生成且全局唯一 |
| `doc_id` | VARCHAR(64) | JSON `doc_id`（文件内容哈希） |
| `source_file` | VARCHAR(255) | JSON `source_file` |
| `chunk_type` | VARCHAR(16) | 仅允许 `text` / `table` |
| `chunk_index` | INT32 | 全文阅读顺序；合并 text+table 后按此排序插入 |
| `page_start` / `page_end` | INT32 | PDF 页码 |
| `book_page_start` / `book_page_end` | INT32，可空 | 印刷页码，无则为 `None` |
| `heading_path` | VARCHAR(512) | JSON `heading_path` 数组用 `" > "` 拼接，如 `"规格 > 最大声压级"` |
| `content` | VARCHAR(65535) | 原始内容，保留 `[表: {chunk_id}]` / `[图: {chunk_id}]` 占位符 |
| `prev_chunk_id` / `next_chunk_id` | VARCHAR(64)，可空 | 相邻 chunk ID，首/末块为 `None` |
| `related_chunk_ids` | ARRAY<VARCHAR(64)>，最多 64 项 | JSON 数组，缺失时 `[]` |
| `contains_code` | BOOL | text 行取 JSON 值（默认 `False`）；table 行填 `False` |
| `code_languages` | ARRAY<VARCHAR(32)>，最多 16 项 | text 行取 JSON 值（缺失 `[]`）；table 行填 `[]` |
| `table_title` | VARCHAR(512)，可空 | 仅 table 行取 JSON；text 行为 `None` |
| `table_image_uri` | VARCHAR(512)，可空 | 表格截图路径，规范为相对项目根目录；text 行为 `None` |
| `token_count` | INT32，可空 | JSON `token_count` |
| `content_hash` | VARCHAR(64)，可空 | JSON `content_hash` |
| `parser_version` | VARCHAR(16)，可空 | JSON `parser_version` |
| `is_ocr` | BOOL，可空 | JSON `is_ocr` |
| `ocr_confidence` | FLOAT，可空 | JSON `ocr_confidence` |
| `dense_embedding` | FLOAT_VECTOR，dim=1024 | `ModelClient.embed_texts([embedding_text])` 的 dense（COSINE） |
| `sparse_embedding` | SPARSE_FLOAT_VECTOR | 同一次 `embed_texts` 的 sparse（`dict[int, float]`，IP） |

向量化文本使用 JSON 的 `embedding_text`（已拼接标题路径 + `content`），不要用 `content` 重新拼接。`embedding_text` 本身不写入 schema。

### image collection（默认 `image_chunks`）

| 字段 | 类型 / 约束 | 含义与来源 |
| --- | --- | --- |
| `chunk_id` | VARCHAR(64)，**主键** | JSON `chunk_id`（`image-{doc_id[:8]}-{index}`），与主 collection 对齐 |
| `doc_id` | VARCHAR(64) | JSON `doc_id` |
| `source_file` | VARCHAR(255) | JSON `source_file` |
| `chunk_index` | INT32 | 全文阅读顺序，与主 collection 对齐；按此排序插入 |
| `image_uri` | VARCHAR(512) | JSON `image_uri` 规范为相对项目根目录的路径，如 `pdf-rag-chunker-be6c4233/chunk_output/assets/images/image-be6c4233-0008.png` |
| `caption` | VARCHAR(65535) | 拼接后的完整文本（见第四节），同时用于向量化和来源元数据 |
| `heading_path` | VARCHAR(512) | `heading_path` 拼接为 `" > "` 字符串 |
| `page_start` / `page_end` | INT32 | PDF 页码 |
| `book_page_start` / `book_page_end` | INT32，可空 | 印刷页码 |
| `token_count` / `content_hash` / `parser_version` / `is_ocr` / `ocr_confidence` | 可空，类型同上 | 对应 JSON 字段 |
| `dense_embedding` | FLOAT_VECTOR，dim=1024 | `embed_texts([caption])` 的 dense |
| `sparse_embedding` | SPARSE_FLOAT_VECTOR | `embed_texts([caption])` 的 sparse |
| `image_embedding` | FLOAT_VECTOR，dim=`MULTIMODAL_DIM`（默认 512） | `embed_clip_images([图片字节])` |

JSON 中以下字段**不入库**（不需要映射）：`bbox`、`bbox_details`、`embedding_text` 本身、`extraction_method`、`table_html`、`columns`、`has_printed_header`、`row_count`、`context_before`、`context_after`、`ocr_text`、`source_xref`、`width_px`、`height_px`、`table` 的 `caption`（表题已包含在 `embedding_text` 中）等。`image_chunks.json` 的 `caption`（图题）不直接写入 collection 的 `caption` 字段；collection 的 `caption` 是第四节的完整拼接文本。

## 三、输入校验

在调用任何模型或连接 Milvus 写入前，脚本必须完成全部输入校验：

1. `--output-dir` 下存在 `text_chunks.json`、`table_chunks.json`、`image_chunks.json`，均为 UTF-8 JSON 数组；源文件只读，不修改。
2. 三类 chunk 的 `chunk_type` 分别必须是 `text` / `table` / `image`。
3. 必填字段校验：
   - 主 collection：`chunk_id`、`doc_id`、`source_file`、`chunk_index`（int）、`page_start` / `page_end`（int）、`content`（str）、`embedding_text`（非空 str）；text 可缺省代码字段；
   - image：`chunk_id`、`doc_id`、`source_file`、`chunk_index`（int）、`image_uri`、`page_start` / `page_end`、`embedding_text` 非空；
   - `heading_path` 可为字符串或字符串数组，统一转换为 `" > "` 拼接字符串。
4. 唯一性：全部 chunk（text+table+image）的 `chunk_id` 全局唯一。
5. 图片 `embedding_text` 中占位符 `[图: {chunk_id}]` 必须恰好出现 1 次；否则无法生成 caption。
6. 文件路径约定：
   - `image_uri` 必须等于 `assets/images/{chunk_id}.png`；
   - table 的 `table_image_uri` 非空时必须等于 `assets/tables/{chunk_id}.png`；
   - 上述路径必须是相对 `output_dir` 的路径，解析后仍位于 `output_dir` 内，且文件存在非空；入库时规范化为相对项目根目录的 POSIX 路径（`resolved.relative_to(PROJECT_ROOT).as_posix()`），解析到项目根目录外时报错。
7. 字段长度不超过 schema 限制（见第二节）；超限报错，不静默截断。
8. 主 collection 的 text 与 table 合并后按 `chunk_index` 升序排列；image collection 按 `chunk_index` 升序排列，后续按该顺序准备和插入。

## 四、向量化与 caption 生成

### text / table

1. 收集每个主 row 对应的 `embedding_text`；
2. 按固定批次（如 `TEXT_EMBED_BATCH_SIZE = 32`）顺序调用 `await model_client.embed_texts(batch)`；
3. 校验每批返回 `dense` / `sparse` 数量与入参一致、dense 每个向量长度为 1024、sparse 为 `dict`；
4. 把对应 dense/sparse 放入主 row 的 `dense_embedding` / `sparse_embedding`。

### image

VLM prompt 固定为简洁客观中文纯文本，并明确禁止 Markdown，例如：

```text
请用简洁、客观的中文描述这张图片的内容，重点说明画面主体、结构、界面或图表信息。
只输出纯文本，不要使用 Markdown 格式（不要使用标题、加粗、列表符号、代码块或表格语法），
不要推测图片中不存在的内容。
```

处理步骤：

1. 按 `image_chunks.json` 的 `chunk_index` 顺序读取每张图片字节；逐张顺序调用
   `description = await model_client.describe_image(image_bytes, VLM_PROMPT)`。
2. 只对返回值做首尾空白 `strip()`，不做 Markdown 清洗；空字符串视为错误并中止整批。
3. 拼接完整 caption：
   - `caption = chunk["embedding_text"].replace(f"[图: {chunk_id}]", f"图片描述：{description}", 1)`；
   - 保留 `embedding_text` 原有的标题路径、图题（`图题：...`）、图内文字（`图内文字：...`）、前后文（`前文：`/`后文：`）等内容，仅把图片占位符替换为 VLM 描述。
   - 若占位符不是恰好 1 次或描述为空，报错并中止。
4. 对全部 caption 调用 `embed_texts`（可分批）生成 `dense_embedding` / `sparse_embedding`，校验规则同 text/table。
5. 对全部图片字节调用 `await model_client.embed_clip_images(image_bytes_list)`，校验数量与每张向量维度等于 `MULTIMODAL_DIM`（默认 512），写入 `image_embedding`。

caption 仅用于图片检索和 `structuredContent` 来源元数据，不加入给 LLM 的上下文正文；LLM 上下文中只附加原始图片。

## 五、执行流程

1. 解析 CLI 与 `.env` 配置；加载并校验三类 JSON，构造标量 row（含规范化后的 `image_uri` / `table_image_uri`）。
2. 若 `--dry-run`：打印 text/table/image 数量与样例标量 row（不含向量），直接返回；**不初始化模型、不连接 Milvus、不创建/写入任何数据**。
3. 检查 Milvus collection（只读）：
   - `has_collection(main_collection_name)`、`has_collection(image_collection_name)`；
   - 对已存在的 collection 调用 `describe_collection` 检查主键字段名必须是 `chunk_id`；若已有 collection 的结构不兼容，抛出清晰错误，提示需手工迁移/重建，脚本**绝不自动 drop 或 recreate**。
   - 两个 collection 已存在时后续跳过创建；不存在时等模型数据准备成功后再创建。
4. 创建 `DefaultModelClient`，`await model_client.initialize()`；完成第四节全部 caption 与向量准备。任何模型/校验失败都直接抛出，**不得提前建表或写入**。
5. 仅对不存在的 collection 调用 `create_main_collection()` / `create_image_collection()`；已有 collection 只打印跳过提示。
6. 调用 `insert_main_rows(main_rows)` 与 `insert_image_rows(image_rows)`，打印写入数量与总数（无重复 doc_id 去重，脚本假设每次入库的是新文档）。
7. `finally` 中依次关闭 `MilvusOperator` 与 `ModelClient`。脚本以非零退出码表示失败。

## 六、约束与错误处理

- 不修改源 JSON、`model_client.py`、`milvus.py`、`.env` 或其他文件；只在 `ingest_code/` 生成 `ingest.py`。
- 不直接创建/删除 collection、不直接 insert；建表与写入统一走 `MilvusOperator`。
- 不自动重建/清空已有 collection（collection 跨文档共享）。
- 不做同一 `doc_id` 的覆盖/去重；重复入库同一文档不是脚本职责。
- 所有模型调用失败、向量数量/维度不符、图片读取失败、字段校验失败均整批中止并报告具体 `chunk_id` 与原因。
- 因跨 collection 无事务，准备阶段全部成功后才开始建表/写入；若写入阶段失败，报告已写入的 collection 与行数，不假装全部成功。
