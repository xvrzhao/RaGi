---
name: rag-ingestor
description: 将分块输出（text_chunks.json、table_chunks.json、image_chunks.json）向量化并入库到 Milvus 的 chunks / image_chunks collection，生成并执行 ingest.py。用户要求把 RAG 分块结果入库或编写入库脚本时使用。
argument-hint: [文档目录或chunk_output路径]
disable-model-invocation: true
---

目标目录：$ARGUMENTS（若为空，先向用户询问要入库的文档目录或 `chunk_output` 路径）

本阶段只负责**编写并执行入库脚本**：完成 text/table 向量化、图片 VLM 描述与 caption 拼接、caption 文本向量与 CLIP 图片向量生成、collection 创建与数据插入。不重新分块，不修改源 JSON，不删除/重建已有 collection。

## 目录约定
- 标准文档目录由 `pdf-rag-chunker` skill 生成，形如 `./pdf-rag-chunker-{doc_id前8位}/`，内部包含 `chunker_code/`、`chunk_output/` 与 `ingest_code/`。
- 入库脚本固定写在 `./pdf-rag-chunker-{hash8}/ingest_code/ingest.py`；默认读取文档目录下的 `chunk_output/`（即 `ingest_code/` 的上一级目录中的 `chunk_output/`）。
- 生成脚本时只在 `ingest_code/` 目录下写 `ingest.py`（目录不存在时创建），不要修改 `chunker_code/`、`model_client.py`、`milvus.py`、源 JSON 或其他位置的文件。
- 所有 chunk 统一使用 `chunk_id` 作为唯一标识；`image_uri` / `table_image_uri` 来源于 `assets/images/{chunk_id}.png` / `assets/tables/{chunk_id}.png`，入库时统一规范为相对项目根目录的路径，例如 `pdf-rag-chunker-be6c4233/chunk_output/assets/images/image-be6c4233-0008.png`。

## 步骤
1. 解析路径参数：
   - 传入的是包含 `chunk_output/` 的文档目录：输出目录为 `<目录>/chunk_output`，脚本写到 `<目录>/ingest_code/ingest.py`；
   - 传入的是 `chunk_output` 目录（或直接包含三类 chunk JSON 的目录）：输出目录为该目录，脚本写到其上一级目录的 `ingest_code/ingest.py`；
   - 路径无法判断或缺少标准 JSON 时先向用户确认。
2. 阅读 [ingestion-spec.md](ingestion-spec.md)，并只抽查 JSON 字段结构（不要一次性读入完整大文件）。
3. 严格按规范编写 `ingest.py`。脚本必须复用项目根目录的 `model_client.py` 与 `milvus.py`，不得直接发 HTTP 请求或自行读写 Milvus 连接，也不得调用 `MilvusOperator` 以外的方式建表/写入（只允许通过 `operator.client` 做 `has_collection` / `describe_collection` 只读检查）。
4. 用 `.venv/bin/python -m py_compile` 检查语法，然后从项目根目录**立即执行真实入库**：
   ```bash
   .venv/bin/python <文档目录>/ingest_code/ingest.py
   ```
   `ingest.py` 也支持 `--dry-run`（仅校验数据与字段映射，不加载模型、不连接 Milvus），供调试或人工检查使用；正常 skill 流程直接执行真实入库。
5. 汇报结果：读取数量、text/table/image 插入行数、collection 是新建还是跳过、是否出现警告或失败；若失败，报告具体阶段和错误信息。脚本失败时不得留下部分写入（准备阶段失败应在建表/插入之前中止）。

## 参考
- 详细字段映射、schema、caption 拼接、脚本结构与约束见 [ingestion-spec.md](ingestion-spec.md)。
- 精简脚本示例见 [examples/output_example.md](examples/output_example.md)，仅用于对齐结构，不要照搬示例中的文档内容。
