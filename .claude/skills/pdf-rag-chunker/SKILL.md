---
name: pdf-rag-chunker
description: 对 PDF 做版面分析并编写 RAG 分块代码，文本/代码、表格、图片三类 chunk 分别输出为 JSON，不入库。用户要求解析 PDF 并为 RAG 分块时使用。
argument-hint: [pdf路径]
disable-model-invocation: true
---

目标 PDF：$ARGUMENTS（若为空，先询问路径）

本阶段只做解析和分块，不入库、不生成向量、不调用 VLM，输出供人工检查。

## 目录约定
- 每份 PDF 使用独立工作目录：计算 PDF 文件内容的 SHA-256，取前 8 位，工作目录为 `./pdf-rag-chunker-{hash8}/`（例如 `./pdf-rag-chunker-be6c4233/`）；分块代码与输出固定放在其下的 `chunker_code/` 与 `chunk_output/`。
- 分块代码固定保留在 `./pdf-rag-chunker-{hash8}/chunker_code/`：解析、清理、分块、输出、校验、配置、依赖清单等所有代码都写在该目录，不要在其他位置创建或修改文件。代码必须保留，不要运行后删除。
- 所有输出（三类 chunk 的 JSON、preview.md、report.json、提取的图片和表格截图）只写在该文档目录的 `chunk_output/` 下。
- 所有 chunk 统一只使用 `chunk_id` 作为唯一标识符：文本占位符 `[表: {chunk_id}]` / `[图: {chunk_id}]`、表格/图片自指标记、`related_chunk_ids`、截图文件名与 URI 都使用 `chunk_id`；不再输出文档内短 ID、分片序号、分片总数或原始行范围字段。
- 图片/表格素材固定保存为 `chunk_output/assets/images/{chunk_id}.png` 与 `chunk_output/assets/tables/{chunk_id}.png`。
- 路径相对于当前工作目录。目录不存在时先创建。

## 步骤
1. 先检查文档特征（是否扫描件、是否双栏、有无书签、表格和代码的形态）。
2. 说明解析库选型及理由。
3. 严格按 [chunking-spec.md](chunking-spec.md) 编写代码并在本地跑通，代码写入 `chunker_code/`。

## 输出示例
- 精简示例：[examples/output_example.md](examples/output_example.md)，整理了字段结构、命名和关联关系。
- 示例仅用于对齐输出结构和字段格式，不要照搬示例中的文档内容。
