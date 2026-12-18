---
name: pdf-rag-chunker
description: 对 PDF 做版面分析并编写 RAG 分块代码，文本/代码、表格、图片三类 chunk 分别输出为 JSON，不入库。用户要求解析 PDF 并为 RAG 分块时使用。
argument-hint: [pdf路径]
disable-model-invocation: true
---

目标 PDF：$ARGUMENTS（若为空，先询问路径）

本阶段只做解析和分块，不入库、不生成向量、不调用 VLM，输出供人工检查。

## 目录约定
- 所有代码（解析、清理、分块、输出、校验、配置、依赖清单）只写在 ./pdf-rag-chunker/ 下，不要在其他位置创建或修改文件。
- 所有输出（三类 chunk 的 JSON、preview.md、report.json、提取的图片和表格截图）只写在 ./pdf-rag-chunker/chunk_output/ 下。
- 路径相对于当前工作目录。目录不存在时先创建。

## 步骤
1. 先检查文档特征（是否扫描件、是否双栏、有无书签、表格和代码的形态）。
2. 说明解析库选型及理由。
3. 严格按 [chunking-spec.md](chunking-spec.md) 编写代码并在本地跑通。

## 输出示例
- 精简示例：[examples/output_example.md](examples/output_example.md)，按《SSL 2 声卡用户指南》的真实输出整理了字段结构、命名和关联关系。
- 示例内置于 skill，仅用于对齐输出结构和字段格式，不要照搬示例中的文档内容。
- 实际任务将代码和完整输出写到 `./pdf-rag-chunker/`（输出文件在 `./pdf-rag-chunker/chunk_output/`）；生成后不要一次性把完整 JSON 全部读入上下文，只抽看字段名或单条记录。