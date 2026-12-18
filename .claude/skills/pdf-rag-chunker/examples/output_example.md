# 输出示例（精简版）

本示例已内置于 skill，结构来自真实输出（《SSL 2 声卡用户指南》），但**已刻意精简**：
长文本字段被截断，仅用于对齐字段名、类型、命名规则和关联关系。
实际运行 skill 时，完整输出会生成到 `./pdf-rag-chunker/chunk_output/`。

## 目录结构

```text
chunk_output/                  # 实际任务输出到 ./pdf-rag-chunker/chunk_output/
├── text_chunks.json           # 文本/代码 chunk 列表
├── table_chunks.json          # 表格 chunk 列表
├── image_chunks.json          # 图片 chunk 列表
├── preview.md                 # 按阅读顺序的人工核对视图
├── report.json                # 统计、告警、校验结果
└── assets/
    ├── images/image_p04_01.png
    └── tables/table_p03_01.png
```

> 实际生成的 JSON 可能很长：不要一次性把完整 chunk JSON 全部读入上下文，
> 只抽看字段名、单条记录或截取前若干字符即可。

## 公共字段

三类 chunk 都包含以下字段（ID 均为确定性生成）：

```json
{
  "chunk_id": "text-0742d295-0000",
  "doc_id": "0742d2952dd0474f0bd8d913674f5b9aa991abaf71bcf84cb8851236de2ec2ed",
  "source_file": "SSL 2 声卡用户指南.pdf",
  "chunk_type": "text",
  "chunk_index": 0,
  "page_start": 2,
  "page_end": 2,
  "book_page_start": 1,
  "book_page_end": 1,
  "bbox": [[636.8, 66.0, 808.0, 90.5]],
  "bbox_details": [{"page": 2, "book_page": 1, "bbox": [636.8, 66.0, 808.0, 90.5], "kind": "heading"}],
  "heading_path": ["SSL 2 入门简介"],
  "content": "SSL 2 入门简介\n\n恭喜你入手了SSL 2 USB音频设备……",
  "embedding_text": "SSL 2 入门简介\nSSL 2 入门简介\n\n恭喜你入手了SSL 2 USB音频设备……",
  "token_count": 748,
  "content_hash": "3ad6a087c0a3dfe87811ef0f1b4358eb7a8ef26ae2887d64abbbb3e454aafea6",
  "prev_chunk_id": null,
  "next_chunk_id": "text-0742d295-0001",
  "related_chunk_ids": [],
  "parser_version": "1.0.0",
  "extraction_method": "ocr_vector_outline",
  "is_ocr": true,
  "ocr_confidence": 0.684
}
```

说明：
- `heading_path` 是标题路径数组；`embedding_text` 已在标题路径后拼接原始内容。
- 图片/表格在 `content` 原位置保留占位符：`[图: image_id]`、`[表: table_id]`。
- `chunk_index` 为全文阅读顺序；`prev_chunk_id` / `next_chunk_id` 用于相邻上下文。
- `bbox_details` 为逐块坐标信息，示例中只保留一项。

## text chunk 专属字段

```json
{
  "contains_code": false,
  "code_languages": []
}
```

示例 `related_chunk_ids` 会关联正文中出现的 image/table chunk ID。

## table chunk 专属字段

```json
{
  "table_id": "table_p03_01",
  "table_title": "SSL 2与SSL 2+简单比一比",
  "caption": "SSL 2与SSL 2+简单比一比",
  "table_html": "<table>\n  <thead>...</thead>\n  <tbody>...</tbody>\n</table>",
  "table_image_uri": "assets/tables/table_p03_01.png",
  "part_index": 1,
  "part_total": 1,
  "columns": ["功能", "SSL 2", "SSL 2+"],
  "has_printed_header": true,
  "row_count": 9,
  "source_row_start": 0,
  "source_row_end": 9,
  "context_before": "哪一个才最适合你，SSL 2还是SSL 2+？……",
  "context_after": ""
}
```

表格 `content` 首行带自指标记 `[表: table_p03_01]`，随后是表题、说明和
`行数据：` 列表（每行已拼接表头）。

## image chunk 专属字段

```json
{
  "image_id": "image_p04_01",
  "image_uri": "assets/images/image_p04_01.png",
  "caption": "",
  "context_before": "USB线缆和电源",
  "context_after": "请使用我们提供的USB线缆……",
  "ocr_text": "USB Power LED\nMONITOR MIX\n...",
  "source_xref": 39,
  "width_px": 223,
  "height_px": 623
}
```

图片 `content` 首行带自指标记 `[图: image_p04_01]`，并包含 `图内文字`、
`前文`、`后文` 等字段内容。

## preview.md / report.json

- `preview.md` 按 `chunk_index` 顺序为每个 chunk 输出标题、页码、token 数、
  字段摘要和 content，便于人工核对。
- `report.json` 顶层包含：`parser_version`、`doc_id`、`source_file`、
  `configuration`、`counts`、`document_features`、`page_analysis`、
  `token_distribution`、`overlap`、`merged_chapters`、`tables`、`table_notes`、
  `images`、`code_summary`、`excluded_halves`、`excluded_margins`、
  `filtered_assets`、`ocr`、`warnings`、`validation`、`outputs`。
  其中 `counts` 记录 text/table/image 数量，`validation.passed` 表示自动校验是否通过。
