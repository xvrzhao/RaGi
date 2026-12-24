# 输出示例（精简版）

示例仅用于对齐字段名、类型、命名规则和关联关系，**已刻意精简**：
长文本字段被截断，不要照搬示例中的文档内容。

## 目录结构

```text
pdf-rag-chunker-{hash8}/       # 实际任务目录，例如 ./pdf-rag-chunker-0742d295/
├── chunker_code/               # 分块代码（必须保留，可重新运行）
└── chunk_output/
    ├── text_chunks.json        # 文本/代码 chunk 列表
    ├── table_chunks.json       # 表格 chunk 列表
    ├── image_chunks.json       # 图片 chunk 列表
    ├── preview.md              # 按阅读顺序的人工核对视图
    ├── report.json             # 统计、告警、校验结果
    └── assets/
        ├── images/image-0742d295-0008.png
        └── tables/table-0742d295-0017.png
```

> 实际生成的 JSON 可能很长：不要一次性把完整 chunk JSON 全部读入上下文，
> 只抽看字段名、单条记录或截取前若干字符即可。

## ID 与占位符约定

- 所有 chunk 只使用 `chunk_id` 作为唯一标识符，不再有文档内短 ID。
- `chunk_id` 格式为 `{chunk_type}-{doc_id[:8]}-{chunk_index:04d}`，例如
  `text-0742d295-0000`、`table-0742d295-0017`、`image-0742d295-0008`。
- text 中的占位符为 `[表: {chunk_id}]`、`[图: {chunk_id}]`；table/image
  chunk 内容首行也使用自己的 `chunk_id` 作为自指标记。
- 素材文件按 `chunk_id` 命名：
  - 图片：`assets/images/{chunk_id}.png`
  - 表格截图：`assets/tables/{chunk_id}.png`

## 公共字段

三类 chunk 都包含以下字段：

```json
{
  "chunk_id": "text-0742d295-0000",
  "doc_id": "0742d2952dd0474f0bd8d913674f5b9aa991abaf71bcf84cb8851236de2ec2ed",
  "source_file": "示例文档.pdf",
  "chunk_type": "text",
  "chunk_index": 0,
  "page_start": 2,
  "page_end": 2,
  "book_page_start": 1,
  "book_page_end": 1,
  "bbox": [[636.8, 66.0, 808.0, 90.5]],
  "bbox_details": [{"page": 2, "book_page": 1, "bbox": [636.8, 66.0, 808.0, 90.5], "kind": "heading"}],
  "heading_path": ["入门简介"],
  "content": "入门简介\n\n恭喜你入手了……",
  "embedding_text": "入门简介\n入门简介\n\n恭喜你入手了……",
  "token_count": 748,
  "content_hash": "3ad6a087c0a3dfe87811ef0f1b4358eb7a8ef26ae2887d64abbbb3e454aafea6",
  "prev_chunk_id": null,
  "next_chunk_id": "text-0742d295-0001",
  "related_chunk_ids": [],
  "parser_version": "1.0.0",
  "extraction_method": "live_text",
  "is_ocr": false,
  "ocr_confidence": null
}
```

说明：
- `heading_path` 是标题路径数组；`embedding_text` 已在标题路径后拼接原始内容。
- 图片/表格在 `content` 原位置保留占位符：`[图: {chunk_id}]`、`[表: {chunk_id}]`。
- `chunk_index` 为全文阅读顺序；`prev_chunk_id` / `next_chunk_id` 用于相邻上下文。
- `bbox_details` 为逐块坐标信息，示例中只保留一项。

## text chunk 专属字段

```json
{
  "contains_code": false,
  "code_languages": []
}
```

示例 `related_chunk_ids` 直接关联正文中出现的 image/table chunk_id，例如
`["image-0742d295-0008", "table-0742d295-0017"]`。

## table chunk 专属字段

```json
{
  "table_title": "示例参数表",
  "caption": "示例参数表",
  "table_html": "<table>\n  <thead>...</thead>\n  <tbody>...</tbody>\n</table>",
  "table_image_uri": "assets/tables/table-0742d295-0017.png",
  "columns": ["参数", "值"],
  "has_printed_header": true,
  "row_count": 9,
  "context_before": "参数说明……",
  "context_after": ""
}
```

表格 `content` 首行带自指标记 `[表: table-0742d295-0017]`，随后是表题、说明和
`行数据：` 列表（每行已拼接表头）。

超过硬上限的表格会拆成多个独立 table chunk：每个分片有自己的 `chunk_id` 和
`assets/tables/{chunk_id}.png` 截图副本，文本原位置按顺序放多个相邻的
`[表: {chunk_id}]` 占位符，不再输出文档内短 ID、分片序号或原始行范围字段。

## image chunk 专属字段

```json
{
  "image_uri": "assets/images/image-0742d295-0008.png",
  "caption": "",
  "context_before": "连接线缆和电源",
  "context_after": "请使用随附的线缆……",
  "ocr_text": "Power LED\nMONITOR MIX\n...",
  "source_xref": 39,
  "width_px": 223,
  "height_px": 623
}
```

图片 `content` 首行带自指标记 `[图: image-0742d295-0008]`，并包含 `图内文字`、
`前文`、`后文` 等字段内容。图片文件保存为 `assets/images/image-0742d295-0008.png`。

## preview.md / report.json

- `preview.md` 按 `chunk_index` 顺序为每个 chunk 输出标题、页码、token 数、
  字段摘要和 content，便于人工核对。
- `report.json` 顶层包含：`parser_version`、`doc_id`、`source_file`、
  `configuration`、`counts`、`document_features`、`page_analysis`、
  `token_distribution`、`overlap`、`merged_chapters`、`tables`、`table_notes`、
  `images`、`code_summary`、`excluded_halves`、`excluded_margins`、
  `filtered_assets`、`ocr`、`warnings`、`validation`、`outputs`。
  其中 `counts` 记录 text/table/image 数量，`validation.passed` 表示自动校验是否通过；
  表格/图片报告项使用 `chunk_id` 标识。
