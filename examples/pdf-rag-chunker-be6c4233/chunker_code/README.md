# KSM137 PDF RAG 分块代码

本目录代码保留用于复现 `pdf-rag-chunker-be6c4233/chunk_output/` 的全部输出。

## 解析选型

- `PyMuPDF`：直接读取 PDF 活字文本层、书签（用于标题层级）、矢量边框（用于重构 5 张表格）以及嵌入光栅图。
- `Pillow`：读取渲染图片像素尺寸及 PNG 校验。
- macOS `Vision`（通过 `swift/vision_ocr.swift` 本地编译）：仅用于识别图表内文字，不调用 VLM、不联网。
- `transformers` + `BAAI/bge-m3` tokenizer：按 embedding model tokenizer 统计 `embedding_text` token 数。

## 运行

在本目录（`pdf-rag-chunker-be6c4233/`）的上级仓库根目录下使用项目 `.venv`：

```bash
cd pdf-rag-chunker-be6c4233
../.venv/bin/python -m chunker_code --pdf ../KSM137-user-guide.pdf
```

输出固定写入 `chunk_output/`：

- `text_chunks.json` / `table_chunks.json` / `image_chunks.json`
- `preview.md`
- `report.json`
- `assets/images/{chunk_id}.png`
- `assets/tables/{chunk_id}.png`

## 处理要点

- 排除第 1 页封面和第 2 页目录；去除页眉页脚。
- 所有 chunk 唯一标识均为 `chunk_id`（`{chunk_type}-{doc_id[:8]}-{chunk_index:04d}`）。
- 第 7 页 3 张规格子表与第 9 页 2 张附件表由矢量表格线重构为 table chunk，并生成对应截图。
- 第 4 页 3 个开关曲线小图标按装饰图标过滤；其余 7 张图片作为 image chunk。
- 第 6 页“立体声录音技术”在原 PDF 中是单张光栅图片（无活字表格单元），作为 image chunk 并保留 OCR 文本与告警。
- 第 8 页脚注与第 8/9 页 3 张图没有单独印刷标题，归入父级标题路径 `规格`。
- 自动校验位于 `validate.py`，结果写入 `report.json`。
