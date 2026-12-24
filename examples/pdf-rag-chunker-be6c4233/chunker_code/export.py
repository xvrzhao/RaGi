"""Writers for chunk JSONs, preview.md and report.json."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from config import AppConfig, PARSER_VERSION
from models import ExtractionResult


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fence_for(text: str) -> str:
    runs = [len(m.group(0)) for m in re.finditer(r"`+", text or "")]
    return "`" * (max(runs + [2]) + 1)


def _page_label(c: dict[str, Any]) -> str:
    p0, p1 = c["page_start"], c["page_end"]
    return f"PDF p.{p0}" if p0 == p1 else f"PDF p.{p0}–{p1}"


def _fmt_path(c: dict[str, Any]) -> str:
    return " > ".join(c.get("heading_path") or []) or "(无)"


def write_preview(output_dir: Path, text_chunks: list[dict[str, Any]], table_chunks: list[dict[str, Any]],
                  image_chunks: list[dict[str, Any]], report: dict[str, Any]) -> Path:
    all_chunks = sorted(text_chunks + table_chunks + image_chunks, key=lambda c: c["chunk_index"])
    lines: list[str] = []
    lines.append("# RAG 分块预览（人工核对用）")
    lines.append("")
    lines.append(f"- 源文件：`{report['source_file']}`")
    lines.append(f"- doc_id：`{report['doc_id']}`")
    lines.append(f"- 解析器版本：`{PARSER_VERSION}`")
    lines.append(
        f"- 分块数量：text {len(text_chunks)} / table {len(table_chunks)} / "
        f"image {len(image_chunks)}，共 {len(all_chunks)}"
    )
    lines.append(
        f"- Tokenizer：`{report['configuration']['embedding_model']}`"
        "（token 数按 embedding_text = 标题路径 + 内容 计算）"
    )
    lines.append(
        f"- 分块参数：目标 {report['configuration']['target_min_tokens']}–"
        f"{report['configuration']['target_max_tokens']} tokens，"
        f"硬上限 {report['configuration']['hard_max_tokens']}，"
        f"过小阈值 {report['configuration']['min_chunk_tokens']}，"
        f"重叠 {report['configuration']['overlap_ratio']:.0%}"
    )
    lines.append(
        "- 说明：正文来自 PDF 活字文本层；页码 1（封面）和 2（目录）不入库；"
        "`[表: {chunk_id}]` / `[图: {chunk_id}]` 是原位占位符，对应独立 chunk。"
    )
    lines.append("- 校验结果：" + ("通过" if report["validation"]["passed"] else "失败（见 report.json）"))
    lines.append("")
    lines.append("---")
    lines.append("")
    for c in all_chunks:
        ctype = c["chunk_type"]
        lines.append(f"## #{c['chunk_index']:03d} · {ctype} · {_page_label(c)} · {c['token_count']} tokens")
        lines.append("")
        lines.append(f"- chunk_id: `{c['chunk_id']}`")
        lines.append(f"- 标题路径: `{_fmt_path(c)}`")
        if c.get("related_chunk_ids"):
            lines.append("- 关联 chunk: " + ", ".join(f"`{x}`" for x in c["related_chunk_ids"]))
        if c.get("overlap_text"):
            lines.append(f"- 与上一块句级重叠: {c.get('overlap_tokens', 0)} tokens")
        if ctype == "text":
            lines.append(
                f"- 字段: contains_code={str(c['contains_code']).lower()}，"
                f"code_languages={c['code_languages']}"
            )
        elif ctype == "table":
            lines.append(
                f"- 表格: 表题=`{c.get('table_title') or ''}`，行数={c['row_count']}，"
                f"列={c.get('columns', [])}"
            )
            lines.append(f"- 原表 HTML 已存于 JSON；截图: `{c['table_image_uri']}`")
            lines.append("")
            lines.append(f"![{c['chunk_id']}]({c['table_image_uri']})")
        elif ctype == "image":
            lines.append(
                f"- 图片: uri=`{c['image_uri']}`，图题=`{c.get('caption') or ''}`，"
                f"OCR={bool(c.get('ocr_text'))}"
            )
            if c.get("context_before"):
                lines.append(f"- 前文: {c['context_before'][:160]}")
            if c.get("context_after"):
                lines.append(f"- 后文: {c['context_after'][:160]}")
            lines.append("")
            lines.append(f"![{c['chunk_id']}]({c['image_uri']})")
        lines.append("")
        lines.append(f"**content**（{c['token_count']} tokens）：")
        lines.append("")
        fence = _fence_for(c["content"])
        lines.append(fence + "text")
        lines.append(c["content"])
        lines.append(fence)
        lines.append("")
        lines.append("---")
        lines.append("")
    out = output_dir / "preview.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _token_stats(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    toks = sorted(c["token_count"] for c in chunks)
    if not toks:
        return {"count": 0}
    n = len(toks)

    def pct(p: float) -> float:
        if n == 1:
            return float(toks[0])
        k = (n - 1) * p
        lo, hi = int(math.floor(k)), int(math.ceil(k))
        return round(toks[lo] + (toks[hi] - toks[lo]) * (k - lo), 1)

    buckets = Counter()
    for t in toks:
        if t < 100:
            buckets["0-99"] += 1
        elif t < 500:
            buckets["100-499"] += 1
        elif t <= 800:
            buckets["500-800"] += 1
        elif t <= 8192:
            buckets["801-8192"] += 1
        else:
            buckets[">8192"] += 1
    return {
        "count": n,
        "min": toks[0],
        "max": toks[-1],
        "mean": round(sum(toks) / n, 1),
        "median": round(statistics.median(toks), 1),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "total": sum(toks),
        "buckets": dict(buckets),
    }


def build_report(extraction: ExtractionResult, text_chunks: list[dict[str, Any]],
                 table_chunks: list[dict[str, Any]], image_chunks: list[dict[str, Any]],
                 validation: dict[str, Any], merged_chapters: list[dict[str, Any]],
                 overlap: list[dict[str, Any]], warnings: list[str],
                 cfg: AppConfig, counter) -> dict[str, Any]:
    all_chunks = sorted(text_chunks + table_chunks + image_chunks, key=lambda c: c["chunk_index"])
    cc = cfg.chunking
    configuration = {
        "embedding_model": cc.embedding_model,
        "tokenizer": cc.embedding_model,
        "target_min_tokens": cc.target_min_tokens,
        "target_max_tokens": cc.target_max_tokens,
        "hard_max_tokens": cc.hard_max_tokens,
        "min_chunk_tokens": cc.min_chunk_tokens,
        "overlap_ratio": cc.overlap_ratio,
        "image_render_scale": cfg.layout.image_render_scale,
        "table_render_scale": cfg.layout.table_render_scale,
        "parser_version": PARSER_VERSION,
    }

    tables_inventory = []
    table_notes = []
    for c in sorted(table_chunks, key=lambda x: x["chunk_index"]):
        tables_inventory.append({
            "chunk_id": c["chunk_id"],
            "title": c.get("table_title"),
            "caption": c.get("caption"),
            "page": c["page_start"],
            "heading_path": c["heading_path"],
            "rows": c["row_count"],
            "columns": c.get("columns", []),
            "has_printed_header": c.get("has_printed_header"),
            "image_uri": c["table_image_uri"],
        })
        notes = ["printed table has no header row; column labels come from the section heading/condition text"]
        table_notes.append({"chunk_id": c["chunk_id"], "notes": notes})

    images_inventory = []
    for c in sorted(image_chunks, key=lambda x: x["chunk_index"]):
        images_inventory.append({
            "chunk_id": c["chunk_id"],
            "caption": c.get("caption"),
            "page": c["page_start"],
            "heading_path": c["heading_path"],
            "image_uri": c["image_uri"],
            "source_xref": c.get("source_xref"),
            "width_px": c.get("width_px"),
            "height_px": c.get("height_px"),
            "has_ocr_text": bool(c.get("ocr_text")),
            "ocr_text_chars": len(c.get("ocr_text") or ""),
        })

    code_chunks = [c for c in text_chunks if c.get("contains_code")]
    code_summary = {
        "contains_code_chunks": [c["chunk_id"] for c in code_chunks],
        "code_languages": sorted({lang for c in code_chunks for lang in c.get("code_languages", [])}),
    }

    dedup_warnings: list[str] = []
    for w in warnings:
        if w and w not in dedup_warnings:
            dedup_warnings.append(w)

    report = {
        "parser_version": PARSER_VERSION,
        "doc_id": extraction.doc_hash,
        "source_file": extraction.source_file,
        "configuration": configuration,
        "counts": {
            "text": len(text_chunks),
            "table": len(table_chunks),
            "image": len(image_chunks),
            "total": len(all_chunks),
        },
        "document_features": extraction.document_features,
        "page_analysis": extraction.page_analysis,
        "token_distribution": {
            "overall": _token_stats(all_chunks),
            "text": _token_stats(text_chunks),
            "table": _token_stats(table_chunks),
            "image": _token_stats(image_chunks),
        },
        "overlap": {
            "ratio": cc.overlap_ratio,
            "chunks_with_overlap": overlap,
        },
        "merged_chapters": merged_chapters,
        "tables": tables_inventory,
        "table_notes": table_notes,
        "images": images_inventory,
        "code_summary": code_summary,
        "excluded_halves": extraction.excluded_halves,
        "excluded_pages": extraction.excluded_pages,
        "excluded_margins": extraction.excluded_margins,
        "filtered_assets": extraction.filtered_assets,
        "ocr": extraction.ocr_summary,
        "warnings": dedup_warnings,
        "validation": validation,
        "outputs": {
            "text_chunks": "text_chunks.json",
            "table_chunks": "table_chunks.json",
            "image_chunks": "image_chunks.json",
            "preview": "preview.md",
            "report": "report.json",
            "image_assets": len(image_chunks),
            "table_assets": len(table_chunks),
        },
    }
    return report
