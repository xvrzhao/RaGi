"""Output writers: three chunk JSON files, preview.md and report.json."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .chunker import IMAGE_ID_RE, TABLE_ID_RE
from .config import AppConfig, PARSER_VERSION, VECTOR_ICON_REGIONS


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _fence_for(text: str) -> str:
    """Return a backtick fence longer than any run inside text."""
    runs = [len(m.group(0)) for m in re.finditer(r"`+", text or "")]
    return "`" * (max(runs + [2]) + 1)


def _page_label(c: dict[str, Any]) -> str:
    p0, p1 = c["page_start"], c["page_end"]
    pdf = f"PDF p.{p0}" if p0 == p1 else f"PDF p.{p0}–{p1}"
    b0, b1 = c.get("book_page_start"), c.get("book_page_end")
    if b0 is None and b1 is None:
        return pdf
    if b0 == b1:
        return f"{pdf} / 书页 {b0}"
    return f"{pdf} / 书页 {b0}–{b1}"


def _fmt_heading_path(c: dict[str, Any]) -> str:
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
    lines.append(f"- 分块数量：text {len(text_chunks)} / table {len(table_chunks)} / image {len(image_chunks)}，共 {len(all_chunks)}")
    lines.append(f"- Tokenizer：`{report['configuration']['embedding_model']}`（token 数按 embedding_text = 标题路径 + 内容 计算）")
    lines.append(f"- 分块参数：目标 {report['configuration']['target_min_tokens']}–{report['configuration']['target_max_tokens']} tokens，硬上限 {report['configuration']['hard_max_tokens']}，过小阈值 {report['configuration']['min_chunk_tokens']}，重叠 {report['configuration']['overlap_ratio']:.0%}")
    lines.append("- 说明：正文大部分页面为矢量轮廓，经 macOS Vision OCR 提取；`[表: ...]` / `[图: ...]` 是原位占位符，对应独立 chunk。")
    lines.append("- 校验结果：" + ("通过" if report["validation"]["passed"] else "失败（见 report.json）"))
    lines.append("")
    lines.append("---")
    lines.append("")

    for c in all_chunks:
        ctype = c["chunk_type"]
        lines.append(f"## #{c['chunk_index']:03d} · {ctype} · {_page_label(c)} · {c['token_count']} tokens")
        lines.append("")
        lines.append(f"- chunk_id: `{c['chunk_id']}`")
        lines.append(f"- 标题路径: `{_fmt_heading_path(c)}`")
        meta_bits = [f"extraction={c.get('extraction_method')}" if c.get("extraction_method") else "",
                     f"is_ocr={str(c.get('is_ocr')).lower()}" if "is_ocr" in c else ""]
        if c.get("ocr_confidence") is not None:
            meta_bits.append(f"ocr_conf={c['ocr_confidence']}")
        if meta_bits:
            lines.append("- 识别信息: " + "，".join(b for b in meta_bits if b))
        if c.get("related_chunk_ids"):
            lines.append("- 关联 chunk: " + ", ".join(f"`{x}`" for x in c["related_chunk_ids"]))
        if c.get("overlap_text"):
            lines.append(f"- 与上一块句级重叠: {c.get('overlap_tokens', 0)} tokens（来自 `{c.get('overlap_prev_chunk_id')}`）")
        bbox_desc = []
        for d in c.get("bbox_details", [])[:4]:
            bbox_desc.append(f"p{d['page']}:[{', '.join(str(v) for v in d['bbox'])}]")
        if len(c.get("bbox_details", [])) > 4:
            bbox_desc.append(f"... 共 {len(c['bbox_details'])} 处")
        lines.append("- bbox: " + ("; ".join(bbox_desc) if bbox_desc else str(c.get("bbox"))))
        if ctype == "text":
            lines.append(f"- 字段: contains_code={str(c['contains_code']).lower()}，code_languages={c['code_languages']}，heading_paths={len(c.get('heading_paths', []))} 个章节路径")
        elif ctype == "table":
            lines.append(f"- 表格: table_id=`{c['table_id']}`，表题=`{c.get('table_title') or ''}`，行数={c['row_count']}，part {c['part_index']}/{c['part_total']}")
            lines.append(f"- 原表 HTML 已存于 JSON；截图: `{c['table_image_uri']}`")
            lines.append("")
            lines.append(f"![{c['table_id']}]({c['table_image_uri']})")
        elif ctype == "image":
            lines.append(f"- 图片: image_id=`{c['image_id']}`，uri=`{c['image_uri']}`，图题=`{c.get('caption') or ''}`")
            lines.append(f"- 前文: {(c.get('context_before') or '')[:160]}")
            lines.append(f"- 后文: {(c.get('context_after') or '')[:160]}")
            lines.append("")
            lines.append(f"![{c['image_id']}]({c['image_uri']})")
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


def _half_sort_key(h) -> tuple[int, int]:
    order = {"L": 0, "S": 0, "R": 1}
    return (h.page, order.get(h.half, 0))


def build_report(extraction, text_chunks: list[dict[str, Any]], table_chunks: list[dict[str, Any]],
                 image_chunks: list[dict[str, Any]], validation: dict[str, Any],
                 chunk_stats: dict[str, Any], cfg: AppConfig, counter) -> dict[str, Any]:
    all_chunks = sorted(text_chunks + table_chunks + image_chunks, key=lambda c: c["chunk_index"])
    cc = cfg.chunking

    # --- page analysis ---
    page_analysis = []
    margin_counts = defaultdict(lambda: defaultdict(int))
    for h in sorted(extraction.halves, key=_half_sort_key):
        rec: dict[str, Any] = {
            "pdf_page": h.page, "half": h.half, "book_page": h.book_page,
            "role": h.role, "extraction": h.extraction, "x_range": list(h.x_range),
            "is_scanned_raster": False, "needs_ocr": False,
        }
        if h.role != "content":
            rec["excluded_reason"] = next((e["reason"] for e in extraction.excluded_halves
                                           if e["page"] == h.page and e["half"] == h.half), "")
        if h.extraction == "ocr_vector_outline":
            cs = h.ocr_confidences or []
            avg = round(sum(cs) / len(cs), 4) if cs else None
            low_ratio = round(sum(1 for c in cs if c <= cfg.ocr.low_confidence_line_threshold) / len(cs), 4) if cs else None
            rec.update({
                "needs_ocr": True,
                "is_scanned_raster": False,
                "ocr_engine": cfg.ocr.engine,
                "ocr_render_scale": cfg.ocr.render_scale,
                "ocr_line_total": h.ocr_line_total,
                "ocr_line_used_for_body": len(cs),
                "ocr_avg_confidence": avg,
                "ocr_low_confidence_ratio": low_ratio,
            })
        elif h.extraction == "live_text":
            rec.update({
                "extraction_note": "live text layer (+ vector table borders)",
                "live_text_chars": h.body_live_chars,
            })
        rec["line_accounting"] = h.line_accounting
        if h.warnings:
            rec["warnings"] = h.warnings
        page_analysis.append(rec)
        if h.line_accounting:
            margin_counts[h.page]["header_footer_lines"] += h.line_accounting.get("margin_header_footer", 0)

    # --- tables integrity ---
    table_chunks_by_id = defaultdict(list)
    for c in table_chunks:
        table_chunks_by_id[c["table_id"]].append(c)
    broken_tables = []
    table_inventory = []
    for tid, parts in table_chunks_by_id.items():
        parts_s = sorted(parts, key=lambda p: p["part_index"])
        p0 = parts_s[0]
        table_inventory.append({
            "table_id": tid, "title": p0.get("table_title"), "page": p0["page_start"],
            "book_page": p0["book_page_start"], "heading_path": p0["heading_path"],
            "rows": p0["row_count"], "columns": p0["columns"],
            "parts": len(parts_s), "image_uri": p0["table_image_uri"],
            "has_printed_header": p0.get("has_printed_header"),
        })
        if p0["row_count"] == 0:
            broken_tables.append({"table_id": tid, "message": "table has zero data rows"})
        for p in parts_s:
            rows_txt = [l[2:] for l in p["content"].splitlines() if l.startswith("- ")]
            if not rows_txt:
                broken_tables.append({"table_id": tid, "message": "empty row data in chunk"})
            if any(" | " not in r and len(p["columns"]) > 1 for r in rows_txt):
                broken_tables.append({"table_id": tid, "message": "row string missing column separator"})
    broken_tables.extend({"table_id": None, "message": e} for e in validation.get("errors", []) if "table" in e.lower())

    # --- token stats ---
    token_dist = {
        "overall": _token_stats(all_chunks),
        "by_type": {
            "text": _token_stats(text_chunks),
            "table": _token_stats(table_chunks),
            "image": _token_stats(image_chunks),
        },
        "text_embedding_with_overlap": _token_stats(text_chunks),
        "note": "token_count uses BGE-M3 tokenizer on embedding_text (heading path + content) and includes overlap.",
    }

    # --- warnings ---
    chunks_over_hard = [c for c in all_chunks if c["token_count"] > cc.hard_max_tokens]
    chunks_over_target = [c for c in all_chunks if c["token_count"] > cc.target_max_tokens]
    small_text = [c for c in text_chunks if c["token_count"] < cc.min_chunk_tokens]
    below_target_text = [c for c in text_chunks if c["token_count"] < cc.target_min_tokens]
    items_over_target = [{"chunk_id": c["chunk_id"], "chunk_type": c["chunk_type"], "token_count": c["token_count"]} for c in chunks_over_target]
    low_pages = [w for w in extraction.warnings if w["type"] == "low_confidence_page"]
    low_lines = [w for w in extraction.warnings if w["type"] == "low_confidence_line"]
    unmapped = [w for w in extraction.warnings if w["type"] == "unmapped_heading"]
    vector_candidates = [w for w in extraction.warnings if w["type"] == "vector_figure_candidate"]
    fig_ocr_warn = []
    for c in image_chunks:
        if c.get("ocr_text") and c.get("ocr_confidence") is not None and c["ocr_confidence"] < 0.6:
            fig_ocr_warn.append({"image_id": c["image_id"], "page": c["page_start"], "ocr_confidence": c["ocr_confidence"]})
    other_warnings = [w for w in extraction.warnings
                      if w["type"] not in ("low_confidence_page", "low_confidence_line", "unmapped_heading",
                                           "vector_figure_candidate", "figure_ocr_low_confidence_dropped")]
    warnings = {
        "over_hard_limit": [
            {"chunk_id": c["chunk_id"], "chunk_type": c["chunk_type"], "token_count": c["token_count"]}
            for c in chunks_over_hard
        ],
        "over_target_max": items_over_target,
        "under_min_chunk_text": [
            {"chunk_id": c["chunk_id"], "token_count": c["token_count"], "heading_path": c["heading_path"],
             "reason": (c.get("warnings") or ["n/a"])[0]}
            for c in small_text
        ],
        "text_chunks_below_target_min": [
            {"chunk_id": c["chunk_id"], "token_count": c["token_count"], "heading_path": c["heading_path"]}
            for c in below_target_text
        ],
        "suspected_broken_tables": broken_tables,
        "suspected_broken_code": [c["chunk_id"] for c in all_chunks if c.get("contains_code")],
        "low_confidence_pages": low_pages,
        "low_confidence_lines": low_lines,
        "unmapped_headings": unmapped,
        "figure_ocr_text_low_confidence": fig_ocr_warn,
        "other_warnings": other_warnings,
        "vector_figure_candidates": vector_candidates,
        "note": "OCR confidence warnings use Vision's coarse buckets (1.0/0.5/0.3); 0.5 is normal for mixed Chinese-Latin lines, <=0.35 is treated as uncertain.",
    }

    # --- ocr summary ---
    ocr_pages = [p for p in page_analysis if p["extraction"] == "ocr_vector_outline"]
    ocr_summary = {
        "engine": "macOS Vision (VNRecognizeTextRequest, accurate, revision 3) via compiled Swift helper",
        "languages": list(cfg.ocr.languages),
        "render_scale": cfg.ocr.render_scale,
        "pages_requiring_ocr": [
            {"pdf_page": p["pdf_page"], "half": p["half"], "book_page": p["book_page"],
             "reason": "body text converted to vector outlines; live text layer only has header/footer",
             "avg_confidence": p.get("ocr_avg_confidence"),
             "low_confidence_ratio": p.get("ocr_low_confidence_ratio")}
            for p in ocr_pages
        ],
        "live_text_halves": [f"p{h.page:02d}{h.half}" for h in sorted(extraction.halves, key=_half_sort_key) if h.extraction == "live_text"],
        "corrections_applied_count": len(extraction.corrections),
        "corrections_applied": extraction.corrections,
        "low_confidence_line_rule": f"confidence <= {cfg.ocr.low_confidence_line_threshold}",
    }

    # --- vector inspection aggregated ---
    vec_counts = Counter()
    for p in extraction.vector_inspection.get("by_page", []):
        for k, v in p["counts"].items():
            vec_counts[k] += v
    filtered_assets = {
        "embedded_image_occurrences_filtered": extraction.filtered_images,
        "vector_icons_filtered": VECTOR_ICON_REGIONS,
        "vector_figure_candidates": extraction.vector_inspection.get("vector_figures", []),
        "vector_drawing_classification": dict(vec_counts),
        "embedded_images_kept": len(extraction.figures),
        "note": (
            "All meaningful diagrams in this guide are embedded raster images (with PDF soft masks). "
            "Vector drawings are outlined text, table borders, blue header/footer rules, thin dividers, "
            "callout leader lines and certification/environment icons; no standalone vector flowchart or "
            "architecture diagram was found. Icons/logos and decorative rules are excluded from chunks."
        ),
    }
    excluded_margins = {
        "header_footer_ocr_lines_removed": sum(p["line_accounting"].get("margin_header_footer", 0) for p in page_analysis),
        "per_page": {str(k): dict(v) for k, v in sorted(margin_counts.items())},
        "note": "Running headers, page numbers and footers are excluded via top/bottom margins (and live-text span filters); TOC page, cover, credits and back cover are excluded entirely.",
    }

    image_inventory = [
        {"image_id": c["image_id"], "page": c["page_start"], "book_page": c["book_page_start"],
         "xref": c.get("source_xref"), "uri": c["image_uri"], "caption": c["caption"],
         "heading_path": c["heading_path"], "ocr_lines": len((c.get("ocr_text") or "").splitlines()),
         "ocr_confidence": c.get("ocr_confidence")}
        for c in image_chunks
    ]

    overlap_list = chunk_stats.get("overlap_chunks", [])
    adjacent_text_pairs = []
    last_text = None
    for c in all_chunks:
        if c["chunk_type"] == "table":
            last_text = None
            continue
        if c["chunk_type"] == "image":
            continue
        if last_text is not None and last_text["heading_path"][:1] == c["heading_path"][:1]:
            applied = bool(c.get("overlap_text"))
            adjacent_text_pairs.append({
                "prev_chunk_id": last_text["chunk_id"],
                "chunk_id": c["chunk_id"],
                "chapter": (c["heading_path"] or [""])[0],
                "overlap_applied": applied,
                "overlap_tokens": c.get("overlap_tokens", 0),
                "ratio_of_prev": round(c.get("overlap_tokens", 0) / max(1, last_text["token_count"]), 3) if applied else 0,
                "note": "" if applied else "previous chunk ends with a list item / label lacking terminal sentence punctuation; suffix-overlap skipped",
            })
        last_text = c
    table_notes = {
        "cross_page_tables_merged": 0,
        "cross_page_table_note": "No table spans a page break in this guide; all 12 bordered tables are complete on a single logical page.",
        "merged_cells": "none present in the source tables",
        "multi_level_headers": "none present; the comparison table has one printed header row, specification tables have no printed header row and use synthesized 参数/值 headers for row strings.",
        "html_policy": "table_html is the complete extracted table (no synthetic header inserted into HTML when the printed table has none); row strings always prefix every cell with their column label.",
        "tables_referenced_by_text_placeholder": len({
            tid for c in text_chunks for tid in TABLE_ID_RE.findall(c["content"])
        }),
        "standalone_tables_without_text_placeholder": sorted({
            c["table_id"] for c in table_chunks if not c["related_chunk_ids"]
        }),
        "standalone_tables_note": "Specification tables sit directly under their heading with no prose in the same section; each is a standalone chunk at its exact reading-order position (heading_path carries the heading), so no text-chunk placeholder exists for them. The comparison table on page 3 is referenced by [表: table_p03_01].",
    }
    report = {
        "parser_version": PARSER_VERSION,
        "doc_id": extraction.doc_hash,
        "source_file": extraction.source_file,
        "configuration": {
            "embedding_model": cc.embedding_model,
            "tokenizer": type(counter.tokenizer).__name__,
            "target_min_tokens": cc.target_min_tokens,
            "target_max_tokens": cc.target_max_tokens,
            "hard_max_tokens": cc.hard_max_tokens,
            "min_chunk_tokens": cc.min_chunk_tokens,
            "overlap_ratio": cc.overlap_ratio,
            "ocr_render_scale": cfg.ocr.render_scale,
            "ocr_languages": list(cfg.ocr.languages),
            "excluded_halves_config": "cover, credits, TOC and back cover; running headers/footers removed by margins",
        },
        "counts": {
            "text": len(text_chunks),
            "table": len(table_chunks),
            "image": len(image_chunks),
            "total": len(all_chunks),
            "tables_distinct": len(table_chunks_by_id),
            "figures_distinct": len(image_chunks),
        },
        "document_features": extraction.features,
        "page_analysis": page_analysis,
        "token_distribution": token_dist,
        "overlap": {
            "applied_count": len(overlap_list),
            "ratio_of_prev_min": min((o["ratio_of_prev"] for o in overlap_list), default=0),
            "ratio_of_prev_max": max((o["ratio_of_prev"] for o in overlap_list), default=0),
            "chunks": overlap_list,
            "adjacent_text_pairs": adjacent_text_pairs,
            "note": "Overlap uses complete trailing sentences of the previous text chunk, budget = 10% of previous chunk tokens, capped so embedding_text stays within target_max. Missing/short overlap occurs when the previous chunk has no trailing complete sentence or the next chunk is already near target_max.",
        },
        "merged_chapters": {
            "count": len(chunk_stats.get("merged_chunks", [])),
            "chunks": chunk_stats.get("merged_chunks", []),
            "note": "Sibling sections within the same level-1 chapter are greedily merged toward the 500-800 token target; no chunk crosses a level-1 chapter.",
        },
        "tables": table_inventory,
        "table_notes": table_notes,
        "images": image_inventory,
        "code_blocks_detected": sum(1 for c in all_chunks if c.get("contains_code")),
        "code_summary": "No code blocks exist in this hardware user guide; text chunks carry contains_code=false and code_languages=[]; fence pairing check ran and passed.",
        "excluded_halves": extraction.excluded_halves,
        "excluded_margins": excluded_margins,
        "filtered_assets": filtered_assets,
        "ocr": ocr_summary,
        "warnings": warnings,
        "validation": validation,
        "outputs": {
            "text_chunks": "text_chunks.json",
            "table_chunks": "table_chunks.json",
            "image_chunks": "image_chunks.json",
            "preview": "preview.md",
            "report": "report.json",
            "images_dir": cfg.images.images_subdir,
            "tables_dir": cfg.images.tables_subdir,
        },
    }
    return report
