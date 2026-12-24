"""PDF layout extraction for KSM137-user-guide.pdf.

The PDF has a normal live text layer on every content page, a single column,
bookmarks matching printed headings, vector-ruled tables and embedded raster
figures.  Extraction:

* skips the cover and the table-of-contents page;
* removes running headers/footers and table cell text from body flow;
* clusters spans into visual lines (merging bullet/number markers with text);
* rebuilds headings from bookmarks + font size and assigns heading paths;
* reconstructs vector tables and embedded figures as separate blocks;
* associates printed figure captions placed directly below a figure.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz

from config import (
    AppConfig,
    DOC_TITLE,
    EXCLUDED_PAGES,
    FILTERED_EMBEDDED_IMAGES,
    TABLE_COLUMNS,
    resolve_heading_path_override,
)
from figures import extract_figures
from models import Block, ExtractionResult, FigureData, TableData
from ocr import VisionOCR
from rendering import normalize_inline, normalize_text
from tables import TableExtraction, detect_tables
from token_utils import join_lines


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_heading(text: str) -> str:
    s = (text or "").replace("\xa0", " ").replace("\u200b", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


@dataclass
class _TOCEntry:
    level: int
    title: str
    norm: str
    page: int


@dataclass
class _VisualLine:
    page: int
    bbox: tuple[float, float, float, float]
    text: str
    size: float
    block_id: int


def _parse_toc(doc: "fitz.Document") -> tuple[list[_TOCEntry], dict[int, list[_TOCEntry]]]:
    entries: list[_TOCEntry] = []
    by_page: dict[int, list[_TOCEntry]] = defaultdict(list)
    for level, title, page in doc.get_toc():
        norm = _norm_heading(title)
        if not norm:
            continue
        entry = _TOCEntry(level=int(level), title=norm, norm=norm, page=int(page))
        entries.append(entry)
        by_page[entry.page].append(entry)
    return entries, by_page


def _match_heading(text: str, page_no: int, size: float,
                   by_page: dict[int, list[_TOCEntry]]) -> Optional[_TOCEntry]:
    if size < 11.5:
        return None
    norm = _norm_heading(text)
    for entry in by_page.get(page_no, []):
        if entry.norm == norm:
            return entry
    return None


def _build_visual_lines(page, page_no: int, table_rects: list[tuple[float, float, float, float]],
                        cfg: AppConfig) -> tuple[list[_VisualLine], dict[str, int]]:
    """Cluster text spans into visual lines, removing margins/tables/decorations."""
    spans: list[dict[str, Any]] = []
    counts = {
        "header_footer_lines": 0,
        "table_lines": 0,
        "tiny_decorative_spans": 0,
        "body_spans": 0,
    }
    text_dict = page.get_text("dict")
    for bi, b in enumerate(text_dict["blocks"]):
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            for s in ln["spans"]:
                raw = s["text"]
                if not raw.strip():
                    continue
                bb = s["bbox"]
                cx = (bb[0] + bb[2]) / 2
                cy = (bb[1] + bb[3]) / 2
                clean = raw.strip()
                if (cy < cfg.layout.header_bottom_pt or cy > cfg.layout.footer_top_pt
                        or clean == "Shure Incorporated" or re.fullmatch(r"\d+/10", clean)):
                    counts["header_footer_lines"] += 1
                    continue
                if any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in table_rects):
                    counts["table_lines"] += 1
                    continue
                if clean in ("®", "™") and float(s["size"]) < 6.5:
                    counts["tiny_decorative_spans"] += 1
                    continue
                spans.append({
                    "page": page_no,
                    "bbox": tuple(float(v) for v in bb),
                    "text": raw,
                    "size": float(s["size"]),
                    "block_id": bi,
                })
                counts["body_spans"] += 1

    spans.sort(key=lambda sp: ((sp["bbox"][1] + sp["bbox"][3]) / 2, sp["bbox"][0]))
    clusters: list[list[dict[str, Any]]] = []
    for sp in spans:
        if not clusters:
            clusters.append([sp])
            continue
        cur = clusters[-1]
        cy0 = min(x["bbox"][1] for x in cur)
        cy1 = max(x["bbox"][3] for x in cur)
        sy0, sy1 = sp["bbox"][1], sp["bbox"][3]
        overlap = max(0.0, min(cy1, sy1) - max(cy0, sy0))
        min_h = max(1e-6, min(cy1 - cy0, sy1 - sy0))
        cc = (cy0 + cy1) / 2
        sc = (sy0 + sy1) / 2
        if overlap >= 0.45 * min_h or abs(cc - sc) <= 1.5:
            cur.append(sp)
        else:
            clusters.append([sp])

    lines: list[_VisualLine] = []
    for cluster in clusters:
        cluster.sort(key=lambda sp: sp["bbox"][0])
        text = ""
        prev_x1: Optional[float] = None
        for sp in cluster:
            piece = sp["text"].replace("\xa0", " ").replace("\u200b", "")
            x0, x1 = sp["bbox"][0], sp["bbox"][2]
            if (text and prev_x1 is not None and x0 - prev_x1 > 1.5
                    and not text.endswith((" ", "\n")) and not piece.startswith(" ")):
                text += " "
            text += piece
            prev_x1 = x1
        text = normalize_inline(text)
        if not text:
            continue
        # Make sure bullet / numbered list markers separated from text stay legible.
        text = re.sub(r"^•\s*", "• ", text)
        bbox = (
            min(sp["bbox"][0] for sp in cluster),
            min(sp["bbox"][1] for sp in cluster),
            max(sp["bbox"][2] for sp in cluster),
            max(sp["bbox"][3] for sp in cluster),
        )
        size = max(sp["size"] for sp in cluster)
        # Prefer the block id of the largest span (main text), not the marker.
        main_sp = max(cluster, key=lambda sp: (sp["size"], len(sp["text"])))
        lines.append(_VisualLine(
            page=page_no,
            bbox=bbox,
            text=text,
            size=size,
            block_id=int(main_sp["block_id"]),
        ))
    lines.sort(key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    return lines, counts


def _assign_captions(figures: list[FigureData], lines: list[_VisualLine]) -> set[int]:
    used: set[int] = set()
    for fig in figures:
        fx0, fy0, fx1, fy1 = fig.bbox
        fcx = (fx0 + fx1) / 2
        candidates = []
        for idx, ln in enumerate(lines):
            if idx in used:
                continue
            if ln.size > 12.0 or ln.bbox[1] < fy1 + 0.5 or ln.bbox[1] > fy1 + 30.0:
                continue
            lcx = (ln.bbox[0] + ln.bbox[2]) / 2
            if abs(lcx - fcx) <= 45.0:
                candidates.append((ln.bbox[1], idx, ln))
        if candidates:
            candidates.sort(key=lambda t: t[0])
            _, idx, ln = candidates[0]
            fig.caption = ln.text
            used.add(idx)
    return used


def _table_data_from_extraction(ext: TableExtraction) -> TableData:
    return TableData(
        title="",
        caption="",
        columns=[],
        data_rows=[list(r) for r in ext.flat_rows],
        table_html=ext.table_html,
        page=ext.page,
        bbox=ext.bbox,
        png_bytes=ext.png_bytes,
        width_px=ext.width_px,
        height_px=ext.height_px,
    )


def extract_document(pdf_path: Path, cfg: AppConfig, ocr: VisionOCR) -> ExtractionResult:
    doc = fitz.open(str(pdf_path))
    doc_hash = sha256_file(pdf_path)
    source_file = pdf_path.name
    toc_entries, toc_by_page = _parse_toc(doc)

    page_analysis: list[dict[str, Any]] = []
    excluded_pages: list[dict[str, Any]] = []
    excluded_margins: list[dict[str, Any]] = []
    filtered_assets: list[dict[str, Any]] = []
    warnings: list[str] = []
    all_blocks: list[Block] = []
    all_figures: list[FigureData] = []
    total_tables = 0
    page_counts: dict[int, dict[str, int]] = {}
    ocr_figures_with_text = 0
    ocr_figures_attempted = 0

    for page_no in range(1, doc.page_count + 1):
        if page_no in EXCLUDED_PAGES:
            reason = EXCLUDED_PAGES[page_no]
            excluded_pages.append({"page": page_no, "reason": reason})
            page_analysis.append({
                "pdf_page": page_no,
                "book_page": page_no,
                "role": "front_cover" if page_no == 1 else "toc",
                "excluded_reason": reason,
                "extraction": "excluded",
                "live_text_chars": 0,
                "line_accounting": {"header_footer_lines": 0, "body_lines": 0,
                                    "table_lines": 0, "caption_lines": 0},
            })
            excluded_margins.append({"page": page_no, "header_footer_lines": 0})
            continue

        page = doc[page_no - 1]
        table_exts = detect_tables(doc, page_no, cfg.layout)
        total_tables += len(table_exts)
        table_rects = [t.bbox for t in table_exts]
        table_blocks = [Block(kind="table", page=page_no, bbox=t.bbox,
                              table=_table_data_from_extraction(t)) for t in table_exts]

        figures, filtered = extract_figures(doc, page_no, cfg.layout, ocr, cfg.ocr)
        filtered_assets.extend(filtered)
        for fig in figures:
            ocr_figures_attempted += 1
            if fig.ocr_text:
                ocr_figures_with_text += 1
        all_figures.extend(figures)
        figure_blocks = [Block(kind="figure", page=page_no, bbox=f.bbox, figure=f) for f in figures]

        lines, counts = _build_visual_lines(page, page_no, table_rects, cfg)
        caption_idxs = _assign_captions(figures, lines)

        # Combine the two-line document title into one heading line.
        line_by_y = sorted(range(len(lines)), key=lambda i: (lines[i].bbox[1], lines[i].bbox[0]))
        consumed: set[int] = set(caption_idxs)
        combined_title_idx: Optional[int] = None
        for a_pos in range(len(line_by_y) - 1):
            ia, ib = line_by_y[a_pos], line_by_y[a_pos + 1]
            if ia in consumed or ib in consumed:
                continue
            la, lb = lines[ia], lines[ib]
            if la.size >= 20 and lb.size >= 20 and lb.bbox[1] - la.bbox[1] < 35:
                combined = _norm_heading(la.text + " " + lb.text)
                entry = _match_heading(combined, page_no, la.size, toc_by_page)
                if entry is not None:
                    merged_line = _VisualLine(
                        page=page_no,
                        bbox=(min(la.bbox[0], lb.bbox[0]), min(la.bbox[1], lb.bbox[1]),
                              max(la.bbox[2], lb.bbox[2]), max(la.bbox[3], lb.bbox[3])),
                        text=entry.title,
                        size=max(la.size, lb.size),
                        block_id=la.block_id,
                    )
                    lines[ia] = merged_line
                    consumed.add(ib)
                    combined_title_idx = ia
                    break

        text_blocks: list[Block] = []
        paragraph_lines: list[_VisualLine] = []
        paragraph_key: Optional[tuple[int, int]] = None
        paragraph_count = 0
        list_item_count = 0
        heading_count = 0

        def flush_paragraph() -> None:
            nonlocal paragraph_lines, paragraph_key, paragraph_count
            if not paragraph_lines:
                return
            widths = [l.bbox[2] - l.bbox[0] for l in paragraph_lines]
            if len(paragraph_lines) > 1 and max(widths) < 300:
                # Deliberate short lines (e.g. address block), not wrapped prose.
                text = "\n".join(l.text for l in paragraph_lines)
            else:
                text = paragraph_lines[0].text
                for nxt in paragraph_lines[1:]:
                    text = join_lines(text, nxt.text)
            bbox = (
                min(l.bbox[0] for l in paragraph_lines),
                min(l.bbox[1] for l in paragraph_lines),
                max(l.bbox[2] for l in paragraph_lines),
                max(l.bbox[3] for l in paragraph_lines),
            )
            text_blocks.append(Block(
                kind="paragraph", page=page_no, bbox=bbox, text=normalize_text(text),
                source="live_text",
            ))
            paragraph_lines = []
            paragraph_key = None
            paragraph_count += 1

        for i in sorted(range(len(lines)), key=lambda k: (lines[k].bbox[1], lines[k].bbox[0])):
            if i in consumed:
                continue
            ln = lines[i]
            heading_entry = _match_heading(ln.text, page_no, ln.size, toc_by_page)
            if heading_entry is not None:
                flush_paragraph()
                text_blocks.append(Block(
                    kind="heading", page=page_no, bbox=ln.bbox,
                    text=heading_entry.title, heading_level=heading_entry.level,
                    source="live_text",
                ))
                heading_count += 1
                continue
            if ln.text.startswith(("• ", "•")) or re.match(r"^\d+\.\s", ln.text):
                flush_paragraph()
                text_blocks.append(Block(
                    kind="list_item", page=page_no, bbox=ln.bbox, text=ln.text,
                    source="live_text",
                ))
                list_item_count += 1
                continue
            key = (page_no, ln.block_id)
            if paragraph_key is not None and key != paragraph_key:
                flush_paragraph()
            paragraph_key = key
            paragraph_lines.append(ln)
        flush_paragraph()

        page_counts[page_no] = {
            "header_footer_lines": counts["header_footer_lines"],
            "body_lines": heading_count + list_item_count + paragraph_count,
            "table_lines": counts["table_lines"],
            "caption_lines": len(caption_idxs),
            "filtered_inline_images": len(filtered),
        }

        all_blocks.extend(text_blocks)
        all_blocks.extend(table_blocks)
        all_blocks.extend(figure_blocks)

        page_analysis.append({
            "pdf_page": page_no,
            "book_page": page_no,
            "role": "content",
            "extraction": "live_text",
            "live_text_chars": len(page.get_text("text")),
            "line_accounting": {
                "header_footer_lines": counts["header_footer_lines"],
                "body_lines": heading_count + list_item_count + paragraph_count,
                "table_lines": counts["table_lines"],
                "caption_lines": len(caption_idxs),
            },
            "tables_detected": len(table_exts),
            "figures_detected": len(figures),
            "filtered_inline_images": len(filtered),
        })
        excluded_margins.append({
            "page": page_no,
            "header_footer_lines": counts["header_footer_lines"],
            "removed_header_footer_text": ["Shure Incorporated", f"{page_no}/{doc.page_count}"],
        })

    # Sort reading order: page -> top -> left.
    all_blocks.sort(key=lambda b: (b.page, b.bbox[1], b.bbox[0]))

    # First pass: heading paths for heading blocks.
    stack: list[tuple[int, str]] = []
    for b in all_blocks:
        if b.kind != "heading":
            continue
        level = b.heading_level or 1
        stack = [item for item in stack if item[0] < level]
        stack.append((level, b.text))
        b.heading_path = [title for _, title in stack]

    # Second pass: assign paths to non-heading blocks.
    current_path: list[str] = []
    for i, b in enumerate(all_blocks):
        if b.kind == "heading":
            current_path = list(b.heading_path)
            continue
        override = resolve_heading_path_override(b.page, b.bbox)
        if override is not None:
            b.heading_path = list(override)
            continue
        assigned = list(current_path)
        if current_path and b.kind in ("figure", "table"):
            next_heading = next(
                (x for x in all_blocks[i + 1:] if x.kind == "heading" and x.page == b.page),
                None,
            )
            if next_heading is not None:
                np = next_heading.heading_path
                if len(np) > len(current_path) and np[:len(current_path)] == current_path:
                    assigned = list(np)
        b.heading_path = assigned

    # Fill table titles/columns now that heading paths are known.
    for b in all_blocks:
        if b.kind != "table" or b.table is None:
            continue
        leaf = b.heading_path[-1] if b.heading_path else ""
        title = leaf or "未命名表格"
        columns = TABLE_COLUMNS.get(title)
        if columns is None:
            n_cols = len(b.table.data_rows[0]) if b.table.data_rows else 0
            columns = [f"列{i + 1}" for i in range(n_cols)] if n_cols else ["值"]
            warnings.append(f"page {b.page} table under heading {leaf!r} has no profile columns; used generic labels")
        if len(columns) != (len(b.table.data_rows[0]) if b.table.data_rows else len(columns)):
            warnings.append(
                f"page {b.page} table {title!r}: column count {len(columns)} does not match grid width"
            )
        b.table.title = title
        b.table.caption = title
        b.table.columns = list(columns)

    # Context before/after: nearest paragraph/list item in the same section.
    def _truncate_context(text: str, limit: int = 320) -> str:
        text = normalize_inline(text)
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + "…"

    for i, b in enumerate(all_blocks):
        if b.kind not in ("table", "figure"):
            continue
        before = ""
        for j in range(i - 1, -1, -1):
            nb = all_blocks[j]
            if nb.kind in ("paragraph", "list_item") and nb.heading_path == b.heading_path:
                before = _truncate_context(nb.text)
                break
        after = ""
        for j in range(i + 1, len(all_blocks)):
            nb = all_blocks[j]
            if nb.kind in ("paragraph", "list_item") and nb.heading_path == b.heading_path:
                after = _truncate_context(nb.text)
                break
        if b.kind == "table" and b.table is not None:
            b.table.context_before = before
            b.table.context_after = after
        elif b.kind == "figure" and b.figure is not None:
            b.figure.context_before = before
            b.figure.context_after = after

    # Warnings for intentional document-profile decisions.
    warnings.insert(0, "Page 1 excluded: front cover (non-content).")
    warnings.insert(1, "Page 2 excluded: table of contents (removed per spec).")
    if filtered:
        warnings.append(
            f"Filtered {len(filtered)} inline icon/decoration image(s) on page 4 "
            "(low-frequency switch response glyphs) from figure chunks."
        )
    for fig in all_figures:
        if fig.page == 6 and fig.bbox[1] > 620:
            warnings.append(
                "Page 6 stereo recording techniques are printed as a single raster table image "
                "without live text cells; treated as an image chunk (OCR text retained)."
            )
        if fig.ocr_text and len(fig.ocr_text) > 400:
            warnings.append(
                f"Figure on page {fig.page} OCR text is long ({len(fig.ocr_text)} chars); review if noisy."
            )
    if any(b.kind == "paragraph" and b.page == 8 and b.bbox[1] >= 450 for b in all_blocks) or any(
        b.kind == "figure" and b.page in (8, 9) for b in all_blocks
    ):
        warnings.append(
            "Footnotes and the three diagrams after the specification entries have no printed "
            "heading; assigned to the parent heading path ['规格']."
        )
    if ocr.error:
        warnings.append(f"Figure OCR disabled/failed: {ocr.error}")

    # Remove the document-title heading block from chunkable blocks (title only).
    blocks = [b for b in all_blocks if not (b.kind == "heading" and b.text == DOC_TITLE)]

    document_features = {
        "page_count": doc.page_count,
        "title": (doc.metadata or {}).get("title", ""),
        "creator": (doc.metadata or {}).get("creator", ""),
        "has_bookmarks": len(toc_entries) > 0,
        "toc_entry_count": len(toc_entries),
        "text_layer": True,
        "scanned_document": False,
        "double_column": False,
        "language": "zh-CN / en",
        "tables_detected": total_tables,
        "figures_detected": len(all_figures),
        "filtered_inline_images": len(filtered_assets),
    }

    ocr_summary = {
        "engine": cfg.ocr.engine,
        "body_pages_ocrd": [],
        "body_text_source": "live PDF text layer",
        "figure_images_attempted": ocr_figures_attempted,
        "figure_images_with_text": ocr_figures_with_text,
        "languages": list(cfg.ocr.languages),
        "note": "Vision OCR is only used to read text inside raster figures; body pages use live text.",
    }

    doc.close()
    return ExtractionResult(
        pdf_path=str(pdf_path),
        source_file=source_file,
        doc_hash=doc_hash,
        blocks=blocks,
        page_analysis=page_analysis,
        excluded_pages=excluded_pages,
        excluded_halves=[],
        excluded_margins=excluded_margins,
        document_features=document_features,
        filtered_assets=filtered_assets,
        warnings=warnings,
        ocr_summary=ocr_summary,
        figure_count=len(all_figures),
        table_count=total_tables,
    )
