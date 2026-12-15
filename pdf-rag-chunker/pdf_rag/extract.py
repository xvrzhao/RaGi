"""Layout-aware extraction for the SSL 2 user guide.

For every logical page half we:
  * use live text where the PDF has a real text layer (overview + specs pages),
  * render + OCR where the body has been converted to vector outlines,
  * reconstruct headings, paragraphs, lists, tables, figures and captions,
  * place every element into reading order (two-page spreads, column dividers),
  * carry a heading stack so each block knows its heading_path.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import pymupdf as fitz

from .config import (
    EXCLUDED_HALF_REASONS,
    FILTERED_EMBEDDED_IMAGES,
    HEADING_TREE,
    LIVE_HALVES,
    PAGE_ROLES,
    PARSER_VERSION,
    VECTOR_ICON_REGIONS,
    AppConfig,
)
from .figures import (
    book_page_for,
    collect_embedded_image_inventory,
    embedded_occurrences,
    extract_image_png,
    inspect_vector_graphics,
    vector_icon_regions,
)
from .models import Block, FigureData, Line, PageHalfResult, TableData
from .ocr import VisionOCR
from .tables import (
    LiveSpan,
    extract_live_tables,
    render_table_crop,
    span_is_bold,
)
from .token_utils import (
    apply_ocr_corrections,
    join_lines,
    normalize_heading_key,
)

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

BULLET_RE = re.compile(r"^[•·▪●◦]\s*")
DASH_BULLET_RE = re.compile(r"^[-–—]\s*(?=\S)")
NUMBERED_RE = re.compile(r"^\d{1,2}\.\s+")
KV_RE = re.compile(r"^[^。！？]{1,28}[:：]")
TERMINAL = ("。", "！", "？", ".", "!", "?", "）", ")", "」", "』", "】", "》", "”", "’")
CONT_END = ("，", ",", "、", "；", ";", "：", ":", "—", "-", "/", "（", "(", "「", "《")


def is_bullet_start(text: str) -> bool:
    t = text.strip()
    return bool(BULLET_RE.match(t) or DASH_BULLET_RE.match(t))


def is_numbered_start(text: str) -> bool:
    return bool(NUMBERED_RE.match(text.strip()))


def is_list_marker(text: str) -> bool:
    return is_bullet_start(text) or is_numbered_start(text)


def is_kv_line(text: str) -> bool:
    t = text.strip()
    if not KV_RE.match(t) or len(t) > 90:
        return False
    label = re.split(r"[:：]", t, maxsplit=1)[0]
    if len(label) > 20 or any(ch in label for ch in "。！？"):
        return False
    return True


def _norm_bullet_text(text: str) -> str:
    t = text.replace("\t", " ")
    t = re.sub(r"^[•·▪●◦]\s*", "• ", t.strip())
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


# ---------------------------------------------------------------------------
# Canonical headings
# ---------------------------------------------------------------------------

def _build_heading_maps() -> tuple[dict[str, tuple[int, str]], list[str]]:
    exact: dict[str, tuple[int, str]] = {}
    for lvl, title in HEADING_TREE:
        exact[normalize_heading_key(title)] = (lvl, title)
    return exact, list(exact.keys())


HEADING_EXACT, HEADING_KEYS = _build_heading_maps()


def match_canonical_heading(text: str) -> Optional[tuple[int, str]]:
    key = normalize_heading_key(text)
    if not key:
        return None
    if key in HEADING_EXACT:
        return HEADING_EXACT[key]
    return None


def fuzzy_canonical_heading(text: str, cutoff: float = 0.88) -> Optional[tuple[int, str]]:
    key = normalize_heading_key(text)
    if len(key) < 3:
        return None
    hit = difflib.get_close_matches(key, HEADING_KEYS, n=1, cutoff=cutoff)
    if hit:
        return HEADING_EXACT[hit[0]]
    return None


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    doc_hash: str
    source_file: str
    features: dict[str, Any]
    blocks: list[Block]
    tables: dict[str, TableData]
    figures: dict[str, FigureData]
    halves: list[PageHalfResult]
    filtered_images: list[dict[str, Any]]
    vector_inspection: dict[str, Any]
    warnings: list[dict[str, Any]]
    corrections: list[dict[str, Any]]
    excluded_halves: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Document feature analysis
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_document_features(doc: "fitz.Document", pdf_path: Path) -> dict[str, Any]:
    pages = []
    total_images = 0
    for i, page in enumerate(doc):
        text = page.get_text("text")
        body_chars = len(re.sub(r"\s+", "", text))
        imgs = page.get_images(full=True)
        total_images += len(imgs)
        draws = page.get_drawings()
        is_spread = page.rect.width >= 800
        pages.append({
            "pdf_page": i + 1,
            "width_pt": round(page.rect.width, 1),
            "height_pt": round(page.rect.height, 1),
            "is_spread": is_spread,
            "rotation": page.rotation,
            "live_text_chars": body_chars,
            "image_objects": len(imgs),
            "drawing_objects": len(draws),
            "book_pages": (
                [None] if not is_spread
                else [book_page_for(i + 1, "L"), book_page_for(i + 1, "R")]
            ),
        })
    toc = doc.get_toc(simple=True)
    fonts = set()
    for pno in (3, 12, 13):
        if pno <= doc.page_count:
            for f in doc[pno - 1].get_fonts(full=True):
                fonts.add(f[3])
    return {
        "file_name": pdf_path.name,
        "file_size_bytes": pdf_path.stat().st_size,
        "page_count": doc.page_count,
        "metadata": dict(doc.metadata or {}),
        "is_encrypted": bool(doc.is_encrypted),
        "pdf_bookmarks": len(toc),
        "has_pdf_outline": len(toc) > 0,
        "is_scanned_raster": False,
        "body_text_note": (
            "Not a raster scan. Most pages are vector-outlined (fill-path glyphs) with only "
            "running headers/footers in the live text layer; pages 3(R), 12 and 13(L) carry "
            "live body text. OCR is applied to the outlined pages."
        ),
        "spread_layout": "2-up spreads (1190.6 x 841.9 pt) except the 595.3 x 841.9 pt cover",
        "two_column_pages": ["pdf 5 left (Mac/Windows install steps)", "pdf 6 left (Pro Tools / Ableton Live Lite)"],
        "live_text_halves": sorted(f"{p}{h}" for p, h in LIVE_HALVES),
        "fonts_seen_live_pages": sorted(fonts),
        "table_count_expected": 12,
        "embedded_image_occurrences": total_images,
        "pages": pages,
    }


# ---------------------------------------------------------------------------
# Live text helpers
# ---------------------------------------------------------------------------

def get_live_spans(page: "fitz.Page", page_no: int, half: str, xlo: float, xhi: float,
                   cfg: AppConfig) -> list[LiveSpan]:
    spans: list[LiveSpan] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for s in line.get("spans", []):
                text = s.get("text", "")
                if not text.strip():
                    continue
                bbox = s["bbox"]
                cx = (bbox[0] + bbox[2]) / 2.0
                cy = (bbox[1] + bbox[3]) / 2.0
                if not (xlo <= cx < xhi):
                    continue
                if cy < cfg.layout.page_top_margin_pt or cy > cfg.layout.page_bottom_margin_pt:
                    continue
                font = s.get("font", "")
                flags = int(s.get("flags", 0) or 0)
                raw_color = s.get("color")
                if isinstance(raw_color, (tuple, list)):
                    color = tuple(raw_color)
                elif raw_color is None:
                    color = None
                else:
                    color = (int(raw_color),)
                spans.append(LiveSpan(
                    text=text,
                    bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    font=font,
                    size=float(s.get("size", 0.0)),
                    bold=span_is_bold(font, flags),
                    color=color,
                ))
    spans.sort(key=lambda s: (round(s.cy, 1), s.bbox[0]))
    return spans


def _clean_live_line_text(text: str) -> str:
    t = text.replace("\t", " ")
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def spans_to_live_lines(spans: list[LiveSpan], page_no: int, half: str,
                        book_page: Optional[int]) -> list[Line]:
    """Group live spans into visual lines (multi-span cells merged)."""
    ordered = sorted(spans, key=lambda s: (s.cy, s.bbox[0]))
    groups: list[list[LiveSpan]] = []
    for s in ordered:
        placed = False
        for g in groups:
            gy = sum((x.bbox[1] + x.bbox[3]) / 2 for x in g) / len(g)
            gx0, gx1 = min(x.bbox[0] for x in g), max(x.bbox[2] for x in g)
            # same visual line if vertically close and horizontally near/overlapping
            if abs(s.cy - gy) <= 3.6 and s.bbox[0] <= gx1 + 35 and s.bbox[2] >= gx0 - 35:
                g.append(s)
                placed = True
                break
        if not placed:
            groups.append([s])
    lines: list[Line] = []
    for g in groups:
        g = sorted(g, key=lambda s: s.bbox[0])
        # bullet marker may be its own span at line start
        marker = ""
        body = g
        if g and g[0].text.strip() in {"•", "·", "▪", "●"}:
            marker = "• "
            body = g[1:]
        text = ""
        for s in body:
            if not text:
                text = s.text
            else:
                if text.endswith((" ", "\t")) or s.text.startswith((" ", "\t")):
                    text = text.rstrip() + " " + s.text.lstrip()
                else:
                    text = join_lines(text, s.text)
        text = _norm_bullet_text(marker + text)
        if not text:
            continue
        bbox = (min(s.bbox[0] for s in g), min(s.bbox[1] for s in g),
                max(s.bbox[2] for s in g), max(s.bbox[3] for s in g))
        main = max(body or g, key=lambda s: len(s.text.strip()))
        bold_chars = sum(len(s.text.strip()) for s in (body or g) if s.bold)
        all_chars = sum(len(s.text.strip()) for s in (body or g)) or 1
        lines.append(Line(
            text=text, raw_text=text, bbox=bbox, page=page_no, half=half, source="live",
            confidence=None, font_size=main.size, font=main.font,
            bold=(bold_chars / all_chars >= 0.5), color=main.color, book_page=book_page,
            ink_dark=None, ink_stroke=None,
        ))
    lines.sort(key=lambda l: (round(l.y0, 1), l.x0))
    return lines


# ---------------------------------------------------------------------------
# Heading classification
# ---------------------------------------------------------------------------

def classify_live_headings(lines: list[Line], cfg: AppConfig, warnings: list[dict[str, Any]],
                           page_no: int, half: str) -> None:
    for ln in lines:
        hit = match_canonical_heading(ln.text)
        if hit:
            ln.heading_level, ln.canonical_heading = hit
            ln.role = "heading"
            continue
        # Automatic style fallback for headings not in the canonical map.
        is_heading = False
        level = None
        if ln.font_size and ln.font_size >= 20.0:
            is_heading, level = True, 1
        elif ln.font_size and ln.font_size >= 12.5 and ln.bold and ln.width < 0.82 * 595:
            is_heading, level = True, 2
        if is_heading:
            # Try fuzzy match first so OCR/spacing variants use canonical wording.
            fz = fuzzy_canonical_heading(ln.text, 0.80)
            if fz:
                ln.heading_level, ln.canonical_heading = fz
            else:
                ln.heading_level = level
                ln.canonical_heading = ln.text.strip()
                warnings.append({
                    "type": "unmapped_heading",
                    "page": page_no, "half": half, "text": ln.text.strip(),
                    "message": "live-text heading not in canonical heading tree; used style-based level",
                })
            ln.role = "heading"


def classify_ocr_headings(lines: list[Line], cfg: AppConfig, warnings: list[dict[str, Any]],
                          page_no: int, half: str) -> None:
    for ln in lines:
        hit = match_canonical_heading(ln.text)
        if hit:
            ln.heading_level, ln.canonical_heading = hit
            ln.role = "heading"
            continue
        # Style-based fallback using geometry + ink density (Vision gives no font info).
        level = None
        if ln.height >= 20.0:
            level = 1
        elif (ln.ink_dark is not None and ln.ink_stroke is not None and
              ln.ink_dark >= 0.22 and ln.ink_stroke >= 0.17 and ln.width < 0.55 * 595 and
              not ln.text.rstrip().endswith(("。", "，", ",")) and not is_list_marker(ln.text)):
            level = 2 if ln.height >= 13.0 else 3
        if level is not None:
            fz = fuzzy_canonical_heading(ln.text, 0.86)
            if fz:
                ln.heading_level, ln.canonical_heading = fz
            else:
                # Blue chapter headings have low dark-stroke density; keep them as H1/H2.
                ln.heading_level = level
                ln.canonical_heading = ln.text.strip()
                warnings.append({
                    "type": "unmapped_heading",
                    "page": page_no, "half": half, "text": ln.text.strip(),
                    "message": "OCR heading not in canonical heading tree; used style-based level",
                })
            ln.role = "heading"


# ---------------------------------------------------------------------------
# Line fragment merging and paragraph grouping
# ---------------------------------------------------------------------------

def _union_bbox(lines: Iterable[Line]) -> tuple[float, float, float, float]:
    ls = list(lines)
    return (min(l.x0 for l in ls), min(l.y0 for l in ls), max(l.x1 for l in ls), max(l.y1 for l in ls))


def merge_same_line_fragments(lines: list[Line], gap_pt: float) -> list[Line]:
    """Merge OCR fragments that sit on the same visual line (e.g. split at a dash)."""
    out: list[Line] = []
    for ln in sorted(lines, key=lambda l: (l.y0, l.x0)):
        merged = False
        for cand_idx in range(len(out) - 1, max(-1, len(out) - 5), -1):
            prev = out[cand_idx]
            if prev.source != ln.source:
                continue
            overlap_y = min(prev.y1, ln.y1) - max(prev.y0, ln.y0)
            min_h = min(prev.height, ln.height)
            if min_h <= 0:
                continue
            if overlap_y / min_h < 0.45:
                continue
            gap = ln.x0 - prev.x1
            if gap < -3 or gap > gap_pt:
                continue
            # avoid merging bullet marker with text if separate (already handled for live)
            a, b = (prev, ln) if prev.x0 <= ln.x0 else (ln, prev)
            if gap <= 1.5:
                text = join_lines(a.text, b.text)
            else:
                text = join_lines(a.text, b.text)
            new_bbox = (min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1))
            total_chars = len(a.text) + len(b.text) or 1
            conf = None
            if a.confidence is not None and b.confidence is not None:
                conf = (a.confidence * len(a.text) + b.confidence * len(b.text)) / total_chars
            elif a.confidence is not None:
                conf = a.confidence
            else:
                conf = b.confidence
            merged_line = Line(
                text=text, raw_text=text, bbox=new_bbox, page=a.page, half=a.half,
                source=a.source, confidence=conf, font_size=a.font_size or b.font_size,
                font=a.font or b.font, bold=a.bold or b.bold, color=a.color or b.color,
                ink_dark=a.ink_dark if a.ink_dark is not None else b.ink_dark,
                ink_stroke=a.ink_stroke if a.ink_stroke is not None else b.ink_stroke,
                book_page=a.book_page,
            )
            out[cand_idx] = merged_line
            merged = True
            break
        if not merged:
            out.append(ln)
    out.sort(key=lambda l: (l.y0, l.x0))
    return out


def join_line_texts(texts: list[str]) -> str:
    acc = ""
    for t in texts:
        t = t.strip()
        if not t:
            continue
        acc = t if not acc else join_lines(acc, t)
    return acc


def group_lines_to_blocks(lines: list[Line], page_no: int, half: str, book_page: Optional[int],
                          cfg: AppConfig, corrections_log: Optional[list[dict[str, Any]]] = None
                          ) -> list[Block]:
    """Turn ordered lines of one flow into heading / paragraph / list_item blocks."""
    layout = cfg.layout
    if not lines:
        return []
    col_left = min(l.x0 for l in lines)
    # Typical wrap width: median of the widest 30% of lines.  Using max(x1)
    # would be skewed by indented footnotes (e.g. the 4K footnote on book p.9)
    # or by a wide note below a figure.
    widths = sorted((l.x1 - l.x0) for l in lines)
    top_n = max(1, int(len(widths) * 0.30 + 0.5))
    col_width = max(widths[-top_n:][len(widths[-top_n:]) // 2], 1.0)

    blocks: list[Block] = []
    cur_lines: list[Line] = []
    cur_kind = "paragraph"

    def join_block_lines(ls: list[Line]) -> str:
        """Join visual lines; keep key-value specification lines on separate lines."""
        out = ls[0].text.strip()
        for prev, cur in zip(ls, ls[1:]):
            pt, ct = prev.text.rstrip(), cur.text.strip()
            keep_break = (
                is_kv_line(prev.text)
                and (is_kv_line(cur.text) or pt.endswith(("：", ":", "）", ")")))
            )
            out = (out + "\n" + ct) if keep_break else join_lines(out, ct)
        return out

    def flush():
        nonlocal cur_lines, cur_kind
        if not cur_lines:
            return
        raw = join_block_lines(cur_lines)
        notes: list[str] = []
        if any(l.source == "ocr" for l in cur_lines):
            raw, notes = apply_ocr_corrections(raw)
            if notes and corrections_log is not None:
                corrections_log.append({
                    "page": page_no, "half": half, "stage": "paragraph",
                    "before": join_block_lines(cur_lines),
                    "after": raw, "notes": notes,
                })
        text = raw.strip()
        if cur_kind == "list_item" and text.startswith(("-", "–", "—")):
            text = re.sub(r"^[-–—]\s*", "- ", text)
        elif text.startswith(("•", "·")):
            text = _norm_bullet_text(text)
        bbox = _union_bbox(cur_lines)
        confs = [l.confidence for l in cur_lines if l.confidence is not None]
        src = cur_lines[0].source
        if any(l.source != src for l in cur_lines):
            src = "mixed"
        blocks.append(Block(
            kind=cur_kind, page=page_no, half=half, book_page=book_page, bbox=bbox,
            text=text, lines=list(cur_lines), source=src,
            ocr_confidence=round(sum(confs) / len(confs), 4) if confs else None,
            anchor_y=bbox[1],
        ))
        cur_lines = []

    def make_heading_block(ln: Line):
        blocks.append(Block(
            kind="heading", page=page_no, half=half, book_page=book_page, bbox=ln.bbox,
            text=(ln.canonical_heading or ln.text).strip(), level=ln.heading_level,
            lines=[ln], source=ln.source,
            ocr_confidence=ln.confidence if ln.source == "ocr" and ln.confidence is not None else None,
            anchor_y=ln.y0,
        ))

    for ln in sorted(lines, key=lambda l: (l.y0, l.x0)):
        if ln.is_heading:
            flush()
            make_heading_block(ln)
            cur_lines = []
            continue
        if not cur_lines:
            cur_kind = "list_item" if is_list_marker(ln.text) else "paragraph"
            cur_lines = [ln]
            continue
        prev = cur_lines[-1]
        gap = ln.y0 - prev.y0
        prev_txt = prev.text.rstrip()
        curr_txt = ln.text.rstrip()
        new_block = False

        # (a) visible vertical separation
        if gap > layout.paragraph_gap_pt:
            new_block = True
        # (b) explicit bullet / numbered list marker
        if is_list_marker(ln.text):
            new_block = True
        # (c) indented list following a colon
        if prev_txt.endswith(("：", ":")) and ln.x0 > prev.x0 + 4:
            new_block = True
        # (d) sentence-final punctuation ends the paragraph.  In this guide a
        # wrapped prose line never ends a sentence exactly at the right margin;
        # short lines ending in 。！？ are list items / paragraph endings.
        prev_wo_quote = prev_txt.rstrip("”’」』）)\"'")
        if prev_wo_quote.endswith(("。", "！", "？")) or re.search(r"[.!?]$", prev_wo_quote):
            new_block = True
        # (f) unpunctuated short lines (bulletless lists / action steps).  Key-value
        # lines such as "操作：... / 保存：..." stay in one multi-line block.
        both_kv = is_kv_line(prev.text) and is_kv_line(ln.text)
        # (f1) bulletless indented list items (e.g. "耳机插入到PHONES接口中" /
        # "一台电脑通过USB 2.0...") — even if the next item ends with 。.
        if (not new_block and not both_kv and
                prev.x0 > col_left + 6 and ln.x0 > col_left + 6 and
                abs(ln.x0 - prev.x0) <= 14 and gap <= layout.paragraph_gap_pt and
                not prev_txt.endswith(CONT_END) and
                (prev.x1 - prev.x0) < 0.65 * col_width and (ln.x1 - ln.x0) < 0.75 * col_width):
            new_block = True
        if (not new_block and not both_kv and not prev_txt.endswith(CONT_END) and
                not prev_txt.endswith(TERMINAL) and not curr_txt.endswith(TERMINAL) and
                (prev.x1 - prev.x0) < 0.65 * col_width and
                prev.x0 - 6 <= ln.x0 <= prev.x0 + 14 and
                (ln.x1 - ln.x0) < 0.75 * col_width and gap <= layout.paragraph_gap_pt):
            new_block = True

        if new_block:
            flush()
            cur_kind = "list_item" if is_list_marker(ln.text) else "paragraph"
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    flush()
    return blocks


# ---------------------------------------------------------------------------
# Column / divider detection
# ---------------------------------------------------------------------------

def detect_column_divider(page: "fitz.Page", half: str, layout: Any,
                          excluded_rects: list[tuple[float, float, float, float]]) -> Optional[dict[str, float]]:
    w = page.rect.width
    lo, hi = (0.0, w / 2.0) if half == "L" else (w / 2.0, w)
    excl = [fitz.Rect(b) for b in excluded_rects]
    for d in page.get_drawings():
        r = d["rect"]
        if r.width <= 2.5 and r.height >= 180 and lo <= (r.x0 + r.x1) / 2 < hi:
            if layout.page_top_margin_pt < r.y0 < layout.page_bottom_margin_pt:
                if any(r.intersects(e) for e in excl):
                    continue
                return {"x": float((r.x0 + r.x1) / 2.0), "y0": float(r.y0), "y1": float(r.y1)}
    return None


def flow_group_for_bbox(bbox: tuple[float, float, float, float], anchor_y: Optional[float],
                        divider: Optional[dict[str, float]]) -> int:
    if not divider:
        return 0
    y_anchor = bbox[1] if anchor_y is None else anchor_y
    if y_anchor < divider["y0"] - 5.0:
        return 0  # full-width items above the divider
    if bbox[2] <= divider["x"] + 6.0:
        return 1  # left column
    if bbox[0] >= divider["x"] - 6.0:
        return 2  # right column
    return 3      # full-width items below columns


# ---------------------------------------------------------------------------
# Splitting into reading-order flows and assembling page items
# ---------------------------------------------------------------------------

def _headings_for_anchor(lines: list[Line], divider: Optional[dict[str, float]]) -> list[Line]:
    return [l for l in lines if l.is_heading]


def assign_figure_anchor(fig: FigureData, headings: list[Line], divider: Optional[dict[str, float]]) -> float:
    """Place a side-by-side figure after the nearby heading of its section."""
    bbox = fig.bbox
    fig_group = flow_group_for_bbox(bbox, bbox[1], divider)
    candidates = []
    for h in headings:
        if flow_group_for_bbox(h.bbox, h.y0, divider) != fig_group:
            continue
        # heading must be outside the figure's horizontal extent (text column)
        if not (h.cx < bbox[0] - 2 or h.cx > bbox[2] + 2):
            continue
        if bbox[1] - 30.0 <= h.y0 <= bbox[1] + 60.0:
            candidates.append(h)
    if candidates:
        chosen = max(candidates, key=lambda h: h.y0)
        return float(chosen.y0 + 1.0)
    return float(bbox[1])


def assemble_half_items(lines: list[Line], figures: list[FigureData], tables: list[TableData],
                        divider: Optional[dict[str, float]], cfg: AppConfig,
                        page_no: int, half: str, book_page: Optional[int],
                        corrections_log: list[dict[str, Any]]) -> list[Block]:
    """Group lines into column flows, interleave figures/tables at their anchors."""
    layout = cfg.layout
    # 1. classify headings (must happen before anchor computation)
    headings = [l for l in lines if l.is_heading]
    for fig in figures:
        fig.anchor_y = assign_figure_anchor(fig, headings, divider)

    group_ids = sorted({0, 1, 2, 3}) if divider else [0]
    all_blocks: list[Block] = []
    for gid in group_ids:
        g_lines = [l for l in lines if flow_group_for_bbox(l.bbox, None, divider) == gid]
        g_items: list[tuple[float, float, int, Any]] = []
        if g_lines:
            merged = merge_same_line_fragments(g_lines, layout.line_fragment_gap_pt)
            tblocks = group_lines_to_blocks(merged, page_no, half, book_page, cfg, corrections_log)
            for b in tblocks:
                # blocks inherit the flow group; keep anchor = top y
                g_items.append((b.anchor_y, b.bbox[0], 1, b))
        for fig in figures:
            if flow_group_for_bbox(fig.bbox, fig.anchor_y, divider) == gid:
                fb = Block(
                    kind="figure", page=page_no, half=half, book_page=book_page,
                    bbox=fig.bbox, text=f"[图: {fig.image_id}]", source="figure",
                    anchor_y=fig.anchor_y, column=gid, figure=fig,
                )
                g_items.append((fig.anchor_y, fig.bbox[0], 2, fb))
        for tb in tables:
            if flow_group_for_bbox(tb.bbox, tb.anchor_y, divider) == gid:
                tblock = Block(
                    kind="table", page=page_no, half=half, book_page=book_page,
                    bbox=tb.bbox, text=f"[表: {tb.table_id}]", source="table",
                    anchor_y=tb.anchor_y, column=gid, table=tb,
                )
                g_items.append((tb.anchor_y, tb.bbox[0], 2, tblock))
        g_items.sort(key=lambda it: (round(it[0], 1), it[1], it[2]))
        for _, _, _, b in g_items:
            if isinstance(b, Block):
                b.column = gid
                all_blocks.append(b)
    return all_blocks


# ---------------------------------------------------------------------------
# OCR half processing
# ---------------------------------------------------------------------------

def _line_inside_rect(ln: Line, rect: tuple[float, float, float, float], tol: float = 1.0) -> bool:
    x0, y0, x1, y1 = rect
    return (x0 - tol <= ln.cx <= x1 + tol) and (y0 - tol <= ln.cy <= y1 + tol)


def _prepare_ocr_lines(raw, page_no: int, half: str, book_page: Optional[int],
                       cfg: AppConfig, corrections_out: list[dict[str, Any]]) -> list[Line]:
    lines: list[Line] = []
    for r in raw:
        raw_text = r.text
        corrected, notes = apply_ocr_corrections(raw_text)
        if notes:
            corrections_out.append({
                "page": page_no, "half": half, "stage": "ocr_line",
                "before": raw_text, "after": corrected, "notes": notes,
            })
        lines.append(Line(
            text=corrected, raw_text=raw_text, bbox=tuple(r.bbox), page=page_no, half=half,
            source="ocr", confidence=round(float(r.confidence), 3), ink_dark=r.ink_dark,
            ink_stroke=r.ink_stroke, book_page=book_page, correction_notes=notes,
        ))
    return lines


def _process_ocr_half(doc: "fitz.Document", pdf_path: Path, page_no: int, half: str, role: str,
                      book_page: Optional[int], cfg: AppConfig, ocr: VisionOCR,
                      page_state: dict[str, Any], result: ExtractionResult) -> PageHalfResult:
    page = doc[page_no - 1]
    clip = fitz.Rect(0, 0, page.rect.width / 2.0, page.rect.height) if half == "L" else fitz.Rect(page.rect.width / 2.0, 0, page.rect.width, page.rect.height)
    half_res = PageHalfResult(
        page=page_no, half=half, book_page=book_page, role=role,
        x_range=(round(clip.x0, 1), round(clip.x1, 1)), extraction="ocr_vector_outline",
    )
    raw = ocr.recognize_half(doc, page_no, half, clip)
    ocr_lines = _prepare_ocr_lines(raw, page_no, half, book_page, cfg, half_res.corrections)
    result.corrections.extend(half_res.corrections)
    half_res.ocr_line_total = len(ocr_lines)
    accounting: dict[str, int] = defaultdict(int)

    # --- embedded figures on this half ---
    occ = embedded_occurrences(doc, page_no, half, is_spread=True)
    kept_figs: list[FigureData] = []
    filtered_logo_rects: list[tuple[float, float, float, float]] = []
    for o in occ:
        if (page_no, half, o["xref"]) in FILTERED_EMBEDDED_IMAGES:
            filtered_logo_rects.append(o["rect"])
            continue
        kept_figs.append(FigureData(
            image_id="PENDING", page=page_no, half=half, book_page=book_page,
            bbox=o["rect"], xref=o["xref"], width_px=o["pixel_width"],
            height_px=o["pixel_height"],
        ))
    # keep image rects for figure membership tests; callout absorption expands bbox later
    img_rects: dict[int, tuple[float, float, float, float]] = {id(f): f.bbox for f in kept_figs}
    fig_ocr_lines: dict[int, list[Line]] = defaultdict(list)

    icon_regions = vector_icon_regions(page_no, half)
    body_eligible: list[Line] = []
    absorbed_callout_ids: set[int] = set()

    for ln in ocr_lines:
        # headers / footers
        if ln.cy < cfg.layout.page_top_margin_pt or ln.cy > cfg.layout.page_bottom_margin_pt:
            ln.role = "margin"
            accounting["margin_header_footer"] += 1
            continue
        # vector certification / environment icons
        if any(_line_inside_rect(ln, tuple(r["bbox"]), 0.5) for r in icon_regions):
            ln.role = "icon"
            accounting["vector_icon"] += 1
            continue
        # embedded logos that were filtered out
        if any(_line_inside_rect(ln, r, 0.5) for r in filtered_logo_rects):
            ln.role = "icon"
            accounting["filtered_logo"] += 1
            continue
        # text inside kept figures
        owner = None
        for fig in kept_figs:
            if _line_inside_rect(ln, img_rects[id(fig)], 1.0):
                owner = fig
                break
        if owner is not None:
            ln.role = "figure"
            fig_ocr_lines[id(owner)].append(ln)
            accounting["figure_region"] += 1
            continue
        body_eligible.append(ln)

    # figure OCR text (confidence-filtered; low-confidence noise is counted, not silent)
    # figure captions (short text directly below the figure, within its x-range)
    taken_caption: set[int] = set()
    for fig in kept_figs:
        img_y1 = img_rects[id(fig)][3]
        x0, _, x1, _ = img_rects[id(fig)]
        cands = [
            l for l in body_eligible
            if id(l) not in taken_caption and (x0 - 5.0 <= l.cx <= x1 + 5.0)
            and (img_y1 - 1.0 <= l.y0 <= img_y1 + cfg.layout.caption_gap_pt)
            and not l.is_heading and not is_list_marker(l.text)
        ]
        if not cands:
            continue
        cands.sort(key=lambda l: l.y0)
        chain = [cands[0]]
        prev = cands[0]
        for l in sorted(body_eligible, key=lambda l: l.y0):
            if l is prev or id(l) in taken_caption:
                continue
            if (x0 - 5.0 <= l.cx <= x1 + 5.0 and l.y0 > img_y1 and
                    0.0 < l.y0 - prev.y0 <= cfg.layout.caption_continuation_gap_pt and
                    not prev.text.rstrip().endswith(("。", "！", "？"))):
                chain.append(l)
                prev = l
        for l in chain:
            l.role = "caption"
            taken_caption.add(id(l))
        fig.caption_lines = chain
        fig.caption = _clean_caption(join_line_texts([l.text for l in chain]))
        accounting["figure_caption"] += len(chain)

    # Caption lines are claimed first so that a caption sitting just above the
    # next stacked figure is not mistaken for that figure's label.
    body_eligible = [l for l in body_eligible if id(l) not in taken_caption]

    # absorb short label lines sitting immediately above a figure (e.g. the
    # "USB Power LED" callout above the p.4 device crop).  Numbered steps or
    # headings are never absorbed.
    if kept_figs:
        for ln in list(body_eligible):
            if is_list_marker(ln.text) or match_canonical_heading(ln.text) is not None:
                continue
            for fig in kept_figs:
                x0, y0, x1, y1 = img_rects[id(fig)]
                above_gap = y0 - ln.y1
                if (x0 - 4.0 <= ln.cx <= x1 + 4.0 and 0.0 <= above_gap <= 16.0 and
                        ln.width < 0.75 * (x1 - x0) and not ln.text.rstrip().endswith(("。", "！", "？"))):
                    ln.role = "figure"
                    fig_ocr_lines[id(fig)].append(ln)
                    fig.bbox = (min(fig.bbox[0], ln.x0), min(fig.bbox[1], ln.y0), fig.bbox[2], fig.bbox[3])
                    body_eligible.remove(ln)
                    accounting["figure_region"] += 1
                    break

    # absorb numeric callout labels printed just below a figure (e.g. rear-panel 1-5)
    if kept_figs:
        for ln in list(body_eligible):
            if not re.fullmatch(r"[1-9]", ln.text.strip()):
                continue
            for fig in kept_figs:
                x0, y0, x1, y1 = img_rects[id(fig)]
                if (x0 <= ln.cx <= x1 and -2.0 <= (ln.y0 - y1) <= cfg.layout.figure_callout_band_pt and
                        not any(_line_inside_rect(ln, img_rects[id(f)], 0.5) and f is not fig for f in kept_figs)):
                    ln.role = "figure"
                    fig_ocr_lines[id(fig)].append(ln)
                    fig.bbox = (fig.bbox[0], fig.bbox[1], max(fig.bbox[2], ln.x1), max(fig.bbox[3], ln.y1 + 1.0))
                    absorbed_callout_ids.add(id(ln))
                    body_eligible.remove(ln)
                    accounting["absorbed_callout"] += 1
                    break

    # figure OCR text (confidence-filtered; low-confidence noise is counted, not silent)
    for fig in kept_figs:
        flines = sorted(fig_ocr_lines.get(id(fig), []), key=lambda l: (l.y0, l.x0, l.x1))
        kept_texts: list[str] = []
        confs: list[float] = []
        dropped = 0
        for l in flines:
            if l.confidence is not None and l.confidence < cfg.ocr.figure_text_min_confidence:
                dropped += 1
                continue
            t = l.text.strip()
            if not t:
                continue
            if not kept_texts or kept_texts[-1] != t:
                kept_texts.append(t)
            if l.confidence is not None:
                confs.append(l.confidence)
        fig.ocr_text = "\n".join(kept_texts)
        fig.ocr_confidence = round(sum(confs) / len(confs), 4) if confs else None
        fig.ocr_line_count = len(kept_texts)
        fig.ocr_low_conf_dropped = dropped
        if dropped:
            half_res.warnings.append({
                "type": "figure_ocr_low_confidence_dropped",
                "page": page_no, "half": half, "xref": fig.xref,
                "count": dropped,
                "message": "low-confidence OCR lines inside figure omitted from figure ocr_text",
            })

    body_lines = list(body_eligible)

    # heading classification
    classify_ocr_headings(body_lines, cfg, half_res.warnings, page_no, half)
    for l in body_lines:
        if l.is_heading:
            accounting["heading"] += 1
            l.role = "heading"
        else:
            l.role = "body"
            accounting["body"] += 1

    # table regions / vector exclusions for divider & vector inspection
    table_bboxes = [t.bbox for t in page_state.get("tables_all", [])]
    excluded_rects = table_bboxes + [f.bbox for f in kept_figs] + [tuple(r["bbox"]) for r in icon_regions]
    divider = detect_column_divider(page, half, cfg.layout, excluded_rects)

    # Figure order/IDs are assigned in the reading order of this half later, but
    # anchors need no IDs; assemble with placeholder IDs first, then renumber.
    items = assemble_half_items(body_lines, kept_figs, [], divider, cfg, page_no, half, book_page,
                                result.corrections)
    # Renumber figures in reading order across this PDF page.
    seq = page_state.setdefault("image_seq", 1)
    for blk in items:
        if blk.kind == "figure" and blk.figure is not None:
            fig = blk.figure
            fig.image_id = f"image_p{page_no:02d}_{seq:02d}"
            out_rel = Path(cfg.images.images_subdir) / f"{fig.image_id}.png"
            out_abs = cfg.output_dir / out_rel
            size = extract_image_png(doc, fig.xref, page_state["smask_for"][fig.xref], out_abs)
            fig.width_px, fig.height_px = int(size[0]), int(size[1])
            fig.uri = str(out_rel).replace("\\", "/")
            blk.text = f"[图: {fig.image_id}]"
            result.figures[fig.image_id] = fig
            seq += 1
    page_state["image_seq"] = seq

    half_res.items = items
    half_res.figures = kept_figs
    half_res.ocr_confidences = [l.confidence for l in body_lines if l.confidence is not None]
    half_res.ocr_line_used = len(body_lines) + sum(len(f.caption_lines) for f in kept_figs) + sum(
        len(fig_ocr_lines.get(id(f), [])) for f in kept_figs
    )
    half_res.line_accounting = dict(accounting)
    accounted = sum(accounting.values())
    if accounted != half_res.ocr_line_total:
        half_res.warnings.append({
            "type": "ocr_line_accounting_mismatch",
            "message": f"accounted {accounted} of {half_res.ocr_line_total} OCR lines",
        })
    return half_res


def _clean_caption(text: str) -> str:
    t = re.sub(r"\s+", " ", text.strip())
    t = t.replace(" ’", "’").replace("’ ", "’")
    return t


# ---------------------------------------------------------------------------
# Live half processing
# ---------------------------------------------------------------------------

def _is_span_in_table(span: LiveSpan, table: TableData, tol: float = 1.0) -> bool:
    x0, y0, x1, y1 = table.bbox
    return x0 - tol <= span.cx <= x1 + tol and y0 - tol <= span.cy <= y1 + tol


def _process_live_half(doc: "fitz.Document", page_no: int, half: str, role: str,
                       book_page: Optional[int], cfg: AppConfig,
                       page_state: dict[str, Any], result: ExtractionResult) -> PageHalfResult:
    page = doc[page_no - 1]
    w = page.rect.width
    xlo, xhi = (0.0, w / 2.0) if half == "L" else (w / 2.0, w)
    half_res = PageHalfResult(
        page=page_no, half=half, book_page=book_page, role=role,
        x_range=(round(xlo, 1), round(xhi, 1)), extraction="live_text",
    )
    spans = get_live_spans(page, page_no, half, xlo, xhi, cfg)
    half_res.body_live_chars = sum(len(re.sub(r"\s+", "", s.text)) for s in spans)

    # --- tables from vector rules + live spans ---
    tables, next_seq = extract_live_tables(
        page, page_no, half, book_page, spans, cfg.layout, page_state.setdefault("table_seq", 1)
    )
    page_state["table_seq"] = next_seq
    table_spans: set[int] = set()
    for t in tables:
        for s in spans:
            if _is_span_in_table(s, t):
                table_spans.add(id(s))

    # --- table captions (short line just below a table) ---
    caption_spans: set[int] = set()
    for t in tables:
        tx0, ty0, tx1, ty1 = t.bbox
        cands = [
            s for s in spans
            if id(s) not in table_spans and tx0 - 2 <= s.cx <= tx1 + 2
            and ty1 <= s.cy <= ty1 + cfg.layout.table_caption_gap_pt
            and not any(_is_span_in_table(s, other, 0.5) for other in tables)
        ]
        if not cands:
            continue
        cands.sort(key=lambda s: (s.cy, s.bbox[0]))
        # only accept a compact caption line block, not a following heading/prose
        if max(s.size for s in cands) >= 11.5:
            continue
        cap_text = join_line_texts([s.text for s in cands])
        cap_text = _clean_caption(cap_text)
        t.caption = cap_text
        t.title = cap_text
        for s in cands:
            caption_spans.add(id(s))

    body_spans = [s for s in spans if id(s) not in table_spans and id(s) not in caption_spans]
    lines = spans_to_live_lines(body_spans, page_no, half, book_page)
    classify_live_headings(lines, cfg, half_res.warnings, page_no, half)
    accounting: dict[str, int] = defaultdict(int)
    for ln in lines:
        if ln.is_heading:
            ln.role = "heading"
            accounting["heading"] += 1
        else:
            ln.role = "body"
            accounting["body"] += 1
    accounting["table_cells_spans"] = len(table_spans)
    accounting["table_caption_spans"] = len(caption_spans)
    accounting["total_body_spans"] = len(spans)
    half_res.line_accounting = dict(accounting)

    # tables become items; assign PNG crops now that table_id is known
    for t in tables:
        out_rel = Path(cfg.images.tables_subdir) / f"{t.table_id}.png"
        out_abs = cfg.output_dir / out_rel
        render_table_crop(page, t.bbox, out_abs, scale=cfg.layout.table_crop_scale)
        t.image_uri = str(out_rel).replace("\\", "/")
        result.tables[t.table_id] = t
    page_state.setdefault("tables_all", []).extend(tables)

    excluded = [t.bbox for t in page_state.get("tables_all", [])]
    divider = detect_column_divider(page, half, cfg.layout, excluded)
    items = assemble_half_items(lines, [], tables, divider, cfg, page_no, half, book_page, result.corrections)
    half_res.items = items
    half_res.tables = tables
    return half_res


# ---------------------------------------------------------------------------
# Global pipeline assembly: heading paths, contexts, table titles
# ---------------------------------------------------------------------------

def _ensure_table_titles(blocks: list[Block]) -> None:
    """For tables without a caption, use the closest heading above as title."""
    last_heading: Optional[Block] = None
    for b in blocks:
        if b.kind == "heading":
            last_heading = b
        elif b.kind == "table" and b.table is not None:
            t = b.table
            if not t.title:
                t.title = last_heading.text if last_heading is not None else t.table_id


def _assign_heading_paths(blocks: list[Block], warnings: list[dict[str, Any]]) -> None:
    stack: list[str] = []
    for b in blocks:
        if b.kind == "heading":
            lvl = b.level or 1
            # drop deeper levels, fill gaps if needed
            if len(stack) < lvl - 1:
                # e.g. H3 under H1 without H2: keep path compact
                pass
            stack = stack[:lvl - 1]
            while len(stack) < lvl - 1:
                stack.append("")
            if len(stack) == lvl - 1:
                stack.append(b.text)
            else:
                stack[-1] = b.text
            b.heading_path = [s for s in stack if s]
        else:
            b.heading_path = [s for s in stack if s]
            if not b.heading_path:
                warnings.append({
                    "type": "block_without_heading",
                    "page": b.page, "half": b.half, "kind": b.kind,
                    "message": "non-heading block encountered before any heading",
                })


def _assign_contexts(blocks: list[Block]) -> None:
    """Fill table/figure context_before/context_after (at most one paragraph)."""
    def text_of(block: Block) -> str:
        return block.text.strip()

    for i, b in enumerate(blocks):
        if b.kind not in ("table", "figure"):
            continue
        target = b.table if b.kind == "table" else b.figure
        if target is None:
            continue
        # ---- context before ----
        before = ""
        j = i - 1
        skipped_heading = False
        while j >= 0:
            pb = blocks[j]
            if pb.kind in ("paragraph", "list_item"):
                before = text_of(pb)
                break
            if pb.kind == "heading":
                if b.kind == "table" and not skipped_heading and j == i - 1:
                    # table title heading directly above: also expose intro paragraph before it
                    skipped_heading = True
                    j -= 1
                    continue
                if b.kind == "figure" and j == i - 1:
                    before = text_of(pb)
                break
            if pb.kind in ("table", "figure"):
                break
            j -= 1
        # ---- context after ----
        after = ""
        j = i + 1
        while j < len(blocks):
            nb = blocks[j]
            if nb.kind in ("paragraph", "list_item"):
                after = text_of(nb)
                break
            if nb.kind in ("heading", "table", "figure"):
                break
            j += 1
        target.context_before = before
        target.context_after = after


def extraction_order_blocks(all_items: list[Block]) -> list[Block]:
    return all_items


def extract_document(pdf_path: Path, cfg: AppConfig) -> ExtractionResult:
    """Run parsing/cleaning up to the block level (chunking happens in chunker)."""
    pdf_path = Path(pdf_path)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    doc_hash = file_sha256(pdf_path)
    features = analyze_document_features(doc, pdf_path)
    ocr = VisionOCR(cfg.ocr, doc_hash, pdf_path, use_cache=cfg.use_ocr_cache)
    warnings: list[dict[str, Any]] = []
    corrections: list[dict[str, Any]] = []
    result = ExtractionResult(
        doc_hash=doc_hash, source_file=pdf_path.name, features=features,
        blocks=[], tables={}, figures={}, halves=[], filtered_images=[],
        vector_inspection={}, warnings=warnings, corrections=corrections, excluded_halves=[],
    )
    kept_inv, filtered_inv = collect_embedded_image_inventory(doc)
    result.filtered_images = filtered_inv
    vector_summary: dict[str, Any] = {"by_page": [], "vector_figures": [], "filtered_vector_icons": VECTOR_ICON_REGIONS}

    for page_index in range(doc.page_count):
        page = doc[page_index]
        page_no = page_index + 1
        is_spread = page.rect.width >= cfg.layout.spread_min_width_pt
        halves_to_process = ["L", "R"] if is_spread else ["S"]
        page_state: dict[str, Any] = {"image_seq": 1}
        # map xref -> smask for image extraction
        page_state["smask_for"] = {im[0]: im[1] for im in page.get_images(full=True)}
        page_state["table_seq"] = 1
        page_state["tables_all"] = []

        for half in halves_to_process:
            role = PAGE_ROLES.get(page_no, {}).get(half, "content")
            book_page = book_page_for(page_no, half)
            if role != "content":
                reason = EXCLUDED_HALF_REASONS.get(role, role)
                w = page.rect.width
                if half == "S":
                    x_range = (0.0, round(w, 1))
                elif half == "L":
                    x_range = (0.0, round(w / 2.0, 1))
                else:
                    x_range = (round(w / 2.0, 1), round(w, 1))
                result.excluded_halves.append({
                    "page": page_no, "half": half, "role": role, "book_page": book_page,
                    "x_range": list(x_range), "reason": reason,
                })
                result.halves.append(PageHalfResult(
                    page=page_no, half=half, book_page=book_page, role=role,
                    x_range=x_range, extraction="excluded",
                ))
                continue

            if (page_no, half) in LIVE_HALVES:
                half_res = _process_live_half(doc, page_no, half, role, book_page, cfg, page_state, result)
                live_chars = half_res.body_live_chars
                if live_chars < cfg.layout.live_text_min_chars:
                    half_res.warnings.append({
                        "type": "live_half_low_text",
                        "message": f"configured live half has only {live_chars} live body characters",
                    })
            else:
                half_res = _process_ocr_half(doc, pdf_path, page_no, half, role, book_page, cfg, ocr, page_state, result)
            result.halves.append(half_res)
            warnings.extend(half_res.warnings)
    doc.close()

    # Concatenate items in document order and assign heading paths.
    ordered: list[Block] = []
    for h in result.halves:
        ordered.extend(h.items)
    _ensure_table_titles(ordered)
    _assign_heading_paths(ordered, warnings)
    _assign_contexts(ordered)
    result.blocks = ordered

    # Vector graphics classification per content half (documentation / safety net).
    doc = fitz.open(str(pdf_path))
    for h in result.halves:
        if h.role != "content":
            continue
        page = doc[h.page - 1]
        text_bboxes = [l.bbox for b in h.items if b.kind != "figure" and b.kind != "table" for l in b.lines]
        excl = [t.bbox for t in h.tables] + [f.bbox for f in h.figures]
        icons = [tuple(r["bbox"]) for r in vector_icon_regions(h.page, h.half)]
        info = inspect_vector_graphics(page, h.page, h.half, text_bboxes, excl, icons, cfg.layout)
        info["page"] = h.page
        info["half"] = h.half
        vector_summary["by_page"].append(info)
        vector_summary["vector_figures"].extend(info["vector_figures"])
    doc.close()
    result.vector_inspection = vector_summary

    # ---- page-level OCR confidence warnings ----
    for h in result.halves:
        if h.extraction != "ocr_vector_outline" or not h.ocr_confidences:
            continue
        avg = sum(h.ocr_confidences) / len(h.ocr_confidences)
        low_ratio = sum(1 for c in h.ocr_confidences if c <= cfg.ocr.low_confidence_line_threshold) / len(h.ocr_confidences)
        h.ocr_avg_confidence = round(avg, 4)  # type: ignore[attr-defined]
        if avg < cfg.ocr.low_confidence_page_avg_threshold or low_ratio > cfg.ocr.low_confidence_page_ratio_threshold:
            warnings.append({
                "type": "low_confidence_page",
                "page": h.page, "half": h.half, "book_page": h.book_page,
                "avg_confidence": round(avg, 4),
                "low_confidence_ratio": round(low_ratio, 4),
                "line_count": len(h.ocr_confidences),
                "message": "OCR average confidence is low; review this page manually",
            })
        for b in h.items:
            if b.kind in ("heading", "paragraph", "list_item") and b.source == "ocr":
                for ln in b.lines:
                    if ln.confidence is not None and ln.confidence <= cfg.ocr.low_confidence_line_threshold:
                        warnings.append({
                            "type": "low_confidence_line",
                            "page": h.page, "half": h.half, "bbox": [round(v, 1) for v in ln.bbox],
                            "confidence": ln.confidence, "text": ln.text,
                            "message": "OCR line kept in chunk content but flagged for manual review",
                        })
    # vector figure candidates should not exist in this guide; if any, warn loudly
    for vf in vector_summary["vector_figures"]:
        warnings.append({
            "type": "vector_figure_candidate",
            "page": vf["page"], "half": vf["half"], "bbox": vf["bbox"],
            "message": "unclassified dense vector cluster detected; review whether it is a diagram",
        })
    # Figure OCR text with low-confidence dropped lines already recorded; nothing silent.
    return result
