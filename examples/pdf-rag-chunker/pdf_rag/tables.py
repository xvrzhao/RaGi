"""Table detection and reconstruction.

Tables in the guide are bordered only by vector rules.  We merge the collinear
stroke segments into row/column grids, assign live text spans to cells, preserve
bold header rows when they exist, and synthesize explicit key/value headers for
the two-column specification tables (the printed tables have no header row).

The original table is kept verbatim as HTML in metadata; vectorization uses the
"header：value | header：value" row strings instead.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any, Optional

import pymupdf as fitz

from .config import LayoutConfig, SPEC_TABLE_HEADERS
from .models import TableData
from .token_utils import join_lines


@dataclass
class LiveSpan:
    text: str
    bbox: tuple[float, float, float, float]
    font: str
    size: float
    bold: bool
    color: Optional[tuple] = None

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2


def span_is_bold(font: str, flags: int = 0) -> bool:
    f = (font or "").lower()
    return any(k in f for k in ("bold", "semibold", "medium", "black", "heavy")) or bool(flags & 16)


def _merge_segments_into_lines(segments: list[tuple[float, float, float]], tol: float) -> list[tuple[float, float, float]]:
    """Merge collinear horizontal segments (y, x0, x1) into full lines."""
    segs = sorted(segments, key=lambda s: (s[0], s[1]))
    lines: list[list[float]] = []
    for y, x0, x1 in segs:
        placed = False
        for ln in lines:
            if abs(ln[0] - y) <= tol and x0 <= ln[2] + 3.0 and x1 >= ln[1] - 3.0:
                ln[0] = (ln[0] + y) / 2.0
                ln[1] = min(ln[1], x0)
                ln[2] = max(ln[2], x1)
                placed = True
                break
        if not placed:
            lines.append([y, x0, x1])
    # second pass: lines split at slightly different rounded y
    merged: list[list[float]] = []
    for ln in sorted(lines, key=lambda x: (x[0], x[1])):
        if merged and abs(ln[0] - merged[-1][0]) <= tol and ln[1] <= merged[-1][2] + 3.0 and ln[2] >= merged[-1][1] - 3.0:
            merged[-1][0] = (merged[-1][0] + ln[0]) / 2.0
            merged[-1][1] = min(merged[-1][1], ln[1])
            merged[-1][2] = max(merged[-1][2], ln[2])
        else:
            merged.append(ln)
    return [(round(a[0], 1), round(a[1], 1), round(a[2], 1)) for a in merged]


def _horizontal_lines(page: "fitz.Page", layout: LayoutConfig) -> list[tuple[float, float, float]]:
    segments: list[tuple[float, float, float]] = []
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("type") == "s":
            for item in d.get("items", []):
                if item[0] == "l":
                    p1, p2 = item[1], item[2]
                    if abs(p1.y - p2.y) < 0.9 and abs(p2.x - p1.x) > 10:
                        segments.append(((p1.y + p2.y) / 2.0, min(p1.x, p2.x), max(p1.x, p2.x)))
        elif d.get("type") == "f" and r.height < 1.6 and r.width > 10:
            segments.append(((r.y0 + r.y1) / 2.0, r.x0, r.x1))
    return _merge_segments_into_lines(segments, layout.table_line_tolerance_pt)


def find_table_regions(page: "fitz.Page", layout: LayoutConfig) -> list[dict[str, Any]]:
    """Detect bordered table bands from vector horizontal rules."""
    raw_lines = _horizontal_lines(page, layout)
    # Drop full-page furniture lines outside the body area.
    raw_lines = [ln for ln in raw_lines if layout.page_top_margin_pt + 5 < ln[0] < layout.page_bottom_margin_pt - 5]

    # Deduplicate near-identical y lines *with overlapping x ranges* (left and
    # right pages of a spread can have rows at almost identical y).
    dedup: list[tuple[float, float, float]] = []
    for ln in sorted(raw_lines, key=lambda l: (l[0], l[1])):
        dup_idx = None
        for i, dl in enumerate(dedup):
            if abs(ln[0] - dl[0]) <= layout.table_line_tolerance_pt:
                overlap = min(ln[2], dl[2]) - max(ln[1], dl[1])
                if overlap > 0.5 * min(ln[2] - ln[1], dl[2] - dl[1]):
                    dup_idx = i
                    break
        if dup_idx is not None:
            dl = dedup[dup_idx]
            if ln[2] - ln[1] > dl[2] - dl[1]:
                dedup[dup_idx] = ln
            continue
        dedup.append(ln)

    # Candidate lines must be table-width.  Left/right half tables interleave in
    # y, so each line is matched against every open table by x overlap.
    cand = [ln for ln in sorted(dedup, key=lambda l: (l[0], l[1])) if (ln[2] - ln[1]) >= layout.table_min_width_pt]
    tables: list[dict[str, Any]] = []
    for ln in cand:
        best = None
        for t in tables:
            last_y = t["lines"][-1][0]
            dy = ln[0] - last_y
            if dy <= 0 or dy > layout.table_max_row_gap_pt:
                continue
            overlap = min(t["x1"], ln[2]) - max(t["x0"], ln[1])
            minw = min(t["x1"] - t["x0"], ln[2] - ln[1])
            if overlap >= 0.75 * minw:
                score = dy - abs(t["x0"] - ln[1]) * 0.1
                if best is None or score < best[0]:
                    best = (score, t)
        if best is not None:
            t = best[1]
            t["lines"].append(ln)
            t["x0"] = min(t["x0"], ln[1])
            t["x1"] = max(t["x1"], ln[2])
        else:
            tables.append({"lines": [ln], "x0": ln[1], "x1": ln[2]})
    out = []
    for t in tables:
        if len(t["lines"]) >= 2:
            ys = [ln[0] for ln in t["lines"]]
            out.append({
                "x0": t["x0"], "x1": t["x1"], "y0": min(ys), "y1": max(ys),
                "row_lines": sorted(ys),
            })
    return out


def _vertical_boundaries(page: "fitz.Page", region: dict[str, Any], spans: list[LiveSpan],
                         layout: LayoutConfig) -> list[float]:
    x0, x1, y0, y1 = region["x0"], region["x1"], region["y0"], region["y1"]
    vx: list[float] = []
    for d in page.get_drawings():
        if d.get("type") != "s":
            continue
        for item in d.get("items", []):
            if item[0] != "l":
                continue
            p1, p2 = item[1], item[2]
            if abs(p1.x - p2.x) < 0.9 and abs(p2.y - p1.y) > 5:
                top, bot = min(p1.y, p2.y), max(p1.y, p2.y)
                # vertical line should sit inside the table band (allow half-row slack)
                if bot >= y0 - 2 and top <= y1 + 2 and x0 - 3 <= p1.x <= x1 + 3:
                    vx.append(p1.x)
    # cluster x
    clusters: list[list[float]] = []
    for x in sorted(vx):
        if clusters and abs(x - clusters[-1][-1]) <= 2.0:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    bounds = [round(sum(c) / len(c), 1) for c in clusters]
    # snap outer edges to the detected horizontal line extents
    bounds = [b for b in bounds if x0 - 3 <= b <= x1 + 3]
    # Ensure outer boundaries exist.
    if not bounds or abs(bounds[0] - x0) > 3:
        bounds.insert(0, round(x0, 1))
    if abs(bounds[-1] - x1) > 3:
        bounds.append(round(x1, 1))
    bounds = sorted(set(bounds))
    # Remove spurious duplicates closer than 5pt
    clean = [bounds[0]]
    for b in bounds[1:]:
        if b - clean[-1] > 5:
            clean.append(b)
        else:
            clean[-1] = (clean[-1] + b) / 2
    if abs(clean[-1] - x1) > 1 and x1 - clean[-1] > 5:
        clean[-1] = round(x1, 1)
    # If vertical rules were not detected, fall back to span-based columns.
    if len(clean) < 3:
        xs = sorted({round(s.bbox[0], 0) for s in spans if x0 <= s.cx <= x1 and y0 <= s.cy <= y1})
        if len(xs) >= 2:
            # Two-column tables: boundary at the larger of the two left-edge clusters.
            left_cluster = [x for x in xs if x < (x0 + x1) / 2]
            right_cluster = [x for x in xs if x >= (x0 + x1) / 2]
            if left_cluster and right_cluster:
                mid = (max(left_cluster) + min(right_cluster)) / 2
                clean = [round(x0, 1), round(mid, 1), round(x1, 1)]
    return clean


def _join_cell_spans(spans: list[LiveSpan]) -> str:
    """Join spans inside one cell: merge same visual line, then join lines."""
    if not spans:
        return ""
    ordered = sorted(spans, key=lambda s: (round(s.cy / 4.0), s.bbox[0]))
    visual_lines: list[list[LiveSpan]] = []
    for s in ordered:
        if visual_lines and abs(s.cy - sum(x.cy for x in visual_lines[-1]) / len(visual_lines[-1])) <= 4.0:
            visual_lines[-1].append(s)
        else:
            visual_lines.append([s])
    line_texts: list[str] = []
    for vl in visual_lines:
        vl = sorted(vl, key=lambda s: s.bbox[0])
        text = vl[0].text
        for prev, cur in zip(vl, vl[1:]):
            a, b = text, cur.text
            if a.endswith(" ") or b.startswith(" "):
                text = a.rstrip() + " " + b.lstrip()
            else:
                text = join_lines(a, b)
        line_texts.append(text.strip())
    return "\n".join(t for t in line_texts if t)


def html_table(headers: list[list[str]], rows: list[list[str]], has_printed_header: bool) -> str:
    def cell_html(tag: str, value: str) -> str:
        esc = html.escape(value, quote=False).replace("\n", "<br>")
        return f"<{tag}>{esc}</{tag}>"

    parts = ["<table>"]
    if has_printed_header and headers:
        parts.append("  <thead>")
        for row in headers:
            parts.append("    <tr>" + "".join(cell_html("th", c) for c in row) + "</tr>")
        parts.append("  </thead>")
    parts.append("  <tbody>")
    for row in rows:
        parts.append("    <tr>" + "".join(cell_html("td", c) for c in row) + "</tr>")
    parts.append("  </tbody>")
    parts.append("</table>")
    return "\n".join(parts)


def format_row_strings(columns: list[str], data_rows: list[list[str]]) -> list[str]:
    """One string per data row: 'col：value | col：value'."""
    out = []
    for row in data_rows:
        cells = []
        for i, col in enumerate(columns):
            val = row[i] if i < len(row) else ""
            val = "; ".join(part.strip() for part in val.split("\n") if part.strip())
            cells.append(f"{col}：{val}")
        out.append(" | ".join(cells))
    return out


def extract_live_tables(page: "fitz.Page", page_no: int, half: str, book_page: Optional[int],
                        spans: list[LiveSpan], layout: LayoutConfig,
                        next_table_seq: int) -> tuple[list[TableData], int]:
    """Extract all bordered tables from a live-text half page.

    Returns (tables, next_seq).  table_id is tentatively page-based; the caller
    finalizes IDs in reading order if needed.
    """
    regions = find_table_regions(page, layout)
    tables: list[TableData] = []
    seq = next_table_seq
    for region in regions:
        x0, x1, y0, y1 = region["x0"], region["x1"], region["y0"], region["y1"]
        # Only tables on this half (regions are page-wide, x-ranges are per half).
        cx = (x0 + x1) / 2
        half_lo, half_hi = (0, page.rect.width / 2) if half == "L" else (page.rect.width / 2, page.rect.width)
        if not (half_lo <= cx < half_hi):
            continue
        # Spans inside table region
        t_spans = [s for s in spans if x0 - 1 <= s.cx <= x1 + 1 and y0 <= s.cy <= y1 + 0.5]
        if not t_spans:
            continue
        bounds = _vertical_boundaries(page, region, t_spans, layout)
        ncols = max(1, len(bounds) - 1)
        y_lines = region["row_lines"]
        rows: list[list[str]] = []
        row_span_fonts: list[list[LiveSpan]] = []
        warnings: list[str] = []
        for ya, yb in zip(y_lines, y_lines[1:]):
            if yb - ya < 3:
                continue
            row_spans = [s for s in t_spans if ya - 0.2 <= s.cy <= yb + 0.2]
            cells_spans: list[list[LiveSpan]] = [[] for _ in range(ncols)]
            for s in row_spans:
                col = 0
                for ci in range(ncols):
                    if bounds[ci] - 1 <= s.cx <= bounds[ci + 1] + 1:
                        col = ci
                        break
                else:
                    col = ncols - 1 if s.cx > bounds[-1] else 0
                cells_spans[col].append(s)
            if not row_spans:
                warnings.append(f"empty row band between y={ya} and y={yb}")
                continue
            row = [_join_cell_spans(cs) for cs in cells_spans]
            rows.append(row)
            row_span_fonts.append([s for cs in cells_spans for s in cs])
        if not rows:
            continue
        # Printed header detection: bold/medium glyphs in the first row.
        first_row_bold = any(s.bold for s in row_span_fonts[0])
        if first_row_bold and len(rows) > 1 and all(c.strip() for c in rows[0]):
            has_printed_header = True
            header_rows = [rows[0]]
            columns = rows[0]
            data_rows = rows[1:]
        else:
            has_printed_header = False
            header_rows = []
            if ncols == 2:
                columns = list(SPEC_TABLE_HEADERS)
            else:
                columns = [f"列{i+1}" for i in range(ncols)]
                warnings.append("no printed header row; synthesized generic column names")
            data_rows = rows
        # Pad row cells to columns count.
        data_rows = [(r + [""] * len(columns))[:len(columns)] for r in data_rows]
        if any(not any(c.strip() for c in r) for r in data_rows):
            warnings.append("a data row is completely empty")
        table_id = f"table_p{page_no:02d}_{seq:02d}"
        seq += 1
        tables.append(TableData(
            table_id=table_id,
            page=page_no, half=half, book_page=book_page,
            bbox=(round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)),
            columns=columns,
            header_rows=header_rows,
            data_rows=data_rows,
            html=html_table(header_rows, data_rows, has_printed_header),
            has_printed_header=has_printed_header,
            anchor_y=float(y0),
            source="live_text",
            warnings=warnings,
        ))
    return tables, seq


def render_table_crop(page: "fitz.Page", bbox: tuple[float, float, float, float], out_path,
                      scale: float = 3.0, pad: float = 4.0) -> None:
    x0, y0, x1, y1 = bbox
    clip = fitz.Rect(max(0, x0 - pad), max(0, y0 - pad),
                     min(page.rect.width, x1 + pad), min(page.rect.height, y1 + pad))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    pix.save(str(out_path))
