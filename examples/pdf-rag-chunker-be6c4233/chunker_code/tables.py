"""Vector-lattice table detection and reconstruction.

KSM137 prints its tables with thin filled vector rules.  This module collects
those rules, reconstructs row/column grids (including merged cells), extracts
cell text by geometry, and renders one PNG screenshot of the table region.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from html import escape
from typing import Any

import pymupdf as fitz

from config import LayoutConfig
from rendering import normalize_inline, render_clip_png


@dataclass
class TableExtraction:
    page: int
    bbox: tuple[float, float, float, float]
    table_html: str
    flat_rows: list[list[str]]
    n_rows: int
    n_cols: int
    png_bytes: bytes
    width_px: int
    height_px: int


@dataclass
class _Cell:
    r0: int
    r1: int
    c0: int
    c1: int
    text: str


def _raw_segments(page) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Return raw horizontal (x0,x1,y) and vertical (x,y0,y1) line segments."""
    hs: list[tuple[float, float, float]] = []
    vs: list[tuple[float, float, float]] = []
    for dr in page.get_drawings():
        for it in dr["items"]:
            if it[0] != "l":
                continue
            p1, p2 = it[1], it[2]
            if abs(p1.y - p2.y) <= 0.6 and abs(p1.x - p2.x) >= 8:
                hs.append((min(p1.x, p2.x), max(p1.x, p2.x), (p1.y + p2.y) / 2))
            elif abs(p1.x - p2.x) <= 0.6 and abs(p1.y - p2.y) >= 8:
                vs.append(((p1.x + p2.x) / 2, min(p1.y, p2.y), max(p1.y, p2.y)))
    return hs, vs


def _merge_collinear(segs: list[tuple[float, float, float]], horizontal: bool, tol: float) -> list[dict[str, float]]:
    """Cluster near-identical positions and merge overlapping intervals."""
    # Normalize to (pos, a, b)
    items = [(pos, a, b) for a, b, pos in segs] if horizontal else list(segs)
    items.sort(key=lambda t: (t[0], t[1]))
    clusters: list[dict[str, Any]] = []
    for pos, a, b in items:
        if clusters and abs(pos - clusters[-1]["pos_sum"] / clusters[-1]["n"]) <= tol:
            c = clusters[-1]
            c["items"].append((pos, a, b))
            c["pos_sum"] += pos
            c["n"] += 1
        else:
            clusters.append({"pos_sum": pos, "n": 1, "items": [(pos, a, b)]})
    out: list[dict[str, float]] = []
    for c in clusters:
        pos = c["pos_sum"] / c["n"]
        intervals = sorted((a, b) for _, a, b in c["items"])
        merged: list[tuple[float, float]] = []
        for a, b in intervals:
            if merged and a <= merged[-1][1] + 2.0:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        for a, b in merged:
            out.append({"pos": pos, "a": a, "b": b})
    return out


def _component_tables(page, cfg: LayoutConfig) -> list[tuple[list[dict], list[dict], tuple[float, float, float, float]]]:
    hs_raw, vs_raw = _raw_segments(page)
    hs = _merge_collinear(hs_raw, True, cfg.line_merge_tolerance_pt)
    vs = _merge_collinear(vs_raw, False, cfg.line_merge_tolerance_pt)
    segs = [("h", h) for h in hs] + [("v", v) for v in vs]
    parent = list(range(len(segs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    tol = cfg.intersection_tolerance_pt
    for i, (ki, si) in enumerate(segs):
        if ki != "h":
            continue
        for j, (kj, sj) in enumerate(segs):
            if kj != "v":
                continue
            if si["a"] - tol <= sj["pos"] <= si["b"] + tol and sj["a"] - tol <= si["pos"] <= sj["b"] + tol:
                union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(len(segs)):
        comps[find(i)].append(i)

    out = []
    for idxs in comps.values():
        hh = [segs[i][1] for i in idxs if segs[i][0] == "h"]
        vv = [segs[i][1] for i in idxs if segs[i][0] == "v"]
        if len(hh) < 2 or len(vv) < 2:
            continue
        x0 = min(min(h["a"] for h in hh), min(v["pos"] for v in vv))
        x1 = max(max(h["b"] for h in hh), max(v["pos"] for v in vv))
        y0 = min(min(h["pos"] for h in hh), min(v["a"] for v in vv))
        y1 = max(max(h["pos"] for h in hh), max(v["b"] for v in vv))
        if x1 - x0 < cfg.table_min_width_pt or y1 - y0 < cfg.table_min_height_pt:
            continue
        out.append((hh, vv, (x0, y0, x1, y1)))
    out.sort(key=lambda t: (t[2][1], t[2][0]))
    return out


def _overlap(a: float, b: float, c: float, d: float) -> float:
    return max(0.0, min(b, d) - max(a, c))


def _cluster_values(values: list[float], tol: float = 1.5) -> list[float]:
    vals = sorted(values)
    groups: list[list[float]] = []
    for v in vals:
        if groups and abs(v - sum(groups[-1]) / len(groups[-1])) <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _cell_text(page, rect: tuple[float, float, float, float]) -> str:
    entries: list[tuple[float, float, str]] = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            txt = "".join(s["text"] for s in ln["spans"])
            if not txt.strip():
                continue
            bb = ln["bbox"]
            cx = (bb[0] + bb[2]) / 2
            cy = (bb[1] + bb[3]) / 2
            if rect[0] <= cx <= rect[2] and rect[1] <= cy <= rect[3]:
                entries.append((cy, cx, normalize_inline(txt)))
    entries.sort(key=lambda t: (t[0], t[1]))
    main: list[str] = []
    marks: list[str] = []
    for _, _, t in entries:
        if t in ("®", "™"):
            marks.append(t)
        elif t:
            main.append(t)
    text = " ".join(main)
    if marks:
        text += "".join(marks)
    return normalize_inline(text)


def _extract_grid(page, hh: list[dict], vv: list[dict],
                  bbox: tuple[float, float, float, float]) -> tuple[list[str], list[str], list[_Cell], int, int]:
    xs = _cluster_values([v["pos"] for v in vv], 1.5)
    ys = _cluster_values([h["pos"] for h in hh], 1.5)
    nr = len(ys) - 1
    nc = len(xs) - 1
    if nr <= 0 or nc <= 0:
        return [], [], [], 0, 0
    parent = list(range(nr * nc))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def h_covers(y: float, x0: float, x1: float) -> bool:
        width = x1 - x0
        return any(
            abs(h["pos"] - y) <= 1.5 and _overlap(h["a"], h["b"], x0, x1) >= width * 0.8
            for h in hh
        )

    def v_covers(x: float, y0: float, y1: float) -> bool:
        height = y1 - y0
        return any(
            abs(v["pos"] - x) <= 1.5 and _overlap(v["a"], v["b"], y0, y1) >= height * 0.8
            for v in vv
        )

    for r in range(nr):
        for c in range(nc):
            idx = r * nc + c
            if r + 1 < nr and not h_covers(ys[r + 1], xs[c], xs[c + 1]):
                union(idx, (r + 1) * nc + c)
            if c + 1 < nc and not v_covers(xs[c + 1], ys[r], ys[r + 1]):
                union(idx, r * nc + c + 1)

    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for r in range(nr):
        for c in range(nc):
            groups[find(r * nc + c)].append((r, c))

    cells: list[_Cell] = []
    for idxs in groups.values():
        r0 = min(r for r, _ in idxs)
        r1 = max(r for r, _ in idxs)
        c0 = min(c for _, c in idxs)
        c1 = max(c for _, c in idxs)
        rect = (xs[c0], ys[r0], xs[c1 + 1], ys[r1 + 1])
        cells.append(_Cell(r0, r1, c0, c1, _cell_text(page, rect)))
    cells.sort(key=lambda c: (c.r0, c.c0))
    return xs, ys, cells, nr, nc


def _build_html(cells: list[_Cell], nr: int) -> str:
    lines = ["<table>", "  <tbody>"]
    for r in range(nr):
        row_cells = [c for c in cells if c.r0 == r]
        lines.append("    <tr>")
        for c in row_cells:
            attrs = []
            if c.r1 > c.r0:
                attrs.append(f'rowspan="{c.r1 - c.r0 + 1}"')
            if c.c1 > c.c0:
                attrs.append(f'colspan="{c.c1 - c.c0 + 1}"')
            attr = (" " + " ".join(attrs)) if attrs else ""
            lines.append(f"      <td{attr}>{escape(c.text)}</td>")
        lines.append("    </tr>")
    lines.append("  </tbody>")
    lines.append("</table>")
    return "\n".join(lines)


def _flat_rows(cells: list[_Cell], nr: int, nc: int) -> list[list[str]]:
    lookup: dict[tuple[int, int], str] = {}
    for c in cells:
        for r in range(c.r0, c.r1 + 1):
            for col in range(c.c0, c.c1 + 1):
                lookup[(r, col)] = c.text
    return [[lookup.get((r, c), "") for c in range(nc)] for r in range(nr)]


def detect_tables(doc: "fitz.Document", page_no: int, cfg: LayoutConfig) -> list[TableExtraction]:
    page = doc[page_no - 1]
    out: list[TableExtraction] = []
    for hh, vv, bbox in _component_tables(page, cfg):
        xs, ys, cells, nr, nc = _extract_grid(page, hh, vv, bbox)
        if nr <= 0 or nc <= 0 or not any(c.text for c in cells):
            continue
        html = _build_html(cells, nr)
        rows = _flat_rows(cells, nr, nc)
        png = render_clip_png(doc, page_no, bbox, scale=cfg.table_render_scale, pad=cfg.table_render_pad_pt)
        from rendering import pixel_size
        w, h = pixel_size(png)
        out.append(TableExtraction(
            page=page_no,
            bbox=bbox,
            table_html=html,
            flat_rows=rows,
            n_rows=nr,
            n_cols=nc,
            png_bytes=png,
            width_px=w,
            height_px=h,
        ))
    return out


def format_row_strings(columns: list[str], rows: list[list[str]]) -> list[str]:
    formatted: list[str] = []
    for row in rows:
        pairs = []
        for i, col in enumerate(columns):
            val = normalize_inline(row[i]) if i < len(row) else ""
            if val:
                pairs.append(f"{col}：{val}")
        formatted.append(" | ".join(pairs))
    return formatted
