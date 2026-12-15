"""Embedded image extraction, alpha-mask handling, figure filtering and
vector-graphics classification."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Iterable, Optional

import pymupdf as fitz
from PIL import Image

from .config import (
    EXCLUDED_HALF_REASONS,
    FILTERED_EMBEDDED_IMAGES,
    PAGE_ROLES,
    VECTOR_ICON_REGIONS,
)


def half_name_for_rect(rect: "fitz.Rect", page_width: float, is_spread: bool) -> str:
    if not is_spread:
        return "S"
    return "L" if (rect.x0 + rect.x1) / 2 < page_width / 2 else "R"


def book_page_for(pdf_page: int, half: str) -> Optional[int]:
    if pdf_page == 1:
        return None
    if half == "L":
        v = 2 * pdf_page - 4
        return v if v > 0 else None
    if half == "R":
        return 2 * pdf_page - 3
    return None


def extract_image_png(doc: "fitz.Document", xref: int, smask: int, out_path: Path) -> tuple[int, int]:
    """Extract an embedded image and composite its PDF soft mask on white.

    PyMuPDF's extract_image returns the raw base image; transparent areas are
    kept in a separate /SMask xref.  Ignoring the smask turns figures into black
    rectangles, so we combine base RGB + smask alpha explicitly and save PNG.
    """
    info = doc.extract_image(xref)
    base = Image.open(io.BytesIO(info["image"])).convert("RGB")
    if smask:
        sinfo = doc.extract_image(smask)
        mask = Image.open(io.BytesIO(sinfo["image"]))
        if mask.mode == "RGBA":
            mask = mask.getchannel("A")
        elif mask.mode not in ("L", "1"):
            mask = mask.convert("L")
        if mask.size != base.size:
            mask = mask.resize(base.size)
        rgba = base.convert("RGBA")
        rgba.putalpha(mask)
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        base = bg.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base.save(out_path, format="PNG", optimize=True)
    return base.size


def embedded_occurrences(doc: "fitz.Document", page_no: int, half: str,
                         is_spread: bool) -> list[dict[str, Any]]:
    """All embedded image occurrences whose center lies in the half page."""
    page = doc[page_no - 1]
    w = page.rect.width
    lo, hi = (0.0, w / 2.0) if half == "L" else ((w / 2.0, w) if half == "R" else (0.0, w))
    out = []
    for im in page.get_images(full=True):
        xref, smask, iw, ih = im[0], im[1], im[2], im[3]
        for r in page.get_image_rects(xref):
            cx = (r.x0 + r.x1) / 2.0
            if lo <= cx < hi:
                out.append({
                    "xref": xref, "smask": smask,
                    "rect": (float(r.x0), float(r.y0), float(r.x1), float(r.y1)),
                    "pixel_width": iw, "pixel_height": ih,
                    "bits": im[4], "colorspace": im[5],
                })
    out.sort(key=lambda d: (round(d["rect"][1], 1), d["rect"][0]))
    return out


def collect_embedded_image_inventory(doc: "fitz.Document") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Classify every embedded-image occurrence in the document.

    Returns (kept_occurrences, filtered_occurrences) for reporting.  Kept figures
    in excluded halves are still reported as filtered because their pages are not
    chunked.
    """
    kept: list[dict[str, Any]] = []
    filtered: list[dict[str, Any]] = []
    for page_index in range(doc.page_count):
        page = doc[page_index]
        page_no = page_index + 1
        is_spread = page.rect.width >= 800
        for im in page.get_images(full=True):
            xref = im[0]
            for r in page.get_image_rects(xref):
                half = half_name_for_rect(r, page.rect.width, is_spread)
                role = PAGE_ROLES.get(page_no, {}).get(half, "content")
                rec = {
                    "page": page_no, "half": half, "xref": xref,
                    "bbox": [round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)],
                    "pixel_size": [im[2], im[3]],
                }
                if role != "content":
                    rec["reason"] = f"excluded_half:{role} ({EXCLUDED_HALF_REASONS.get(role, role)})"
                    filtered.append(rec)
                elif (page_no, half, xref) in FILTERED_EMBEDDED_IMAGES:
                    rec["reason"] = "logo_or_icon: " + FILTERED_EMBEDDED_IMAGES[(page_no, half, xref)]
                    filtered.append(rec)
                else:
                    kept.append(rec)
    return kept, filtered


def vector_icon_regions(page_no: int, half: str) -> list[dict[str, Any]]:
    return [r for r in VECTOR_ICON_REGIONS if r["page"] == page_no and r["half"] == half]


def _rect_union(rects: Iterable["fitz.Rect"]) -> "fitz.Rect":
    out = fitz.Rect()
    for r in rects:
        out |= r
    return out


def inspect_vector_graphics(page: "fitz.Page", page_no: int, half: str,
                            text_bboxes: list[tuple[float, float, float, float]],
                            excluded_rects: list[tuple[float, float, float, float]],
                            icon_rects: list[tuple[float, float, float, float]],
                            layout: Any) -> dict[str, Any]:
    """Classify vector drawings on a half page.

    In this guide all vector art is either outlined text (matched by OCR/live
    line boxes), table rules, blue header/footer page furniture, thin dividers,
    certification/environment icons, or callout leader lines.  As a safety net we
    still detect residual dense clusters as vector-figure candidates and report
    them; the pipeline has a rendering hook for such regions (none are expected in
    this document).
    """
    page_rect = page.rect
    lo, hi = (page_rect.width / 2.0 if half == "R" else 0.0,
              page_rect.width if half == "R" else page_rect.width / 2.0)
    text_rects = [fitz.Rect(b) for b in text_bboxes]
    excl = [fitz.Rect(b) for b in excluded_rects]
    icons = [fitz.Rect(b) for b in icon_rects]

    counts = {
        "vertical_or_horizontal_rules": 0,
        "inside_table_region": 0,
        "inside_embedded_figure": 0,
        "inside_icon_region": 0,
        "outlined_text": 0,
        "callout_lines_and_other": 0,
        "vector_figure_candidates": 0,
    }
    residual: list[tuple[float, float, float, float]] = []
    for d in page.get_drawings():
        r = d["rect"]
        cx = (r.x0 + r.x1) / 2.0
        if not (lo <= cx <= hi):
            continue
        # page furniture (blue header/footer bars, full-width rules)
        if r.y1 <= layout.page_top_margin_pt + 8 or r.y0 >= layout.page_bottom_margin_pt - 8:
            counts["vertical_or_horizontal_rules"] += 1
            continue
        if any(r.intersects(x) for x in excl):
            counts["inside_table_region"] += 1
            continue
        if any(r.intersects(x) for x in icons):
            counts["inside_icon_region"] += 1
            continue
        if any(r.intersects(t) for t in text_rects):
            counts["outlined_text"] += 1
            continue
        # thin rules / column dividers
        if (r.height <= 2.5 and r.width >= 60) or (r.width <= 2.5 and r.height >= 80):
            counts["vertical_or_horizontal_rules"] += 1
            continue
        # small callout leader lines, arrow heads, small marks
        if r.width * r.height < 2500.0:
            counts["callout_lines_and_other"] += 1
            continue
        residual.append((r.x0, r.y0, r.x1, r.y1))

    # Cluster residual shapes; a large multi-path cluster would be a vector diagram.
    clusters: list[dict[str, Any]] = []
    for rect in residual:
        fr = fitz.Rect(rect)
        placed = False
        for c in clusters:
            cr = fitz.Rect(c["bbox"])
            if fitz.Rect(cr.x0 - 8, cr.y0 - 8, cr.x1 + 8, cr.y1 + 8).intersects(fr):
                c["bbox"] = tuple(cr | fr)
                c["n"] += 1
                placed = True
                break
        if not placed:
            clusters.append({"bbox": rect, "n": 1})
    # merge clusters once
    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                a = fitz.Rect(clusters[i]["bbox"])
                b = fitz.Rect(clusters[j]["bbox"])
                if fitz.Rect(a.x0 - 8, a.y0 - 8, a.x1 + 8, a.y1 + 8).intersects(b):
                    clusters[i]["bbox"] = tuple(a | b)
                    clusters[i]["n"] += clusters[j]["n"]
                    clusters.pop(j)
                    changed = True
                    break
            if changed:
                break
    vector_figures = []
    for c in clusters:
        x0, y0, x1, y1 = c["bbox"]
        if c["n"] >= 4 and (x1 - x0) >= 50 and (y1 - y0) >= 40:
            vector_figures.append({"page": page_no, "half": half,
                                   "bbox": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                                   "path_count": c["n"]})
    counts["vector_figure_candidates"] = len(vector_figures)
    counts["callout_lines_and_other"] += sum(c["n"] for c in clusters if c not in vector_figures and c["n"] < 4)
    return {"counts": counts, "vector_figures": vector_figures}


def render_clip_png(page: "fitz.Page", bbox: tuple[float, float, float, float], out_path: Path,
                    scale: float = 3.0, pad: float = 2.0) -> None:
    x0, y0, x1, y1 = bbox
    clip = fitz.Rect(max(0, x0 - pad), max(0, y0 - pad),
                     min(page.rect.width, x1 + pad), min(page.rect.height, y1 + pad))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    pix.save(str(out_path))
