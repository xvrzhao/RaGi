"""Embedded raster figure extraction (PNG assets + optional local OCR)."""

from __future__ import annotations

from typing import Any

import pymupdf as fitz

from config import FILTERED_EMBEDDED_IMAGES, LayoutConfig, OCRConfig
from models import FigureData
from ocr import VisionOCR
from rendering import render_clip_png


def extract_figures(doc: "fitz.Document", page_no: int, layout: LayoutConfig,
                    ocr: VisionOCR, ocr_cfg: OCRConfig) -> tuple[list[FigureData], list[dict[str, Any]]]:
    page = doc[page_no - 1]
    figures: list[FigureData] = []
    filtered: list[dict[str, Any]] = []
    for info in page.get_image_info(xrefs=True):
        xref = int(info.get("xref", 0))
        bbox_raw = info.get("bbox")
        if not bbox_raw:
            continue
        bbox = tuple(float(v) for v in bbox_raw)
        if (page_no, xref) in FILTERED_EMBEDDED_IMAGES:
            filtered.append({
                "page": page_no,
                "xref": xref,
                "bbox": [round(v, 2) for v in bbox],
                "width_px": int(info.get("width", 0)),
                "height_px": int(info.get("height", 0)),
                "reason": FILTERED_EMBEDDED_IMAGES[(page_no, xref)],
            })
            continue
        png = render_clip_png(doc, page_no, bbox, scale=layout.image_render_scale, pad=layout.image_render_pad_pt)
        ocr_result = ocr.recognize_png(png) if ocr_cfg.enabled else None
        figures.append(FigureData(
            caption="",
            page=page_no,
            bbox=bbox,
            source_xref=xref,
            width_px=int(info.get("width", 0)),
            height_px=int(info.get("height", 0)),
            png_bytes=png,
            ocr_text=ocr_result.text if ocr_result else "",
            ocr_confidence=ocr_result.confidence if ocr_result else None,
        ))
    figures.sort(key=lambda f: (f.bbox[1], f.bbox[0]))
    return figures, filtered
