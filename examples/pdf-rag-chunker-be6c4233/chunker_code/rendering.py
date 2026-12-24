"""Small helpers for text normalization and PDF region rendering."""

from __future__ import annotations

import re
from typing import Iterable

import pymupdf as fitz


def normalize_text(text: str) -> str:
    """Normalize NBSP / repeated horizontal whitespace while keeping newlines."""
    text = (text or "").replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def normalize_inline(text: str) -> str:
    return normalize_text(text).replace("\n", " ")


def render_clip_png(doc: "fitz.Document", page_no: int, bbox: Iterable[float],
                    scale: float, pad: float = 0.0) -> bytes:
    """Render a PDF-point rectangle on a white background to PNG bytes."""
    page = doc[page_no - 1]
    x0, y0, x1, y1 = [float(v) for v in bbox]
    clip = fitz.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    clip = clip & page.rect
    if clip.is_empty:
        raise ValueError(f"empty render clip on page {page_no}: {bbox}")
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    return pix.tobytes("png")


def pixel_size(png_bytes: bytes) -> tuple[int, int]:
    from PIL import Image
    import io
    with Image.open(io.BytesIO(png_bytes)) as im:
        return im.width, im.height
