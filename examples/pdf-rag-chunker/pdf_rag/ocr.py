"""macOS Vision OCR wrapper (no network, no VLM).

The document's body text on most pages is outlined into vector paths, so the
text layer cannot be extracted.  We render each logical page half at high
resolution and call the Vision framework through a small compiled Swift helper.
Results (PDF-point coordinates, confidences and ink-density cues) are cached as
JSON keyed by the PDF content hash so repeated runs are deterministic and fast.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pymupdf as fitz
from PIL import Image

from .config import OCRConfig

SWIFT_SOURCE = Path(__file__).parent / "swift" / "vision_ocr.swift"


@dataclass
class RawOCRLine:
    text: str
    bbox: tuple[float, float, float, float]
    confidence: float
    ink_dark: Optional[float] = None
    ink_stroke: Optional[float] = None


class VisionOCR:
    def __init__(self, cfg: OCRConfig, doc_hash: str, source_pdf: Path, use_cache: bool = True,
                 project_root: Path | None = None):
        self.cfg = cfg
        self.doc_hash = doc_hash
        self.source_pdf = Path(source_pdf)
        self.use_cache = use_cache
        root = project_root or Path(__file__).resolve().parent.parent
        self.cache_root = (root / cfg.cache_dir).resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.binary = self._ensure_binary()

    # -- helper binary -----------------------------------------------------
    def _ensure_binary(self) -> Path:
        bin_path = self.cache_root / "vision_ocr"
        if bin_path.exists() and bin_path.stat().st_mtime >= SWIFT_SOURCE.stat().st_mtime:
            return bin_path
        swiftc = shutil.which("swiftc")
        if not swiftc:
            raise RuntimeError(
                "macOS Vision OCR helper requires `swiftc` (Xcode Command Line Tools); "
                "swiftc was not found on PATH"
            )
        tmp = bin_path.with_suffix(".tmp")
        proc = subprocess.run(
            [swiftc, "-O", str(SWIFT_SOURCE), "-o", str(tmp)],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"failed to compile Vision OCR helper:\n{proc.stderr}")
        tmp.replace(bin_path)
        return bin_path

    # -- public API --------------------------------------------------------
    def recognize_half(self, doc: "fitz.Document", page_no: int, half: str,
                       clip: "fitz.Rect") -> list[RawOCRLine]:
        """OCR one logical half page. page_no is 1-based; clip is in PDF points."""
        key = hashlib.sha1(
            f"{self.doc_hash}|p{page_no}|{half}|{self.cfg.render_scale}|"
            f"{','.join(self.cfg.languages)}|{self.cfg.recognition_level}|v3".encode()
        ).hexdigest()[:16]
        cache_dir = self.cache_root / self.doc_hash[:12] / "ocr"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_json = cache_dir / f"p{page_no:02d}_{half}_s{self.cfg.render_scale:g}_{key}.json"
        png_path = cache_json.with_suffix(".png")

        if self.use_cache and cache_json.exists():
            payload = json.loads(cache_json.read_text(encoding="utf-8"))
            return self._from_payload(payload)

        page = doc[page_no - 1]
        pix = page.get_pixmap(
            matrix=fitz.Matrix(self.cfg.render_scale, self.cfg.render_scale),
            clip=clip, alpha=False,
        )
        png_path.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(png_path))
        payload = self._run_vision(png_path, clip)
        if self.use_cache:
            cache_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        return self._from_payload(payload)

    # -- internals ---------------------------------------------------------
    def _run_vision(self, png_path: Path, clip: "fitz.Rect") -> dict:
        langs = ",".join(self.cfg.languages)
        proc = subprocess.run(
            [str(self.binary), str(png_path), langs, self.cfg.recognition_level],
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Vision OCR failed for {png_path}: {proc.stderr.decode('utf-8', 'replace')}")
        raw = json.loads(proc.stdout.decode("utf-8"))
        img = Image.open(png_path).convert("L")
        arr = np.asarray(img)
        h_px, w_px = arr.shape
        sx = clip.width / float(raw["width"])
        sy = clip.height / float(raw["height"])

        lines: list[dict] = []
        for r in raw["results"]:
            x0, y0, x1, y1 = r["bbox_pixels"]
            xa, ya, xb, yb = max(0, int(x0)), max(0, int(y0)), min(w_px, int(np.ceil(x1))), min(h_px, int(np.ceil(y1)))
            crop = arr[ya:yb, xa:xb]
            if crop.size:
                ink_dark = float((crop < 140).mean())
                ink_stroke = float((crop < 80).mean())
            else:
                ink_dark = ink_stroke = None
            text = str(r["text"]).strip()
            if not text:
                continue
            lines.append({
                "text": text,
                "confidence": float(r["confidence"]),
                "bbox": [
                    round(clip.x0 + x0 * sx, 2),
                    round(clip.y0 + y0 * sy, 2),
                    round(clip.x0 + x1 * sx, 2),
                    round(clip.y0 + y1 * sy, 2),
                ],
                "ink_dark": None if ink_dark is None else round(ink_dark, 4),
                "ink_stroke": None if ink_stroke is None else round(ink_stroke, 4),
            })
        lines.sort(key=lambda d: (round(d["bbox"][1], 1), d["bbox"][0]))
        return {"width_px": raw["width"], "height_px": raw["height"], "lines": lines}

    @staticmethod
    def _from_payload(payload: dict) -> list[RawOCRLine]:
        out = []
        for r in payload["lines"]:
            b = r["bbox"]
            out.append(RawOCRLine(
                text=r["text"],
                bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                confidence=float(r["confidence"]),
                ink_dark=r.get("ink_dark"),
                ink_stroke=r.get("ink_stroke"),
            ))
        return out
