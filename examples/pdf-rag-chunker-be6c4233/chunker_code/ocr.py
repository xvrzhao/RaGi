"""Local macOS Vision OCR wrapper for figure text (no network, no VLM)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config import OCRConfig

SWIFT_SOURCE = Path(__file__).resolve().parent / "swift" / "vision_ocr.swift"


@dataclass
class OCRLine:
    text: str
    confidence: float


@dataclass
class OCRResult:
    lines: list[OCRLine]
    text: str
    confidence: Optional[float]


class VisionOCR:
    def __init__(self, cfg: OCRConfig, cache_root: Path, use_cache: bool = True):
        self.cfg = cfg
        self.cache_root = cache_root
        self.use_cache = use_cache
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.binary: Optional[Path] = None
        self.error: Optional[str] = None
        if cfg.enabled:
            try:
                self.binary = self._ensure_binary()
            except Exception as exc:  # pragma: no cover - platform specific
                self.error = str(exc)

    def _ensure_binary(self) -> Path:
        bin_path = self.cache_root / "vision_ocr"
        if bin_path.exists() and bin_path.stat().st_mtime >= SWIFT_SOURCE.stat().st_mtime:
            return bin_path
        swiftc = shutil.which("swiftc")
        if not swiftc:
            raise RuntimeError("swiftc not found; macOS Vision OCR helper unavailable")
        tmp = bin_path.with_suffix(".tmp")
        proc = subprocess.run(
            [swiftc, "-O", str(SWIFT_SOURCE), "-o", str(tmp)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"failed to compile Vision OCR helper: {proc.stderr[:500]}")
        tmp.replace(bin_path)
        return bin_path

    def recognize_png(self, png_bytes: bytes) -> OCRResult:
        if not png_bytes:
            return OCRResult([], "", None)
        key = hashlib.sha1(png_bytes).hexdigest()
        cache_dir = self.cache_root / "ocr"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_json = cache_dir / f"{key}.json"
        payload: Optional[dict] = None
        if self.use_cache and cache_json.exists():
            try:
                payload = json.loads(cache_json.read_text(encoding="utf-8"))
            except Exception:
                payload = None
        if payload is None:
            if self.binary is None:
                return OCRResult([], "", None)
            with tempfile.NamedTemporaryFile(suffix=".png", dir=cache_dir, delete=False) as fh:
                fh.write(png_bytes)
                tmp_png = Path(fh.name)
            try:
                langs = ",".join(self.cfg.languages)
                proc = subprocess.run(
                    [str(self.binary), str(tmp_png), langs, self.cfg.recognition_level],
                    capture_output=True,
                )
                if proc.returncode != 0:
                    return OCRResult([], "", None)
                raw = json.loads(proc.stdout.decode("utf-8"))
            finally:
                tmp_png.unlink(missing_ok=True)
            payload = {"results": raw.get("results", [])}
            if self.use_cache:
                cache_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        lines: list[tuple[float, float, str, float]] = []
        for r in payload.get("results", []):
            text = " ".join(str(r.get("text", "")).split())
            if not text:
                continue
            conf = float(r.get("confidence", 0.0))
            if conf < self.cfg.figure_text_min_confidence:
                continue
            box = r.get("bbox_pixels") or [0, 0, 0, 0]
            lines.append((float(box[1]), float(box[0]), text, conf))
        lines.sort(key=lambda t: (round(t[0], 1), t[1]))
        # De-duplicate consecutive identical lines.
        dedup: list[tuple[float, float, str, float]] = []
        for item in lines:
            if dedup and dedup[-1][2] == item[2]:
                continue
            dedup.append(item)
        ocr_lines = [OCRLine(text=t, confidence=c) for _, _, t, c in dedup]
        text = "\n".join(l.text for l in ocr_lines)
        avg = round(sum(l.confidence for l in ocr_lines) / len(ocr_lines), 4) if ocr_lines else None
        return OCRResult(ocr_lines, text, avg)
