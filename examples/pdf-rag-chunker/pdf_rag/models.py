"""Shared data structures for the parsing pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Line:
    """A single visual text line in PDF point coordinates (origin top-left)."""

    text: str
    bbox: tuple[float, float, float, float]
    page: int
    half: str               # "L", "R" or "S" (single page)
    source: str             # "live" or "ocr"
    raw_text: str = ""
    confidence: Optional[float] = None
    font_size: Optional[float] = None
    font: str = ""
    bold: bool = False
    color: Optional[tuple[float, ...]] = None
    ink_dark: Optional[float] = None     # fraction of pixels darker than 140
    ink_stroke: Optional[float] = None   # fraction of pixels darker than 80
    heading_level: Optional[int] = None
    canonical_heading: Optional[str] = None
    book_page: Optional[int] = None
    role: str = "body"      # body / heading / caption / figure / icon / margin
    correction_notes: list[str] = field(default_factory=list)

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def is_heading(self) -> bool:
        return self.heading_level is not None


@dataclass
class Block:
    """A reading-order block before chunking."""

    kind: str               # heading / paragraph / list_item / table / figure / code
    page: int
    half: str
    book_page: Optional[int]
    bbox: tuple[float, float, float, float]
    text: str = ""
    level: Optional[int] = None
    lines: list[Line] = field(default_factory=list)
    source: str = "live"    # live / ocr / mixed / table / figure
    ocr_confidence: Optional[float] = None
    anchor_y: float = 0.0
    column: int = 0
    heading_path: list[str] = field(default_factory=list)
    table: Optional["TableData"] = None
    figure: Optional["FigureData"] = None
    code_language: Optional[str] = None

    def mean_ocr_confidence(self) -> Optional[float]:
        vals = [ln.confidence for ln in self.lines if ln.source == "ocr" and ln.confidence is not None]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 4)


@dataclass
class TableData:
    table_id: str
    page: int
    half: str
    book_page: Optional[int]
    bbox: tuple[float, float, float, float]
    columns: list[str]
    header_rows: list[list[str]]
    data_rows: list[list[str]]
    html: str
    has_printed_header: bool
    title: str = ""
    caption: str = ""
    context_before: str = ""
    context_after: str = ""
    image_uri: str = ""
    anchor_y: float = 0.0
    column: int = 0
    source: str = "live_text"
    warnings: list[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return len(self.data_rows)


@dataclass
class FigureData:
    image_id: str
    page: int
    half: str
    book_page: Optional[int]
    bbox: tuple[float, float, float, float]
    xref: int
    uri: str = ""
    width_px: Optional[int] = None
    height_px: Optional[int] = None
    caption: str = ""
    ocr_text: str = ""
    ocr_confidence: Optional[float] = None
    context_before: str = ""
    context_after: str = ""
    anchor_y: float = 0.0
    column: int = 0
    source: str = "embedded_image"
    ocr_line_count: int = 0
    ocr_low_conf_dropped: int = 0
    caption_lines: list[Line] = field(default_factory=list)


@dataclass
class PageHalfResult:
    """Extraction result for one logical page half."""

    page: int
    half: str
    book_page: Optional[int]
    role: str
    x_range: tuple[float, float]
    extraction: str          # excluded / live_text / ocr_vector_outline
    body_live_chars: int = 0
    ocr_line_total: int = 0
    ocr_line_used: int = 0
    ocr_confidences: list[float] = field(default_factory=list)
    items: list[Block] = field(default_factory=list)       # text blocks + figure/table blocks
    figures: list[FigureData] = field(default_factory=list)
    tables: list[TableData] = field(default_factory=list)
    line_accounting: dict[str, int] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    corrections: list[dict[str, Any]] = field(default_factory=list)
