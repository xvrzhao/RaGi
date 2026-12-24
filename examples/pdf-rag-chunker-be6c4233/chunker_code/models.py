"""Data models shared by extraction, table/figure handling and chunking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TableData:
    title: str
    caption: str
    columns: list[str]
    data_rows: list[list[str]]
    table_html: str
    page: int
    bbox: tuple[float, float, float, float]
    png_bytes: bytes
    width_px: int
    height_px: int
    context_before: str = ""
    context_after: str = ""
    has_printed_header: bool = False
    ref_id: str = ""

    @property
    def row_count(self) -> int:
        return len(self.data_rows)


@dataclass
class FigureData:
    caption: str
    page: int
    bbox: tuple[float, float, float, float]
    source_xref: int
    width_px: int
    height_px: int
    png_bytes: bytes
    ocr_text: str = ""
    ocr_confidence: Optional[float] = None
    context_before: str = ""
    context_after: str = ""
    ref_id: str = ""


@dataclass
class Block:
    kind: str  # heading / paragraph / list_item / table / figure
    page: int
    bbox: tuple[float, float, float, float]
    text: str = ""
    heading_level: int = 0
    heading_path: list[str] = field(default_factory=list)
    table: Optional[TableData] = None
    figure: Optional[FigureData] = None
    source: str = "live_text"


@dataclass
class ExtractionResult:
    pdf_path: str
    source_file: str
    doc_hash: str
    blocks: list[Block]
    page_analysis: list[dict[str, Any]]
    excluded_pages: list[dict[str, Any]]
    excluded_halves: list[dict[str, Any]]
    excluded_margins: list[dict[str, Any]]
    document_features: dict[str, Any]
    filtered_assets: list[dict[str, Any]]
    warnings: list[str]
    ocr_summary: dict[str, Any]
    figure_count: int
    table_count: int
