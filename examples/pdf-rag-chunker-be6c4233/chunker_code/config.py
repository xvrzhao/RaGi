"""Central configuration and the document profile for KSM137-user-guide.pdf."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PARSER_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Tunable parameters
# ---------------------------------------------------------------------------


@dataclass
class ChunkConfig:
    # Token budget measured with the embedding model tokenizer on embedding_text
    # (heading path + content).
    target_min_tokens: int = 500
    target_max_tokens: int = 800
    hard_max_tokens: int = 8192
    min_chunk_tokens: int = 100
    overlap_ratio: float = 0.10
    embedding_model: str = "BAAI/bge-m3"
    tokenizer_local_only: bool = True

    def validate(self) -> None:
        if not (0 < self.target_min_tokens <= self.target_max_tokens):
            raise ValueError("target_min_tokens must be in (0, target_max_tokens]")
        if self.target_max_tokens > self.hard_max_tokens:
            raise ValueError("target_max_tokens must not exceed hard_max_tokens")
        if self.hard_max_tokens <= 0:
            raise ValueError("hard_max_tokens must be positive")
        if self.min_chunk_tokens < 0 or self.overlap_ratio < 0:
            raise ValueError("min_chunk_tokens and overlap_ratio must be >= 0")


@dataclass
class LayoutConfig:
    # Running header/footer live outside these margins.
    header_bottom_pt: float = 35.0
    footer_top_pt: float = 758.0
    # Margin of a rendered table crop around the detected border.  Keep this
    # small: adjacent condition text sits ~2 pt above/below some tables.
    table_render_pad_pt: float = 0.5
    table_render_scale: float = 3.0
    # Margin/scale of a rendered figure crop.  4.5 is close to the native
    # resolution of the embedded charts and gives reliable Vision OCR.
    image_render_pad_pt: float = 1.5
    image_render_scale: float = 4.5
    # Minimum vector lattice size to be considered a table.
    table_min_width_pt: float = 120.0
    table_min_height_pt: float = 24.0
    line_merge_tolerance_pt: float = 1.8
    intersection_tolerance_pt: float = 2.5


@dataclass
class OCRConfig:
    engine: str = "macos_vision"
    languages: tuple[str, ...] = ("zh-Hans", "en-US")
    recognition_level: str = "accurate"
    figure_text_min_confidence: float = 0.45
    # OCR results are cached under chunker_code/.cache/ocr.
    cache_dir: str = ".cache"
    enabled: bool = True


@dataclass
class AppConfig:
    work_dir: Path
    output_dir: Path
    code_dir: Path
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)

    def validate(self) -> None:
        self.chunking.validate()


# ---------------------------------------------------------------------------
# Document profile: KSM137-user-guide.pdf (10 pages, single column, live text)
# ---------------------------------------------------------------------------

DOC_TITLE = "KSM137 乐器话筒"

# Cover and table of contents are non-content pages.
EXCLUDED_PAGES: dict[int, str] = {
    1: "front cover (non-content)",
    2: "table of contents (removed per spec)",
}

# Embedded images that are inline decorations / icons rather than figures.
# Page 4 shows three tiny switch-response glyphs inside the running text.
FILTERED_EMBEDDED_IMAGES: dict[tuple[int, int], str] = {
    (4, 106): "inline low-frequency switch response glyph (icon/decoration)",
    (4, 108): "inline low-frequency switch response glyph (icon/decoration)",
    (4, 110): "inline low-frequency switch response glyph (icon/decoration)",
}

# Column headers for the five bordered tables.  The printed tables have no
# header row; these labels come from the section heading / adjacent condition
# text so every data row can carry self-describing key: value pairs.
TABLE_COLUMNS: dict[str, list[str]] = {
    "最大声压级": ["状态", "负载", "最大声压级"],
    "动态范围": ["负载", "动态范围"],
    "削波电平": ["负载", "削波电平"],
    "提供的附件": ["附件", "型号"],
    "可选配附件": ["附件", "型号"],
}

# Text blocks on page 8 below the last specification value (footnotes) and the
# three figures at the top of page 9 are visually part of the 规格 chapter but
# have no separate printed heading.  Assign them to the parent heading path.
SPEC_PARENT_PATH = ["规格"]
PAGE8_SPEC_TAIL_Y = 450.0
PAGE9_SPEC_HEAD_Y = 425.0


def resolve_heading_path_override(page_no: int, bbox: tuple[float, float, float, float]) -> list[str] | None:
    """Return a forced heading path for unheaded blocks, if any."""
    if page_no == 8 and bbox[1] >= PAGE8_SPEC_TAIL_Y:
        return list(SPEC_PARENT_PATH)
    if page_no == 9 and bbox[1] < PAGE9_SPEC_HEAD_Y:
        return list(SPEC_PARENT_PATH)
    return None
