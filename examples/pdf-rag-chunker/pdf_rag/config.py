"""Central configuration and the document profile for the SSL 2 user guide.

All tunable knobs live here.  The SSL 2 profile captures document-level facts that
cannot be inferred reliably from the file alone (page roles, canonical heading tree,
OCR correction rules, vector icon regions, ...).  Everything else is derived from
the PDF itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

PARSER_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Tunable parameters
# ---------------------------------------------------------------------------


@dataclass
class ChunkConfig:
    # Token budget (measured with the embedding model tokenizer, including the
    # prepended heading path; see token_utils.build_embedding_text).
    target_min_tokens: int = 500
    target_max_tokens: int = 800
    hard_max_tokens: int = 8192
    min_chunk_tokens: int = 100
    overlap_ratio: float = 0.10
    # Embedding model whose tokenizer is authoritative for token_count.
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
class OCRConfig:
    engine: str = "macos_vision"
    # Logical page halves are rendered at 4x (about 2382x3368 px for A4).
    render_scale: float = 4.0
    languages: tuple[str, ...] = ("zh-Hans", "en-US")
    recognition_level: str = "accurate"
    # Body lines are never dropped because of confidence (low confidence is warned).
    # Text inside figures is noisier: keep lines at/above this confidence.
    figure_text_min_confidence: float = 0.45
    low_confidence_line_threshold: float = 0.35
    # Vision reports coarse confidence buckets (1.0 / 0.5 / 0.3); 0.5 is normal
    # for mixed Chinese-Latin lines, 0.3 is treated as uncertain.
    low_confidence_page_avg_threshold: float = 0.60
    low_confidence_page_ratio_threshold: float = 0.15  # share of lines <= 0.35
    # Cache directory for compiled Vision helper and JSON OCR results.
    cache_dir: str = ".cache/pdf_rag"


@dataclass
class LayoutConfig:
    page_top_margin_pt: float = 52.0      # running headers live above this line
    page_bottom_margin_pt: float = 760.0  # footers live below this line
    spread_min_width_pt: float = 800.0    # wider pages are treated as 2-up spreads
    # Live-text halves with fewer body characters than this need OCR.
    live_text_min_chars: int = 150
    # Paragraph / line reconstruction.
    paragraph_gap_pt: float = 18.0
    line_fragment_gap_pt: float = 25.0
    caption_gap_pt: float = 10.0
    caption_continuation_gap_pt: float = 16.0
    figure_callout_band_pt: float = 35.0
    # Tables: horizontal border alignment tolerance and maximum row gap.
    table_line_tolerance_pt: float = 1.5
    # The tallest printed row (digital-audio multi-line cell) is ~28.6 pt;
    # consecutive tables are separated by >= 43 pt.
    table_max_row_gap_pt: float = 34.0
    table_min_width_pt: int = 300
    table_caption_gap_pt: float = 24.0
    # Text margin used when restoring list indentation / grouping.
    indent_tolerance_pt: float = 8.0
    # Rendering DPI multiplier for table crop images.
    table_crop_scale: float = 3.0


@dataclass
class ImageConfig:
    save_format: str = "png"
    ocr_text_min_confidence: float = 0.45
    # Assets are saved relative to output_dir.
    images_subdir: str = "assets/images"
    tables_subdir: str = "assets/tables"


@dataclass
class AppConfig:
    input_pdf: Path = Path("SSL 2 声卡用户指南.pdf")
    output_dir: Path = Path("rag_output")
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    images: ImageConfig = field(default_factory=ImageConfig)
    use_ocr_cache: bool = True
    profile: str = "ssl2_user_guide"

    def with_overrides(self, **kwargs: Any) -> "AppConfig":
        """Return a copy with top-level or chunking overrides applied."""
        chunk_keys = set(ChunkConfig.__dataclass_fields__)
        chunk_updates = {k: kwargs.pop(k) for k in list(kwargs) if k in chunk_keys}
        cfg = replace(self, **kwargs)
        if chunk_updates:
            cfg = replace(cfg, chunking=replace(self.chunking, **chunk_updates))
        cfg.chunking.validate()
        return cfg


# ---------------------------------------------------------------------------
# Document profile: SSL 2 声卡用户指南 (14 PDF pages, 2-up spreads)
# ---------------------------------------------------------------------------

# Halves of a spread: "L" is the left book page and "R" the right book page.
# PDF page 1 is a single front cover.  On spread pages the book page numbers are:
#   left = 2 * pdf_page - 4  (0 means unnumbered / credits)
#   right = 2 * pdf_page - 3
PAGE_ROLES: dict[int, dict[str, str]] = {
    1: {"S": "front_cover"},
    2: {"L": "credits", "R": "content"},
    3: {"L": "toc", "R": "content"},
    4: {"L": "content", "R": "content"},
    5: {"L": "content", "R": "content"},
    6: {"L": "content", "R": "content"},
    7: {"L": "content", "R": "content"},
    8: {"L": "content", "R": "content"},
    9: {"L": "content", "R": "content"},
    10: {"L": "content", "R": "content"},
    11: {"L": "content", "R": "content"},
    12: {"L": "content", "R": "content"},
    13: {"L": "content", "R": "content"},
    14: {"L": "content", "R": "back_cover"},
}

# Why a page half was excluded from chunking (only the left/right half, not the
# whole PDF page, for front matter spreads).
EXCLUDED_HALF_REASONS: dict[str, str] = {
    "front_cover": "front cover (non-content)",
    "credits": "copyright / credits page (non-content)",
    "toc": "table of contents page (removed per requirement)",
    "back_cover": "back cover (non-content)",
}

# Live-text halves.  All other content halves have their body text converted to
# vector outlines by InDesign (fill-path) and therefore require OCR.
# page 3 right: overview + comparison table (live text)
# page 12 left/right, page 13 left: specifications (live text + vector table borders)
LIVE_HALVES: set[tuple[int, str]] = {
    (3, "R"),
    (12, "L"),
    (12, "R"),
    (13, "L"),
}

# Canonical heading tree derived from the printed table of contents (book p.2),
# the 24pt blue chapter headings, medium 13.3pt section headings, bold labels,
# and numbering (e.g. the rear-panel items 1-5).  The TOC page itself is never
# chunked; only this hierarchy is reused.  Levels are 1-4.
HEADING_TREE: list[tuple[int, str]] = [
    (1, "SSL 2 入门简介"),
    (2, "从Abbey Road到你的桌面"),
    (2, "技术卓越成就尽兴创作"),
    (2, "站在巨人的肩膀上"),
    (2, "开始你的SSL旅程"),

    (1, "总览"),
    (2, "什么是SSL 2？"),
    (2, "功能"),
    (2, "SSL 2 对比 SSL 2+"),

    (1, "开始使用"),
    (2, "开箱"),
    (2, "USB线缆和电源"),
    (2, "USB 拓展器"),
    (2, "安全须知"),
    (2, "系统要求"),
    (2, "注册你的SSL 2"),
    (2, "SSL Production Pack 是什么？"),
    (3, "内含什么？"),
    (4, "DAW"),
    (4, "虚拟软件、采样和采样播放器"),
    (4, "SSL 原生插件"),
    (2, "快速开始/安装"),
    (2, "什么都听不到？"),
    (2, "选择SSL 2作为你的DAW音频设备"),
    (3, "Pro Tools | First 设置"),
    (3, "Ableton Live Lite 设置"),

    (1, "前控制面板"),
    (2, "Input Channels 输入通道"),
    (3, "+48V"),
    (3, "LINE"),
    (3, "HI-Z"),
    (3, "LED METERING"),
    (3, "GAIN"),
    (3, "LEGACY 4K - 模拟增强效果"),
    (2, "监听部分"),
    (3, "MONITOR MIX（右上角的控制器）"),
    (3, "绿色USB灯"),
    (3, "MONITOR LEVEL"),
    (3, "PHONES"),

    (1, "后面板连接"),
    (3, "1 - INPUTS 1& 2: Combo XLR / 1/4\" Jack Input Sockets"),
    (3, "2 - BALANCED LINE OUTPUTS 1& 2: 1/4\" TRS Jack Output Sockets"),
    (3, "3 - PHONES: 1/4\" Output Jack"),
    (3, "4 - USB 2.0 Port: 'C' Type Connector"),
    (3, "5 - K: Kensington Security Slot"),

    (1, "连接示范"),
    (2, "连接总览"),
    (2, "连接你的音箱和耳机"),
    (2, "选择你的输入并设置音量"),
    (3, "动圈话筒"),
    (3, "电容话筒"),
    (3, "键盘和其他线路信号的信号源"),
    (3, "电吉他和贝斯（高阻音源）"),
    (2, "监听你的输入信号"),
    (3, "如何使用STEREO按钮"),
    (2, "设置你的DAW以开始录音"),
    (3, "设置你的DAW曲目"),
    (3, "低延时 - 使用Monitor Mix控制器"),
    (3, "对于录制来说，延迟是一个什么样的存在？"),
    (3, "如何在录音和回放时使用Monitor Mix Control"),
    (2, "听到了两个声音？"),
    (2, "DAW缓冲大小"),
    (2, "采样率"),
    (3, "采样率是什么意思？"),
    (3, "我需要变更采样率吗？"),
    (3, "我要如何改变采样率？"),

    (1, "SSL USB 控制面板（仅Windows）"),
    (2, "安全模式"),

    (1, "技术参数"),
    (2, "音频性能参数"),
    (3, "话筒输入"),
    (3, "线路输入"),
    (3, "乐器输入"),
    (3, "监听输出（平衡）"),
    (3, "耳机输出"),
    (3, "数字音频"),
    (3, "物理接口"),
    (4, "模拟输入1和2"),
    (4, "模拟输出"),
    (3, "后面板其他接口"),
    (3, "前面板LED灯"),
    (3, "重量&长宽高"),

    (1, "问题帮助 & FAQ"),

    (1, "重要的安全提示"),
    (2, "通常的安全提示"),
    (2, "欧洲合格认证"),
    (2, "电磁兼容"),
    (2, "RoHS 相关信息"),
    (2, "关于欧盟用户处理废电子电机设备指令的说明"),
    (2, "美国联邦通信委员会认证"),
    (2, "加拿大工业标准认证"),
    (2, "环境"),
]

# Synthesized column headers for bordered 2-column specification tables that
# have no printed header row (the first column is the parameter name).
SPEC_TABLE_HEADERS: tuple[str, str] = ("参数", "值")

# Conservative, logged OCR fixes for reproducible Vision confusions.  Applied
# per line and again after paragraph joining; every application is recorded in
# report.json (corrections_applied), never silent.
# (regex, replacement, reason)
OCR_CORRECTIONS: list[tuple[str, str, str]] = [
    (r"^M[Aa]bbey Road到你的桌面$", "从Abbey Road到你的桌面", "OCR misread 从 as M in heading"),
    (r"作力输入", "作为输入", "OCR 为→力"),
    (r"ASIO/WDN", "ASIO/WDM", "OCR M→N"),
    (r"Pro Tools First", "Pro Tools | First", "thin vertical bar missed by OCR"),
    (r"Pro Tools\|\s+First", "Pro Tools | First", "normalize spacing in product name"),
    (r"因内这些输出", "因为这些输出", "OCR 为→内"),
    (r"因它们的声音", "因为它们的声音", "OCR 为→它们"),
    (r"人身和木吉他", "人声和木吉他", "OCR 声→身"),
    (r"HI-2", "HI-Z", "OCR Z→2"),
    (r"己经", "已经", "OCR 已→己"),
    (r"钩上的", "勾上的", "OCR 勾→钩"),
    (r"combo XIR", "combo XLR", "OCR L→I"),
    (r"^Im长", "1m长", "OCR 1m→Im"),
    (r"Live Lite™M", "Live Lite™", "OCR trailing M artefact"),
    (r"Pharrel1", "Pharrell", "OCR ll→1"),
    (r"Tinbaland", "Timbaland", "OCR m→n"),
    (r"虛拟软件", "虚拟软件", "traditional glyph variant"),
    (r"—一", "——", "OCR em dash misread"),
    (r"⋯•⋯", "⋯⋯", "OCR ellipsis artefact"),
    (r"MONITOR LEVEL\.控制器", "MONITOR LEVEL控制器", "OCR punctuation artefact"),
    (r"MONITOR LEVBL", "MONITOR LEVEL", "OCR E→B"),
    (r"SSL 2 USB作\s*默", "SSL 2 USB作为默", "OCR dropped 为"),
    (r"选择Audio input Device", "选择为Audio input Device", "OCR dropped 为 before Audio input Device"),
    (r"设置次了ASIO", "设置为了ASIO", "OCR 为→次"),
    (r"被广泛认是", "被广泛认为是", "OCR dropped 为 at line start"),
    (r"kHlz", "kHz", "OCR z→l"),
    (r"SSL2支持", "SSL 2支持", "missing space in product name"),
    (r"的时候要主要不要产生回授", "的时候要注意不要产生回授", "OCR 注意→主要"),
    (r"如需得更多", "如需获得更多", "OCR dropped 获"),
    (r"(?<![A-Za-z0-9])SSL2(?![A-Za-z0-9])", "SSL 2", "missing space in product name"),
    (r"Cto C", "C to C", "missing spaces around 'to'"),
    (r"Cto A", "C to A", "missing spaces around 'to'"),
    (r"因归根结底", "因为归根结底", "OCR dropped 为"),
    (r"1/4'TRS", "1/4\" TRS", "OCR quote artefact"),
    (r"E1-\s*E4", "E1 - E4", "missing spaces around dash"),
]

# Vector-drawn certification / environment symbols that are icons rather than
# figures (page, half, bbox, label).  Used to keep icon OCR out of body flow and
# to document filtered vector graphics.
VECTOR_ICON_REGIONS: list[dict[str, Any]] = [
    {"page": 13, "half": "R", "bbox": [645.1, 447.8, 687.7, 478.8], "label": "CE mark", "reason": "certification_icon"},
    {"page": 13, "half": "R", "bbox": [637.8, 680.6, 689.7, 754.3], "label": "WEEE crossed-out bin", "reason": "certification_icon"},
    {"page": 14, "half": "L", "bbox": [499.2, 521.6, 552.8, 575.2], "label": "altitude <= 2000 m symbol", "reason": "environment_icon"},
    {"page": 14, "half": "L", "bbox": [502.4, 618.7, 552.8, 669.0], "label": "temperate climate symbol", "reason": "environment_icon"},
]

# Embedded-image occurrences that are logos/icons and therefore not figures.
# Keyed by (pdf_page, half, xref).  Images on excluded halves are filtered as
# "excluded_page" automatically; this table only lists in-content decorations.
FILTERED_EMBEDDED_IMAGES: dict[tuple[int, str, int], str] = {
    (5, "L", 74): "Operating-system brand logo (Apple) used as a column icon",
    (5, "L", 76): "Operating-system brand logo (Windows) used as a column icon",
}

# No standalone vector flowcharts/architecture diagrams exist in this guide:
# every diagram is an embedded raster image (some with an alpha mask).  The
# vector graphics are text outlines, table borders, blue header/footer rules,
# callout lines and the certification icons above.  The detector in figures.py
# still runs and reports anything it would classify as a vector figure.
EXPECTED_NO_VECTOR_FIGURES = True


def default_config() -> AppConfig:
    cfg = AppConfig()
    cfg.chunking.validate()
    return cfg
