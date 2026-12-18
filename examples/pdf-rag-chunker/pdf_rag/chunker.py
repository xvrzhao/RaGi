"""Section-aware chunking for text, tables and figures.

Design:
  * Every heading starts a section; section text blocks (including [表: ...] /
    [图: ...] placeholders) become chunk atoms.  Heading-only lead-ins are
    carried into the next prose section so their text is not lost.
  * Sections larger than target_max are split hierarchically (paragraphs ->
    lines -> sentences -> clauses -> token hard split) and greedily repacked.
  * Sibling section chunks inside the same level-1 chapter are greedily merged
    toward the 500-800 token target (never across a level-1 chapter); the first
    merged chunk may use target_max, later ones reserve headroom for overlap.
    A last group below min_chunk_tokens is folded into its predecessor when it
    fits target_max.
  * Adjacent text chunks in the same chapter get ~10% suffix overlap made of
    complete sentences from the previous chunk (prefix-overlap is skipped when
    the previous chunk ends in a punctuation-less list item).
  * Each table is one chunk unless it exceeds hard_max (then split by rows,
    repeating title/headers and sharing table_id).
  * Each meaningful figure is one image chunk with caption / OCR text / context.
  * Token counts always use BGE-M3's tokenizer on embedding_text (heading path
    + content) and include overlap.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .config import PARSER_VERSION, AppConfig
from .extract import ExtractionResult
from .models import Block, FigureData, TableData
from .tables import format_row_strings
from .token_utils import (
    TokenCounter,
    build_embedding_text,
    split_clauses,
    split_sentences,
)

TABLE_ID_RE = re.compile(r"\[表:\s*([A-Za-z0-9_\-]+)\]")
IMAGE_ID_RE = re.compile(r"\[图:\s*([A-Za-z0-9_\-]+)\]")
INLINE_JOIN_PUNCT = "。！？；：，、"


# ---------------------------------------------------------------------------
# Small text joining helpers for split pieces
# ---------------------------------------------------------------------------

def join_text_pieces(left: str, right: str, joiner: str = "auto") -> str:
    left = left.rstrip()
    right = right.lstrip()
    if not left:
        return right
    if not right:
        return left
    if joiner == "raw":
        return left + right
    if joiner == "space":
        return left + " " + right
    if joiner == "newline":
        return left + "\n" + right
    # auto: sentence / clause reassembly
    if left[-1] in INLINE_JOIN_PUNCT:
        return left + right
    if left[-1] in ".!?;,":
        if right[0].isascii() and right[0] not in ".,!?;:":
            return left + " " + right
        return left + right
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return left + " " + right
    return left + right


# ---------------------------------------------------------------------------
# Atoms: the smallest units placed into chunks
# ---------------------------------------------------------------------------

@dataclass
class Atom:
    kind: str                  # heading / paragraph / list_item / placeholder_table / placeholder_image
    text: str
    block: Block
    block_id: int
    joiner: str = "auto"       # how a continuation atom joins the previous atom of the same block
    related_id: Optional[str] = None
    related_type: Optional[str] = None

    @property
    def page(self) -> int:
        return self.block.page

    @property
    def book_page(self) -> Optional[int]:
        return self.block.book_page

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return self.block.bbox

    @property
    def source(self) -> str:
        return self.block.source

    @property
    def ocr_conf(self) -> Optional[float]:
        if self.source in ("ocr", "mixed"):
            return self.block.ocr_confidence
        return None


def render_atoms(atoms: list[Atom]) -> str:
    out = ""
    prev: Optional[Atom] = None
    for a in atoms:
        if (prev is not None and a.block_id == prev.block_id and a.kind == prev.kind
                and a.kind in ("paragraph", "list_item")):
            out = join_text_pieces(out, a.text, a.joiner)
        else:
            if out:
                if a.kind in ("list_item", "placeholder_table", "placeholder_image"):
                    out += "\n" + a.text
                elif prev is not None and prev.kind in ("placeholder_table", "placeholder_image"):
                    out += "\n\n" + a.text
                elif prev is not None and prev.kind == "list_item" and a.kind == "list_item":
                    out += "\n" + a.text
                elif prev is not None and prev.kind == "list_item":
                    out += "\n\n" + a.text
                else:
                    out += "\n\n" + a.text
            else:
                out = a.text
        prev = a
    return out


def common_heading_prefix(paths: list[list[str]]) -> list[str]:
    nonempty = [p for p in paths if p]
    if not nonempty:
        return []
    prefix = list(nonempty[0])
    for p in nonempty[1:]:
        k = 0
        while k < len(prefix) and k < len(p) and prefix[k] == p[k]:
            k += 1
        prefix = prefix[:k]
        if not prefix:
            return []
    return prefix


def chapter_of(path: list[str]) -> str:
    return path[0] if path else ""


# ---------------------------------------------------------------------------
# Raw chunk
# ---------------------------------------------------------------------------

@dataclass
class RawChunk:
    chunk_type: str            # text / table / image
    chapter: str
    heading_path: list[str]
    heading_paths: list[list[str]]
    content: str
    embedding_text: str
    token_count: int
    extraction_method: str
    is_ocr: bool
    ocr_confidence: Optional[float]
    # provenance
    atoms: list[Atom] = field(default_factory=list)
    table: Optional[TableData] = None
    figure: Optional[FigureData] = None
    part_index: int = 1
    part_total: int = 1
    source_row_start: int = 0
    source_row_end: int = 0
    # filled later
    chunk_id: str = ""
    chunk_index: int = -1
    prev_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    related_chunk_ids: list[str] = field(default_factory=list)
    overlap_text: str = ""
    overlap_tokens: int = 0
    overlap_prev_chunk_id: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Hierarchical splitting of oversized paragraphs
# ---------------------------------------------------------------------------

def split_text_pieces(text: str, budget: int, counter: TokenCounter, level: int = 0) -> list[tuple[str, str]]:
    """Split text into pieces each <= budget tokens.

    Returns list of (piece, joiner_to_previous). Order of separators follows the
    brief: paragraph breaks -> line breaks -> sentence punctuation -> semicolons
    / commas -> token hard split. Protected spans (decimals, abbreviations, URLs)
    are never split by sentence/clause splitters.
    """
    if budget <= 0 or not text.strip():
        return [(text, "auto")] if text.strip() else []
    if counter.count(text) <= budget:
        return [(text, "auto")]
    # 1) blank-line paragraphs
    if level == 0 and "\n\n" in text:
        paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) > 1:
            out: list[tuple[str, str]] = []
            for p in paras:
                sub = split_text_pieces(p, budget, counter, level=1)
                for i, (t, j) in enumerate(sub):
                    out.append((t, j if i > 0 else "auto"))
            return out
    # 2) line breaks
    if "\n" in text:
        lines = [ln for ln in text.split("\n") if ln.strip()]
        if len(lines) > 1:
            out = []
            for ln in lines:
                sub = split_text_pieces(ln, budget, counter, level=1)
                for i, (t, j) in enumerate(sub):
                    if i == 0:
                        out.append((t, "newline" if out else "auto"))
                    else:
                        out.append((t, j))
            if out:
                return out
    # 3) sentence punctuation
    sents = split_sentences(text)
    if len(sents) > 1:
        out = []
        for s in sents:
            sub = split_text_pieces(s, budget, counter, level=2)
            for i, (t, j) in enumerate(sub):
                out.append((t, j if i > 0 else "auto"))
        return out
    # 4) semicolons / commas
    clauses = split_clauses(text)
    if len(clauses) > 1:
        out = []
        for c in clauses:
            sub = split_text_pieces(c, budget, counter, level=3)
            for i, (t, j) in enumerate(sub):
                out.append((t, j if i > 0 else "auto"))
        return out
    # 5) token hard split
    parts = counter.hard_split(text, budget)
    return [(p, "auto" if i == 0 else "raw") for i, p in enumerate(parts)]


# ---------------------------------------------------------------------------
# Section building
# ---------------------------------------------------------------------------

@dataclass
class Section:
    heading_path: list[str]
    chapter: str
    blocks: list[Block]


def build_sections(blocks: list[Block]) -> list[Section]:
    raw_sections: list[Section] = []
    current: Optional[Section] = None
    for b in blocks:
        if b.kind == "heading":
            path = list(b.heading_path) or [b.text]
            current = Section(heading_path=path, chapter=chapter_of(path), blocks=[b])
            raw_sections.append(current)
        else:
            if current is None:
                current = Section(heading_path=list(b.heading_path), chapter=chapter_of(b.heading_path), blocks=[])
                raw_sections.append(current)
            current.blocks.append(b)

    # A heading immediately followed by another heading forms a heading-only
    # section (e.g. chapter H1 before its first H2, or "内含什么？" before H4
    # group labels).  Carry those headings into the next prose section of the
    # same chapter so no heading text is silently dropped from chunk content.
    out: list[Section] = []
    pending: list[Block] = []
    for sec in raw_sections:
        has_prose = any(b.kind in ("paragraph", "list_item") for b in sec.blocks)
        has_media = any(b.kind in ("table", "figure") for b in sec.blocks)
        if not has_prose and not has_media:
            pending.extend(sec.blocks)
            continue
        if pending:
            if (has_prose and pending and
                    chapter_of(sec.heading_path) == chapter_of(pending[0].heading_path)):
                sec.blocks = pending + sec.blocks
            pending = []
        out.append(sec)
    if pending:
        # trailing headings with no body: keep them as a section if any exist
        out.append(Section(heading_path=list(pending[-1].heading_path), chapter=chapter_of(pending[-1].heading_path), blocks=pending))
    return out


def embed_count(path: list[str], content: str, counter: TokenCounter) -> tuple[str, int]:
    emb = build_embedding_text(path, content)
    return emb, counter.count(emb)


def make_atoms_for_block(block: Block, block_id: int,
                         budget_body_tokens: int, counter: TokenCounter) -> list[Atom]:
    if block.kind == "heading":
        return [Atom("heading", block.text, block, block_id)]
    if block.kind in ("paragraph", "list_item"):
        kind = block.kind
        if counter.count(block.text) <= budget_body_tokens:
            return [Atom(kind, block.text, block, block_id)]
        pieces = split_text_pieces(block.text, budget_body_tokens, counter)
        return [Atom(kind, t, block, block_id, joiner=j) for t, j in pieces]
    if block.kind == "table" and block.table is not None:
        return [Atom("placeholder_table", f"[表: {block.table.table_id}]", block, block_id,
                     related_id=block.table.table_id, related_type="table")]
    if block.kind == "figure" and block.figure is not None:
        return [Atom("placeholder_image", f"[图: {block.figure.image_id}]", block, block_id,
                     related_id=block.figure.image_id, related_type="image")]
    return []


# ---------------------------------------------------------------------------
# Table / image chunk builders
# ---------------------------------------------------------------------------

def build_table_content(table: TableData, row_strings: list[str], include_context: bool = True) -> str:
    lines = [f"[表: {table.table_id}]", f"表题：{table.title or table.table_id}"]
    if include_context and table.context_before:
        lines.append(f"说明：{table.context_before}")
    lines.append("行数据：")
    lines.extend(f"- {r}" for r in row_strings)
    if include_context and table.context_after:
        lines.append(f"后文：{table.context_after}")
    return "\n".join(lines)


def make_table_raw_chunks(table: TableData, block: Block, counter: TokenCounter,
                          cfg: AppConfig) -> list[RawChunk]:
    path = list(block.heading_path)
    chapter = chapter_of(path)
    row_strings = format_row_strings(table.columns, table.data_rows)
    full_content = build_table_content(table, row_strings, include_context=True)
    emb, tokens = embed_count(path, full_content, counter)
    out: list[RawChunk] = []
    if tokens <= cfg.chunking.hard_max_tokens:
        out.append(RawChunk(
            chunk_type="table", chapter=chapter, heading_path=path, heading_paths=[path],
            content=full_content, embedding_text=emb, token_count=tokens,
            extraction_method="live_text_table", is_ocr=False, ocr_confidence=None,
            table=table, part_index=1, part_total=1,
            source_row_start=0, source_row_end=len(table.data_rows),
        ))
        return out
    # Over hard limit: split by rows, repeating title and row headers (row strings
    # embed the column headers) and sharing table_id.
    parts_rows: list[list[int]] = []
    cur: list[int] = []
    base_content = build_table_content(table, [], include_context=True)
    for idx, rs in enumerate(row_strings):
        trial = cur + [idx]
        trial_content = build_table_content(table, [row_strings[i] for i in trial], include_context=True)
        _, tt = embed_count(path, trial_content, counter)
        if cur and tt > cfg.chunking.hard_max_tokens:
            parts_rows.append(cur)
            cur = [idx]
        else:
            cur = trial
    if cur:
        parts_rows.append(cur)
    total = len(parts_rows)
    for pi, rows_idx in enumerate(parts_rows, start=1):
        content = build_table_content(table, [row_strings[i] for i in rows_idx], include_context=True)
        emb, tokens = embed_count(path, content, counter)
        if tokens > cfg.chunking.hard_max_tokens:
            # Extremely long single row: hard split is outside normal spec; flag.
            pass
        out.append(RawChunk(
            chunk_type="table", chapter=chapter, heading_path=path, heading_paths=[path],
            content=content, embedding_text=emb, token_count=tokens,
            extraction_method="live_text_table", is_ocr=False, ocr_confidence=None,
            table=table, part_index=pi, part_total=total,
            source_row_start=rows_idx[0], source_row_end=rows_idx[-1] + 1,
        ))
    return out


def build_image_content(fig: FigureData) -> str:
    lines = [f"[图: {fig.image_id}]"]
    if fig.caption:
        lines.append(f"图题：{fig.caption}")
    if fig.ocr_text:
        lines.append(f"图内文字：{fig.ocr_text}")
    if fig.context_before:
        lines.append(f"前文：{fig.context_before}")
    if fig.context_after:
        lines.append(f"后文：{fig.context_after}")
    return "\n".join(lines)


def make_image_raw_chunk(fig: FigureData, block: Block, counter: TokenCounter,
                         cfg: AppConfig) -> RawChunk:
    path = list(block.heading_path)
    content = build_image_content(fig)
    emb, tokens = embed_count(path, content, counter)
    # Image chunks are normally tiny; if a giant OCR transcript ever exceeded
    # hard_max we would still flag it in validation rather than silently cut a figure.
    return RawChunk(
        chunk_type="image", chapter=chapter_of(path), heading_path=path, heading_paths=[path],
        content=content, embedding_text=emb, token_count=tokens,
        extraction_method="embedded_image_plus_ocr_text" if fig.ocr_text else "embedded_image",
        is_ocr=bool(fig.ocr_text), ocr_confidence=fig.ocr_confidence,
        figure=fig,
    )


# ---------------------------------------------------------------------------
# Section -> text chunks
# ---------------------------------------------------------------------------

def chunk_section(section: Section, section_index: int, counter: TokenCounter,
                  cfg: AppConfig, block_ids: dict[int, int],
                  leading_blocks: Optional[list[Block]] = None) -> list[RawChunk]:
    """Split one section into text chunks (without media chunks).

    ``leading_blocks`` are media blocks from an immediately preceding
    heading+media-only section in the same chapter (e.g. a chapter-opening
    figure); their placeholder atoms are prepended so the media chunk is linked
    from the following text chunk at its original reading-order position.
    """
    cc = cfg.chunking
    has_text = any(b.kind in ("paragraph", "list_item") for b in section.blocks)
    if not has_text:
        # heading + media only (e.g. specification tables, chapter-opening figure):
        # no empty text chunk; media chunks carry the heading path themselves.
        return []
    path = section.heading_path
    prefix_tokens = counter.count(build_embedding_text(path, "")) + 2
    body_budget = max(64, cc.target_max_tokens - prefix_tokens - 16)
    atoms: list[Atom] = []
    for b in (leading_blocks or []):
        bid = block_ids[id(b)]
        atoms.extend(make_atoms_for_block(b, bid, body_budget, counter))
    for b in section.blocks:
        bid = block_ids[id(b)]
        atoms.extend(make_atoms_for_block(b, bid, body_budget, counter))
    if not atoms:
        return []

    def chunk_of(atoms_slice: list[Atom]) -> RawChunk:
        return make_text_chunk_from_atoms(atoms_slice, section.chapter, counter)

    # Greedy packing atoms up to target_max.  Avoid leaving a heading at the end
    # of a chunk when the following atom would start the next chunk.
    groups: list[list[Atom]] = []
    cur: list[Atom] = []
    i = 0
    while i < len(atoms):
        a = atoms[i]
        if not cur:
            cur = [a]
            i += 1
            continue
        trial = cur + [a]
        if embed_count(path, render_atoms(trial), counter)[1] <= cc.target_max_tokens:
            cur = trial
            i += 1
            continue
        # Doesn't fit.  If current chunk would end with a heading, move trailing
        # heading atoms to the next chunk.
        carry: list[Atom] = []
        while cur and cur[-1].kind == "heading":
            carry.insert(0, cur.pop())
        if cur:
            groups.append(cur)
        cur = carry + [a]
        i += 1
    if cur:
        groups.append(cur)

    # Rebalance a tiny last group inside this section.
    if len(groups) > 1:
        last = groups[-1]
        last_tokens = embed_count(path, render_atoms(last), counter)[1]
        if last_tokens < cc.min_chunk_tokens:
            combined = groups[-2] + last
            if embed_count(path, render_atoms(combined), counter)[1] <= cc.target_max_tokens:
                groups[-2] = combined
                groups.pop()
            else:
                # Move trailing atoms from the previous group to the front of the
                # last group while both stay within [min_chunk, target_max].
                prev = groups[-2]
                while len(prev) > 1:
                    atom = prev[-1]
                    prev_try = prev[:-1]
                    last_try = [atom] + groups[-1]
                    pt = embed_count(path, render_atoms(prev_try), counter)[1]
                    lt = embed_count(path, render_atoms(last_try), counter)[1]
                    if lt > cc.target_max_tokens or pt < cc.min_chunk_tokens:
                        break
                    prev.pop()
                    groups[-1].insert(0, atom)
                    if lt >= cc.min_chunk_tokens:
                        break
    return [chunk_of(g) for g in groups]


# ---------------------------------------------------------------------------
# Balanced chapter-level merging of text chunks
# ---------------------------------------------------------------------------

def _unique_atom_heading_paths(atoms: list[Atom]) -> list[list[str]]:
    seen = set()
    out: list[list[str]] = []
    for a in atoms:
        p = tuple(a.block.heading_path)
        if p not in seen:
            seen.add(p)
            out.append(list(a.block.heading_path))
    return out


def make_text_chunk_from_atoms(atoms: list[Atom], fallback_chapter: str,
                               counter: TokenCounter) -> RawChunk:
    paths = _unique_atom_heading_paths(atoms)
    path = common_heading_prefix(paths)
    if not path and paths:
        path = paths[0]
    chapter = chapter_of(path) or fallback_chapter
    content = render_atoms(atoms)
    emb, tokens = embed_count(path, content, counter)
    sources = {a.source for a in atoms}
    ocr = any(a.source in ("ocr", "mixed") for a in atoms)
    confs = [a.ocr_conf for a in atoms if a.ocr_conf is not None]
    method = ("ocr_vector_outline" if sources == {"ocr"}
              else "live_text" if "ocr" not in sources else "mixed")
    return RawChunk(
        chunk_type="text", chapter=chapter, heading_path=path, heading_paths=paths,
        content=content, embedding_text=emb, token_count=tokens,
        extraction_method=method, is_ocr=ocr,
        ocr_confidence=round(sum(confs) / len(confs), 4) if confs else None,
        atoms=atoms,
    )


def _merge_chapter_segment(segment: list[RawChunk], counter: TokenCounter,
                           cfg: AppConfig) -> list[RawChunk]:
    """Merge the section-level text chunks of one chapter at their boundaries.

    Whole sections are packed greedily; the first group may use target_max, later
    groups reserve ~10% headroom for the incoming sentence overlap.  If the last
    group is below min_chunk_tokens it is folded into the previous group when the
    combined size still fits target_max.
    """
    cc = cfg.chunking
    chapter = segment[0].chapter if segment else ""
    text_chunks = [rc for rc in segment if rc.chunk_type == "text"]
    if not text_chunks:
        return list(segment)
    reserve = int(round(cc.target_max_tokens * cc.overlap_ratio))

    def combine(chunks: list[RawChunk]) -> RawChunk:
        if len(chunks) == 1:
            return chunks[0]
        atoms: list[Atom] = []
        for c in chunks:
            atoms.extend(c.atoms)
        merged = make_text_chunk_from_atoms(atoms, chapter, counter)
        merged.warnings = [w for c in chunks for w in c.warnings]
        return merged

    groups: list[list[RawChunk]] = []
    cur: list[RawChunk] = []
    for tc in text_chunks:
        if not cur:
            cur = [tc]
            continue
        limit = cc.target_max_tokens if not groups else cc.target_max_tokens - reserve
        cand = combine(cur + [tc])
        if cand.token_count <= limit:
            cur.append(tc)
        else:
            groups.append(cur)
            cur = [tc]
    if cur:
        groups.append(cur)

    # Fold a tiny last group into its predecessor when it fits target_max.
    if len(groups) > 1:
        last = combine(groups[-1])
        if last.token_count < cc.min_chunk_tokens:
            comb = combine(groups[-2] + groups[-1])
            if comb.token_count <= cc.target_max_tokens:
                groups[-2] = groups[-2] + groups[-1]
                groups.pop()
            else:
                # Move trailing whole text chunks from previous group to the last
                # while that keeps both sides sensible.
                prev = groups[-2]
                moved = False
                while len(prev) > 1 and combine(groups[-1]).token_count < cc.min_chunk_tokens:
                    trial_prev = prev[:-1]
                    trial_last = [prev[-1]] + groups[-1]
                    lp = combine(trial_prev)
                    ll = combine(trial_last)
                    if ll.token_count > cc.target_max_tokens - reserve or lp.token_count < cc.min_chunk_tokens:
                        break
                    prev.pop()
                    groups[-1] = trial_last
                    moved = True
                    if ll.token_count >= cc.min_chunk_tokens:
                        break
                if moved:
                    groups[-2] = prev
    merged_groups = [combine(g) for g in groups]

    # Map each original text chunk to the merged group that contains it.
    tc_to_group: dict[int, int] = {}
    for gi, g in enumerate(groups):
        for tc in g:
            tc_to_group[id(tc)] = gi

    leading_media: list[RawChunk] = []
    group_media: list[list[RawChunk]] = [[] for _ in merged_groups]
    last_tc: Optional[RawChunk] = None
    for rc in segment:
        if rc.chunk_type == "text":
            last_tc = rc
        else:
            if last_tc is None:
                leading_media.append(rc)
            else:
                group_media[tc_to_group.get(id(last_tc), 0)].append(rc)

    out: list[RawChunk] = list(leading_media)
    for gi, g in enumerate(merged_groups):
        out.append(g)
        out.extend(group_media[gi])
    return out


def merge_chapters_balanced(raw: list[RawChunk], counter: TokenCounter, cfg: AppConfig) -> list[RawChunk]:
    """Greedily merge text chunks inside each level-1 chapter toward 500-800 tokens.

    Text chunks are packed/rebalanced at atom boundaries with room reserved for
    the ~10% overlap; media chunks remain in reading order after the text chunk
    whose placeholders reference them.  Nothing crosses a level-1 chapter.
    """
    out: list[RawChunk] = []
    i = 0
    while i < len(raw):
        chapter = raw[i].chapter
        j = i
        while j < len(raw) and raw[j].chapter == chapter:
            j += 1
        segment = raw[i:j]
        if chapter:
            out.extend(_merge_chapter_segment(segment, counter, cfg))
        else:
            out.extend(segment)
        i = j
    return out


# ---------------------------------------------------------------------------
# Sentence overlap (~10%) between adjacent text chunks in the same chapter
# ---------------------------------------------------------------------------

def add_overlaps(raw: list[RawChunk], counter: TokenCounter, cfg: AppConfig) -> None:
    cc = cfg.chunking
    if cc.overlap_ratio <= 0:
        return
    prev_text: Optional[RawChunk] = None
    for i, curr in enumerate(raw):
        if curr.chunk_type == "table":
            prev_text = None
            continue
        if curr.chunk_type == "image":
            continue
        if curr.chunk_type != "text":
            continue
        prev = prev_text
        if prev is None or not prev.chapter or prev.chapter != curr.chapter:
            prev_text = curr
            continue
        def _complete(s: str) -> bool:
            core = s.strip().rstrip("”’」』）)\"' ")
            return len(core) >= 4 and core.endswith(("。", "！", "？", ".", "!", "?"))

        # Last real text atom of previous chunk (skip trailing placeholders).
        # Overlap must be a suffix of the previous chunk: if that atom is a
        # bullet/label without terminal punctuation, skip overlap instead of
        # reaching further back into the chunk.
        tail_atom = None
        for a in reversed(prev.atoms):
            if a.kind in ("paragraph", "list_item"):
                tail_atom = a
                break
        if tail_atom is not None:
            sents = split_sentences(tail_atom.text)
            if sents and not _complete(sents[-1]):
                prev_text = curr
                continue
            sents = [s for s in sents if _complete(s)]
            budget = max(1, int(round(prev.token_count * cc.overlap_ratio)))
            best_text = ""
            best_tokens = 0
            for k in range(len(sents), 0, -1):
                suffix = ""
                for s in sents[-k:]:
                    suffix = s if not suffix else join_text_pieces(suffix, s, "auto")
                suffix = suffix.strip()
                if not suffix:
                    continue
                overlap_tok = counter.count(suffix)
                if overlap_tok > budget:
                    continue
                trial_content = suffix + "\n\n" + curr.content
                _, trial_tokens = embed_count(curr.heading_path, trial_content, counter)
                if trial_tokens > cc.target_max_tokens:
                    continue
                if curr.content.strip().startswith(suffix):
                    continue
                best_text = suffix
                best_tokens = overlap_tok
                break
            if best_text:
                new_content = best_text + "\n\n" + curr.content
                emb, tokens = embed_count(curr.heading_path, new_content, counter)
                curr.content = new_content
                curr.embedding_text = emb
                curr.token_count = tokens
                curr.overlap_text = best_text
                curr.overlap_tokens = best_tokens
                curr._overlap_prev_obj = prev  # type: ignore[attr-defined]
        prev_text = curr


def _warn_small_text_chunks(raw: list[RawChunk], cfg: AppConfig) -> None:
    cc = cfg.chunking
    for i, rc in enumerate(raw):
        if rc.chunk_type != "text" or rc.token_count >= cc.min_chunk_tokens:
            continue
        # If a same-chapter text chunk exists directly before/after (skipping images),
        # report that it was not mergeable without exceeding target_max.
        prev_ok = False
        for j in range(i - 1, -1, -1):
            if raw[j].chunk_type == "image":
                continue
            prev_ok = raw[j].chunk_type == "text" and raw[j].chapter == rc.chapter
            break
        next_ok = False
        for j in range(i + 1, len(raw)):
            if raw[j].chunk_type == "image":
                continue
            next_ok = raw[j].chunk_type == "text" and raw[j].chapter == rc.chapter
            break
        neighbour = "adjacent same-chapter text chunk exists but merge would exceed target_max" if (prev_ok or next_ok) else "no same-chapter text neighbour (chapter boundary)"
        rc.warnings.append(
            f"text chunk below min_chunk_tokens ({rc.token_count} < {cc.min_chunk_tokens}); {neighbour}"
        )


# ---------------------------------------------------------------------------
# Top-level chunking
# ---------------------------------------------------------------------------

def chunk_document(extraction: ExtractionResult, counter: TokenCounter, cfg: AppConfig) -> tuple[list[RawChunk], dict[str, Any]]:
    cc = cfg.chunking
    if cc.hard_max_tokens > 8192:
        raise ValueError("hard_max_tokens must not exceed 8192")
    sections = build_sections(extraction.blocks)
    block_ids = {id(b): i for i, b in enumerate(extraction.blocks)}

    raw: list[RawChunk] = []
    media_emitted: set[str] = set()  # table/image ids already appended
    media_chunks_by_ref: dict[str, list[RawChunk]] = {}

    def media_chunks_for_block(b: Block) -> list[RawChunk]:
        if b.kind == "table" and b.table is not None:
            return make_table_raw_chunks(b.table, b, counter, cfg)
        if b.kind == "figure" and b.figure is not None:
            return [make_image_raw_chunk(b.figure, b, counter, cfg)]
        return []

    def ref_of(b: Block) -> Optional[str]:
        if b.kind == "table" and b.table is not None:
            return b.table.table_id
        if b.kind == "figure" and b.figure is not None:
            return b.figure.image_id
        return None

    pending_media: list[tuple[Block, list[RawChunk], str]] = []

    def flush_pending() -> None:
        nonlocal pending_media
        for _, chunks, _ in pending_media:
            raw.extend(chunks)
        pending_media = []

    for si, sec in enumerate(sections):
        has_prose = any(b.kind in ("paragraph", "list_item") for b in sec.blocks)
        media_order: list[Block] = [b for b in sec.blocks if b.kind in ("table", "figure")]

        if not has_prose:
            # Heading + media only (chapter-opening figure, specification table):
            # hold until the next prose section so a same-chapter figure can be
            # referenced from it; otherwise flush in original order.
            for b in media_order:
                chunks = media_chunks_for_block(b)
                if chunks:
                    pending_media.append((b, chunks, sec.chapter))
            continue

        leading_blocks: list[Block] = []
        if pending_media:
            if all(ch == sec.chapter for _, _, ch in pending_media):
                leading_blocks = [b for b, _, _ in pending_media]
                for b, chunks, _ in pending_media:
                    ref = ref_of(b)
                    if ref:
                        media_chunks_by_ref[ref] = chunks
                pending_media = []
            else:
                flush_pending()

        for b in media_order:
            ref = ref_of(b)
            if ref:
                media_chunks_by_ref[ref] = media_chunks_for_block(b)

        tchunks = chunk_section(sec, si, counter, cfg, block_ids, leading_blocks=leading_blocks)
        if not tchunks:
            for b in media_order:
                chunks = media_chunks_by_ref.get(ref_of(b) or "", [])
                if chunks:
                    pending_media.append((b, chunks, sec.chapter))
            for b in leading_blocks:
                ref = ref_of(b)
                if ref and ref not in media_emitted:
                    raw.extend(media_chunks_by_ref.get(ref, []))
                    media_emitted.add(ref)
            continue

        emitted_here: set[str] = set()
        for tc in tchunks:
            raw.append(tc)
            for m in list(TABLE_ID_RE.finditer(tc.content)) + list(IMAGE_ID_RE.finditer(tc.content)):
                ref = m.group(1)
                if ref not in emitted_here and ref in media_chunks_by_ref and ref not in media_emitted:
                    raw.extend(media_chunks_by_ref[ref])
                    emitted_here.add(ref)
                    media_emitted.add(ref)
        # Media blocks of this section that were not referenced by any placeholder
        # (defensive): carry them to the next same-chapter prose section.
        for b in media_order:
            ref = ref_of(b)
            if ref and ref not in media_emitted and ref not in emitted_here:
                pending_media.append((b, media_chunks_by_ref[ref], sec.chapter))
    flush_pending()

    # Balanced chapter-level merging toward 500-800 tokens, then sentence overlap.
    raw = merge_chapters_balanced(raw, counter, cfg)
    add_overlaps(raw, counter, cfg)
    _warn_small_text_chunks(raw, cfg)

    # assign indices & IDs
    doc8 = extraction.doc_hash[:8]
    for idx, rc in enumerate(raw):
        rc.chunk_index = idx
        rc.chunk_id = f"{rc.chunk_type}-{doc8}-{idx:04d}"
        # recompute embedding_text/tokens to keep everything consistent
        rc.embedding_text = build_embedding_text(rc.heading_path, rc.content)
        rc.token_count = counter.count(rc.embedding_text)
    for idx, rc in enumerate(raw):
        if idx > 0:
            rc.prev_chunk_id = raw[idx - 1].chunk_id
        if idx + 1 < len(raw):
            rc.next_chunk_id = raw[idx + 1].chunk_id
        prev_obj = getattr(rc, "_overlap_prev_obj", None)
        if prev_obj is not None:
            rc.overlap_prev_chunk_id = prev_obj.chunk_id

    # resolve related IDs via placeholders (bidirectional)
    table_map: dict[str, list[str]] = {}
    image_map: dict[str, str] = {}
    for rc in raw:
        if rc.chunk_type == "table" and rc.table is not None:
            table_map.setdefault(rc.table.table_id, []).append(rc.chunk_id)
        elif rc.chunk_type == "image" and rc.figure is not None:
            image_map[rc.figure.image_id] = rc.chunk_id
    related: dict[str, set[str]] = {rc.chunk_id: set() for rc in raw}
    for rc in raw:
        if rc.chunk_type != "text":
            continue
        for tid in TABLE_ID_RE.findall(rc.content):
            for target in table_map.get(tid, []):
                if target != rc.chunk_id:
                    related[rc.chunk_id].add(target)
                    related[target].add(rc.chunk_id)
        for iid in IMAGE_ID_RE.findall(rc.content):
            target = image_map.get(iid)
            if target and target != rc.chunk_id:
                related[rc.chunk_id].add(target)
                related[target].add(rc.chunk_id)
    order = {rc.chunk_id: rc.chunk_index for rc in raw}
    for rc in raw:
        rc.related_chunk_ids = sorted(related[rc.chunk_id], key=lambda cid: order.get(cid, 10**9))

    stats = {
        "overlap_chunks": [
            {
                "chunk_id": rc.chunk_id, "prev_chunk_id": rc.overlap_prev_chunk_id,
                "overlap_tokens": rc.overlap_tokens,
                "ratio_of_prev": round(rc.overlap_tokens / max(1, getattr(rc, "_overlap_prev_obj").token_count), 3),
                "text": rc.overlap_text,
            }
            for rc in raw if rc.overlap_text and hasattr(rc, "_overlap_prev_obj")
        ],
        "merged_chunks": [
            {"chunk_id": rc.chunk_id, "heading_path": rc.heading_path, "heading_paths": rc.heading_paths}
            for rc in raw if rc.chunk_type == "text" and len(rc.heading_paths) > 1
        ],
    }
    return raw, stats


# ---------------------------------------------------------------------------
# Convert RawChunk -> output JSON dict
# ---------------------------------------------------------------------------

def _round_bbox(b: Iterable[float]) -> list[float]:
    return [round(float(v), 1) for v in b]


def _bbox_details_from_atoms(atoms: list[Atom]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for a in atoms:
        key = (a.page, a.book_page, tuple(round(v, 1) for v in a.bbox), a.kind)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "page": a.page, "book_page": a.book_page,
            "bbox": _round_bbox(a.bbox), "kind": a.kind,
        })
    return out


def raw_chunk_to_dict(rc: RawChunk, extraction: ExtractionResult, cfg: AppConfig) -> dict[str, Any]:
    doc = extraction
    if rc.chunk_type == "text":
        details = _bbox_details_from_atoms(rc.atoms)
        pages = [d["page"] for d in details] or [1]
        books = [d["book_page"] for d in details if d["book_page"] is not None]
        page_start, page_end = min(pages), max(pages)
        book_start = min(books) if books else None
        book_end = max(books) if books else None
        has_code = "```" in rc.content
        langs = sorted(set(re.findall(r"```([A-Za-z0-9_+\-]+)", rc.content))) if has_code else []
        d: dict[str, Any] = {
            "chunk_id": rc.chunk_id,
            "doc_id": doc.doc_hash,
            "source_file": doc.source_file,
            "chunk_type": "text",
            "chunk_index": rc.chunk_index,
            "page_start": page_start,
            "page_end": page_end,
            "book_page_start": book_start,
            "book_page_end": book_end,
            "bbox": [item["bbox"] for item in details],
            "bbox_details": details,
            "heading_path": rc.heading_path,
            "heading_paths": rc.heading_paths,
            "content": rc.content,
            "embedding_text": rc.embedding_text,
            "token_count": rc.token_count,
            "content_hash": hashlib.sha256(rc.content.encode("utf-8")).hexdigest(),
            "prev_chunk_id": rc.prev_chunk_id,
            "next_chunk_id": rc.next_chunk_id,
            "related_chunk_ids": rc.related_chunk_ids,
            "parser_version": PARSER_VERSION,
            "extraction_method": rc.extraction_method,
            "is_ocr": rc.is_ocr,
            "ocr_confidence": rc.ocr_confidence,
            "contains_code": has_code,
            "code_languages": langs,
        }
        if rc.overlap_text:
            d["overlap_prev_chunk_id"] = rc.overlap_prev_chunk_id
            d["overlap_tokens"] = rc.overlap_tokens
            d["overlap_text"] = rc.overlap_text
        if rc.warnings:
            d["warnings"] = rc.warnings
        return d

    if rc.chunk_type == "table":
        t = rc.table
        assert t is not None
        return {
            "chunk_id": rc.chunk_id,
            "doc_id": doc.doc_hash,
            "source_file": doc.source_file,
            "chunk_type": "table",
            "chunk_index": rc.chunk_index,
            "page_start": t.page,
            "page_end": t.page,
            "book_page_start": t.book_page,
            "book_page_end": t.book_page,
            "bbox": [_round_bbox(t.bbox)],
            "bbox_details": [{"page": t.page, "book_page": t.book_page, "bbox": _round_bbox(t.bbox), "kind": "table"}],
            "heading_path": rc.heading_path,
            "content": rc.content,
            "embedding_text": rc.embedding_text,
            "token_count": rc.token_count,
            "content_hash": hashlib.sha256(rc.content.encode("utf-8")).hexdigest(),
            "prev_chunk_id": rc.prev_chunk_id,
            "next_chunk_id": rc.next_chunk_id,
            "related_chunk_ids": rc.related_chunk_ids,
            "parser_version": PARSER_VERSION,
            "extraction_method": rc.extraction_method,
            "is_ocr": False,
            "ocr_confidence": None,
            "table_id": t.table_id,
            "table_title": t.title,
            "caption": t.caption,
            "table_html": t.html,
            "table_image_uri": t.image_uri,
            "part_index": rc.part_index,
            "part_total": rc.part_total,
            "columns": t.columns,
            "has_printed_header": t.has_printed_header,
            "row_count": t.row_count,
            "source_row_start": rc.source_row_start,
            "source_row_end": rc.source_row_end,
            "context_before": t.context_before,
            "context_after": t.context_after,
        }

    # image
    f = rc.figure
    assert f is not None
    return {
        "chunk_id": rc.chunk_id,
        "doc_id": doc.doc_hash,
        "source_file": doc.source_file,
        "chunk_type": "image",
        "chunk_index": rc.chunk_index,
        "page_start": f.page,
        "page_end": f.page,
        "book_page_start": f.book_page,
        "book_page_end": f.book_page,
        "bbox": [_round_bbox(f.bbox)],
        "bbox_details": [{"page": f.page, "book_page": f.book_page, "bbox": _round_bbox(f.bbox), "kind": "figure"}],
        "heading_path": rc.heading_path,
        "content": rc.content,
        "embedding_text": rc.embedding_text,
        "token_count": rc.token_count,
        "content_hash": hashlib.sha256(rc.content.encode("utf-8")).hexdigest(),
        "prev_chunk_id": rc.prev_chunk_id,
        "next_chunk_id": rc.next_chunk_id,
        "related_chunk_ids": rc.related_chunk_ids,
        "parser_version": PARSER_VERSION,
        "extraction_method": rc.extraction_method,
        "is_ocr": rc.is_ocr,
        "ocr_confidence": rc.ocr_confidence,
        "image_id": f.image_id,
        "image_uri": f.uri,
        "caption": f.caption,
        "context_before": f.context_before,
        "context_after": f.context_after,
        "ocr_text": f.ocr_text,
        "source_xref": f.xref,
        "width_px": f.width_px,
        "height_px": f.height_px,
    }
