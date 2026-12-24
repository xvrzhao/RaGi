"""Section-aware chunking, media splitting and chunk_id assignment."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from config import AppConfig, PARSER_VERSION
from models import Block, ExtractionResult, FigureData, TableData
from tables import format_row_strings
from token_utils import build_embedding_text, split_clauses, split_sentences

TABLE_REF_RE = re.compile(r"\[表:\s*([A-Za-z0-9_-]+)\]")
IMAGE_REF_RE = re.compile(r"\[图:\s*([A-Za-z0-9_-]+)\]")
INLINE_JOIN_PUNCT = "。！？；：，、"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _join_pieces(left: str, right: str, joiner: str = "auto") -> str:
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
    if left[-1] in INLINE_JOIN_PUNCT:
        return left + right
    if left[-1] in ".!?;,":
        if right[0].isascii() and right[0] not in ".,!?;:":
            return left + " " + right
        return left + right
    if left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum():
        return left + " " + right
    return left + right


def split_text_pieces(text: str, budget: int, counter, level: int = 0) -> list[tuple[str, str]]:
    """Hierarchical split: paragraphs -> lines -> sentences -> clauses -> tokens."""
    if budget <= 0 or not text.strip():
        return [(text, "auto")] if text.strip() else []
    if counter.count(text) <= budget:
        return [(text, "auto")]
    if level == 0 and "\n\n" in text:
        paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) > 1:
            out: list[tuple[str, str]] = []
            for p in paras:
                sub = split_text_pieces(p, budget, counter, level=1)
                for i, (t, j) in enumerate(sub):
                    out.append((t, j if i > 0 else "auto"))
            return out
    if "\n" in text:
        lines = [ln for ln in text.split("\n") if ln.strip()]
        if len(lines) > 1:
            out = []
            for ln in lines:
                sub = split_text_pieces(ln, budget, counter, level=1)
                for i, (t, j) in enumerate(sub):
                    out.append((t, ("newline" if out else "auto") if i == 0 else j))
            if out:
                return out
    sents = split_sentences(text)
    if len(sents) > 1:
        out = []
        for s in sents:
            sub = split_text_pieces(s, budget, counter, level=2)
            for i, (t, j) in enumerate(sub):
                out.append((t, j if i > 0 else "auto"))
        return out
    clauses = split_clauses(text)
    if len(clauses) > 1:
        out = []
        for c in clauses:
            sub = split_text_pieces(c, budget, counter, level=3)
            for i, (t, j) in enumerate(sub):
                out.append((t, j if i > 0 else "auto"))
        return out
    parts = counter.hard_split(text, budget)
    return [(p, "auto" if i == 0 else "raw") for i, p in enumerate(parts)]


@dataclass
class Atom:
    kind: str  # heading / paragraph / list_item / placeholder_table / placeholder_image
    text: str
    page: int
    bbox: tuple[float, float, float, float]
    heading_path: list[str]
    ref_id: str = ""
    cont_joiner: Optional[str] = None


@dataclass
class Section:
    heading_path: list[str]
    heading: Optional[Block] = None
    leading_blocks: list[Block] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)


@dataclass
class RawChunk:
    chunk_type: str
    chapter: str
    heading_path: list[str]
    content: str
    embedding_text: str
    token_count: int
    atoms: list[Atom] = field(default_factory=list)
    ref_id: str = ""
    table: Optional[TableData] = None
    figure: Optional[FigureData] = None
    page: int = 1
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    extraction_method: str = "live_text"
    is_ocr: bool = False
    ocr_confidence: Optional[float] = None
    chunk_id: str = ""
    chunk_index: int = -1
    prev_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    related_chunk_ids: list[str] = field(default_factory=list)
    overlap_text: str = ""
    overlap_tokens: int = 0
    overlap_prev: Optional["RawChunk"] = None
    warnings: list[str] = field(default_factory=list)


def common_heading_path(paths: list[list[str]]) -> list[str]:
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


def _embed(path: list[str], content: str, counter) -> tuple[str, int]:
    emb = build_embedding_text(path, content)
    return emb, counter.count(emb)


def render_atoms(atoms: list[Atom]) -> str:
    out = ""
    prev: Optional[Atom] = None
    for a in atoms:
        if not out:
            out = a.text
        elif a.cont_joiner is not None and prev is not None:
            out = _join_pieces(out, a.text, a.cont_joiner)
        else:
            if a.kind in ("placeholder_table", "placeholder_image") or (
                    a.kind == "list_item" and prev is not None and prev.kind == "list_item"):
                sep = "\n"
            elif prev is not None and prev.kind in ("placeholder_table", "placeholder_image"):
                sep = "\n\n"
            else:
                sep = "\n\n"
            out += sep + a.text
        prev = a
    return out


# ---------------------------------------------------------------------------
# Media chunks
# ---------------------------------------------------------------------------

def build_table_content(table: TableData, row_strings: list[str], ref_id: str) -> str:
    lines = [f"[表: {ref_id}]", f"表题：{table.title or '未命名表格'}"]
    if table.context_before:
        lines.append(f"说明：{table.context_before}")
    lines.append("行数据：")
    lines.extend(f"- {r}" for r in row_strings)
    if table.context_after:
        lines.append(f"后文：{table.context_after}")
    return "\n".join(lines)


def build_image_content(fig: FigureData, ref_id: str) -> str:
    lines = [f"[图: {ref_id}]"]
    if fig.caption:
        lines.append(f"图题：{fig.caption}")
    if fig.ocr_text:
        lines.append(f"图内文字：{fig.ocr_text}")
    if fig.context_before:
        lines.append(f"前文：{fig.context_before}")
    if fig.context_after:
        lines.append(f"后文：{fig.context_after}")
    return "\n".join(lines)


def _split_table_parts(table: TableData, heading_path: list[str], counter, cfg: AppConfig) -> list[TableData]:
    hard_max = cfg.chunking.hard_max_tokens
    row_strings = format_row_strings(table.columns, table.data_rows)
    probe_ref = "table-00000000-0000"
    full_content = build_table_content(table, row_strings, probe_ref)
    _, full_tokens = _embed(heading_path, full_content, counter)
    if full_tokens <= hard_max or len(table.data_rows) <= 1:
        return [table]
    groups: list[list[int]] = []
    cur: list[int] = []
    for i in range(len(row_strings)):
        trial = cur + [i]
        content = build_table_content(table, [row_strings[k] for k in trial], probe_ref)
        _, tok = _embed(heading_path, content, counter)
        if cur and tok > hard_max:
            groups.append(cur)
            cur = [i]
        else:
            cur = trial
    if cur:
        groups.append(cur)
    parts: list[TableData] = []
    for rows_idx in groups:
        subset = [list(table.data_rows[i]) for i in rows_idx]
        parts.append(replace(table, data_rows=subset))
    return parts


def _build_media_index(blocks: list[Block], counter, cfg: AppConfig):
    media_by_ref: dict[str, RawChunk] = {}
    block_refs: dict[int, list[str]] = {}
    warnings: list[str] = []
    t_seq = 0
    i_seq = 0
    for b in blocks:
        if b.kind == "table" and b.table is not None:
            parts = _split_table_parts(b.table, b.heading_path, counter, cfg)
            refs: list[str] = []
            for part in parts:
                ref = f"table-T0000000-{t_seq:04d}"
                t_seq += 1
                part.ref_id = ref
                row_strings = format_row_strings(part.columns, part.data_rows)
                content = build_table_content(part, row_strings, ref)
                emb, tokens = _embed(b.heading_path, content, counter)
                if tokens > cfg.chunking.hard_max_tokens:
                    warnings.append(
                        f"table {part.title!r} on page {part.page} still exceeds hard_max after row split"
                    )
                rc = RawChunk(
                    chunk_type="table",
                    chapter=b.heading_path[0] if b.heading_path else "",
                    heading_path=list(b.heading_path),
                    content=content,
                    embedding_text=emb,
                    token_count=tokens,
                    ref_id=ref,
                    table=part,
                    page=part.page,
                    bbox=part.bbox,
                    extraction_method="live_text_table",
                    is_ocr=False,
                    ocr_confidence=None,
                )
                media_by_ref[ref] = rc
                refs.append(ref)
            block_refs[id(b)] = refs
        elif b.kind == "figure" and b.figure is not None:
            fig = b.figure
            ref = f"image-I0000000-{i_seq:04d}"
            i_seq += 1
            fig.ref_id = ref
            content = build_image_content(fig, ref)
            emb, tokens = _embed(b.heading_path, content, counter)
            ocr_text = bool(fig.ocr_text)
            rc = RawChunk(
                chunk_type="image",
                chapter=b.heading_path[0] if b.heading_path else "",
                heading_path=list(b.heading_path),
                content=content,
                embedding_text=emb,
                token_count=tokens,
                ref_id=ref,
                figure=fig,
                page=fig.page,
                bbox=fig.bbox,
                extraction_method="embedded_image_plus_ocr_text" if ocr_text else "embedded_image",
                is_ocr=ocr_text,
                ocr_confidence=fig.ocr_confidence,
            )
            media_by_ref[ref] = rc
            block_refs[id(b)] = [ref]
    return media_by_ref, block_refs, warnings


# ---------------------------------------------------------------------------
# Sections and atoms
# ---------------------------------------------------------------------------

def build_sections(blocks: list[Block]) -> list[Section]:
    future_headings: list[set[tuple[str, ...]]] = [set() for _ in blocks]
    running: set[tuple[str, ...]] = set()
    for i in range(len(blocks) - 1, -1, -1):
        future_headings[i] = set(running)
        if blocks[i].kind == "heading":
            running.add(tuple(blocks[i].heading_path))

    sections: list[Section] = []
    pending_leading: dict[tuple[str, ...], list[Block]] = {}
    current: Optional[Section] = None
    for i, b in enumerate(blocks):
        if b.kind == "heading":
            sec = Section(heading_path=list(b.heading_path), heading=b)
            key = tuple(b.heading_path)
            if key in pending_leading:
                sec.leading_blocks.extend(pending_leading.pop(key))
            sections.append(sec)
            current = sec
            continue
        if current is None:
            sec = Section(heading_path=list(b.heading_path), heading=None)
            sections.append(sec)
            current = sec
        if b.heading_path == current.heading_path:
            current.blocks.append(b)
        elif b.kind in ("table", "figure") and tuple(b.heading_path) in future_headings[i]:
            pending_leading.setdefault(tuple(b.heading_path), []).append(b)
        else:
            sec = Section(heading_path=list(b.heading_path), heading=None)
            sections.append(sec)
            current = sec
            current.blocks.append(b)
    return sections


def _media_atoms(block: Block, refs: list[str], media_by_ref: dict[str, RawChunk]) -> list[Atom]:
    atoms: list[Atom] = []
    for ref in refs:
        mc = media_by_ref[ref]
        kind = "placeholder_table" if mc.chunk_type == "table" else "placeholder_image"
        marker = "表" if mc.chunk_type == "table" else "图"
        atoms.append(Atom(
            kind=kind,
            text=f"[{marker}: {ref}]",
            page=block.page,
            bbox=block.bbox,
            heading_path=list(block.heading_path),
            ref_id=ref,
        ))
    return atoms


def _atoms_for_section(section: Section, media_by_ref: dict[str, RawChunk],
                       block_refs: dict[int, list[str]], counter, cfg: AppConfig) -> list[Atom]:
    atoms: list[Atom] = []
    if section.heading is not None:
        hb = section.heading
        atoms.append(Atom("heading", hb.text, hb.page, hb.bbox, list(hb.heading_path)))
    for b in section.leading_blocks:
        if b.kind in ("table", "figure"):
            atoms.extend(_media_atoms(b, block_refs.get(id(b), []), media_by_ref))
    for b in section.blocks:
        if b.kind in ("paragraph", "list_item"):
            path = b.heading_path
            prefix_tokens = counter.count(build_embedding_text(path, "")) + 2
            budget = max(64, cfg.chunking.target_max_tokens - prefix_tokens - 16)
            if counter.count(b.text) <= budget:
                atoms.append(Atom(b.kind, b.text, b.page, b.bbox, list(path)))
            else:
                for i, (piece, joiner) in enumerate(split_text_pieces(b.text, budget, counter)):
                    atoms.append(Atom(
                        b.kind, piece, b.page, b.bbox, list(path),
                        cont_joiner=None if i == 0 else joiner,
                    ))
        elif b.kind in ("table", "figure"):
            atoms.extend(_media_atoms(b, block_refs.get(id(b), []), media_by_ref))
    return atoms


def _make_text_chunk(atoms: list[Atom], counter) -> RawChunk:
    path = common_heading_path([a.heading_path for a in atoms])
    content = render_atoms(atoms)
    emb, tokens = _embed(path, content, counter)
    return RawChunk(
        chunk_type="text",
        chapter=path[0] if path else "",
        heading_path=path,
        content=content,
        embedding_text=emb,
        token_count=tokens,
        atoms=list(atoms),
        extraction_method="live_text",
        is_ocr=False,
        ocr_confidence=None,
    )


def _pack_atoms(atoms: list[Atom], counter, cfg: AppConfig) -> list[list[Atom]]:
    target_max = cfg.chunking.target_max_tokens
    groups: list[list[Atom]] = []
    cur: list[Atom] = []
    for a in atoms:
        if not cur:
            cur = [a]
            continue
        cand = cur + [a]
        path = common_heading_path([x.heading_path for x in cand])
        _, tok = _embed(path, render_atoms(cand), counter)
        if tok <= target_max:
            cur = cand
        else:
            groups.append(cur)
            cur = [a]
    if cur:
        groups.append(cur)
    # Fold a tiny trailing group into its predecessor when it fits target_max.
    if len(groups) > 1:
        last = groups[-1]
        last_path = common_heading_path([x.heading_path for x in last])
        _, last_tok = _embed(last_path, render_atoms(last), counter)
        if last_tok < cfg.chunking.min_chunk_tokens:
            comb = groups[-2] + last
            comb_path = common_heading_path([x.heading_path for x in comb])
            _, comb_tok = _embed(comb_path, render_atoms(comb), counter)
            if comb_tok <= target_max:
                groups[-2] = comb
                groups.pop()
    return groups


def _refs_in_atoms(atoms: list[Atom]) -> list[str]:
    refs: list[str] = []
    for a in atoms:
        if a.kind in ("placeholder_table", "placeholder_image") and a.ref_id:
            refs.append(a.ref_id)
    return refs


# ---------------------------------------------------------------------------
# Chapter-level merge and sentence overlap
# ---------------------------------------------------------------------------

def _merge_text_group(chunks: list[RawChunk], counter) -> RawChunk:
    if len(chunks) == 1:
        return chunks[0]
    atoms: list[Atom] = []
    for c in chunks:
        atoms.extend(c.atoms)
    merged = _make_text_chunk(atoms, counter)
    merged.warnings = [w for c in chunks for w in c.warnings]
    return merged


def _merge_chapters_balanced(raw: list[RawChunk], counter, cfg: AppConfig,
                             merge_stats: list[dict[str, Any]]) -> list[RawChunk]:
    cc = cfg.chunking
    reserve = int(round(cc.target_max_tokens * cc.overlap_ratio))
    out: list[RawChunk] = []
    i = 0
    while i < len(raw):
        chapter = raw[i].chapter
        j = i
        while j < len(raw) and raw[j].chapter == chapter:
            j += 1
        segment = raw[i:j]
        text_chunks = [rc for rc in segment if rc.chunk_type == "text"]
        if len(text_chunks) <= 1:
            out.extend(segment)
            i = j
            continue

        groups: list[list[RawChunk]] = []
        cur: list[RawChunk] = []
        for tc in text_chunks:
            if not cur:
                cur = [tc]
                continue
            limit = cc.target_max_tokens if not groups else cc.target_max_tokens - reserve
            trial = cur + [tc]
            comb = _merge_text_group(trial, counter)
            if comb.token_count <= cc.target_max_tokens and comb.token_count <= limit:
                cur = trial
            else:
                groups.append(cur)
                cur = [tc]
        if cur:
            groups.append(cur)

        merged_groups = [_merge_text_group(g, counter) for g in groups]
        if any(len(g) > 1 for g in groups):
            merge_stats.append({
                "chapter": chapter,
                "source_text_chunks": len(text_chunks),
                "merged_text_chunks": len(merged_groups),
                "groups_merged": sum(1 for g in groups if len(g) > 1),
            })

        # Attach media to the group of the last preceding text chunk.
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
        out.extend(leading_media)
        for gi, mc in enumerate(merged_groups):
            out.append(mc)
            out.extend(group_media[gi])
        i = j
    return out


def add_overlaps(raw: list[RawChunk], counter, cfg: AppConfig) -> None:
    cc = cfg.chunking
    if cc.overlap_ratio <= 0:
        return
    prev_text: Optional[RawChunk] = None

    def _complete(s: str) -> bool:
        core = s.strip().rstrip("”’」』）)\"' ")
        return len(core) >= 4 and core.endswith(("。", "！", "？", ".", "!", "?"))

    for curr in raw:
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
                    suffix = s if not suffix else _join_pieces(suffix, s)
                suffix = suffix.strip()
                if not suffix:
                    continue
                overlap_tok = counter.count(suffix)
                if overlap_tok > budget:
                    continue
                trial_content = suffix + "\n\n" + curr.content
                _, trial_tokens = _embed(curr.heading_path, trial_content, counter)
                if trial_tokens > cc.target_max_tokens:
                    continue
                if curr.content.strip().startswith(suffix):
                    continue
                best_text, best_tokens = suffix, overlap_tok
                break
            if best_text:
                new_content = best_text + "\n\n" + curr.content
                emb, tokens = _embed(curr.heading_path, new_content, counter)
                curr.content = new_content
                curr.embedding_text = emb
                curr.token_count = tokens
                curr.overlap_text = best_text
                curr.overlap_tokens = best_tokens
                curr.overlap_prev = prev
        prev_text = curr


# ---------------------------------------------------------------------------
# Finalisation: IDs, assets, related chunk_ids, output dicts
# ---------------------------------------------------------------------------

def _bboxes_for_text(rc: RawChunk) -> tuple[list[list[float]], list[dict[str, Any]]]:
    boxes: list[list[float]] = []
    details: list[dict[str, Any]] = []
    seen: set[tuple[int, tuple[float, float, float, float]]] = set()
    for a in rc.atoms:
        key = (a.page, a.bbox)
        if key in seen:
            continue
        seen.add(key)
        b = [round(float(v), 2) for v in a.bbox]
        boxes.append(b)
        details.append({
            "page": a.page,
            "book_page": a.page,
            "bbox": b,
            "kind": a.kind,
        })
    return boxes, details


def _common_fields(rc: RawChunk, doc_id: str, source_file: str, counter) -> dict[str, Any]:
    if rc.chunk_type == "text":
        page_start = min((a.page for a in rc.atoms), default=1)
        page_end = max((a.page for a in rc.atoms), default=page_start)
        boxes, details = _bboxes_for_text(rc)
    else:
        page_start = page_end = rc.page
        boxes = [[round(float(v), 2) for v in rc.bbox]]
        details = [{
            "page": rc.page,
            "book_page": rc.page,
            "bbox": boxes[0],
            "kind": rc.chunk_type,
        }]
    return {
        "chunk_id": rc.chunk_id,
        "doc_id": doc_id,
        "source_file": source_file,
        "chunk_type": rc.chunk_type,
        "chunk_index": rc.chunk_index,
        "page_start": page_start,
        "page_end": page_end,
        "book_page_start": page_start,
        "book_page_end": page_end,
        "bbox": boxes,
        "bbox_details": details,
        "heading_path": list(rc.heading_path),
        "content": rc.content,
        "embedding_text": rc.embedding_text,
        "token_count": rc.token_count,
        "content_hash": _sha256(rc.content),
        "prev_chunk_id": rc.prev_chunk_id,
        "next_chunk_id": rc.next_chunk_id,
        "related_chunk_ids": list(rc.related_chunk_ids),
        "parser_version": PARSER_VERSION,
        "extraction_method": rc.extraction_method,
        "is_ocr": rc.is_ocr,
        "ocr_confidence": rc.ocr_confidence,
    }


def _chunk_dict(rc: RawChunk, doc_id: str, source_file: str, counter) -> dict[str, Any]:
    data = _common_fields(rc, doc_id, source_file, counter)
    if rc.chunk_type == "text":
        data["contains_code"] = "```" in rc.content
        data["code_languages"] = []
    elif rc.chunk_type == "table" and rc.table is not None:
        t = rc.table
        data.update({
            "table_title": t.title,
            "caption": t.caption,
            "table_image_uri": f"assets/tables/{rc.chunk_id}.png",
            "table_html": t.table_html,
            "columns": list(t.columns),
            "has_printed_header": t.has_printed_header,
            "row_count": t.row_count,
            "context_before": t.context_before,
            "context_after": t.context_after,
        })
    elif rc.chunk_type == "image" and rc.figure is not None:
        f = rc.figure
        data.update({
            "image_uri": f"assets/images/{rc.chunk_id}.png",
            "caption": f.caption,
            "context_before": f.context_before,
            "context_after": f.context_after,
            "ocr_text": f.ocr_text,
            "source_xref": f.source_xref,
            "width_px": f.width_px,
            "height_px": f.height_px,
        })
    return data


def build_chunks(extraction: ExtractionResult, counter, cfg: AppConfig) -> dict[str, Any]:
    media_by_ref, block_refs, media_warnings = _build_media_index(extraction.blocks, counter, cfg)
    sections = build_sections(extraction.blocks)

    raw: list[RawChunk] = []
    emitted_media: set[str] = set()
    for section in sections:
        atoms = _atoms_for_section(section, media_by_ref, block_refs, counter, cfg)
        if not atoms:
            continue
        # A heading-only section produces no usable chunk.
        if all(a.kind == "heading" for a in atoms):
            continue
        for group in _pack_atoms(atoms, counter, cfg):
            tc = _make_text_chunk(group, counter)
            raw.append(tc)
            for ref in _refs_in_atoms(group):
                if ref in media_by_ref and ref not in emitted_media:
                    raw.append(media_by_ref[ref])
                    emitted_media.add(ref)

    # Emit any media not referenced by any placeholder (defensive; should not occur).
    for ref, mc in media_by_ref.items():
        if ref not in emitted_media:
            raw.append(mc)
            emitted_media.add(ref)
            media_warnings.append(f"media {mc.chunk_type} on page {mc.page} had no text placeholder; emitted standalone")

    merge_stats: list[dict[str, Any]] = []
    raw = _merge_chapters_balanced(raw, counter, cfg, merge_stats)
    add_overlaps(raw, counter, cfg)

    doc8 = extraction.doc_hash[:8]
    for idx, rc in enumerate(raw):
        rc.chunk_index = idx
        rc.chunk_id = f"{rc.chunk_type}-{doc8}-{idx:04d}"

    ref_to_id = {rc.ref_id: rc.chunk_id for rc in raw if rc.ref_id}

    def _replace_refs(text: str) -> str:
        def repl(m: re.Match) -> str:
            marker, ref = m.group(1), m.group(2)
            return f"[{marker}: {ref_to_id.get(ref, ref)}]"
        return re.sub(r"\[(表|图):\s*([A-Za-z0-9_-]+)\]", repl, text)

    for rc in raw:
        rc.content = _replace_refs(rc.content)
        if rc.chunk_type == "table" and rc.table is not None:
            rc.table.ref_id = rc.chunk_id
        elif rc.chunk_type == "image" and rc.figure is not None:
            rc.figure.ref_id = rc.chunk_id
        rc.embedding_text = build_embedding_text(rc.heading_path, rc.content)
        rc.token_count = counter.count(rc.embedding_text)

    for idx, rc in enumerate(raw):
        rc.prev_chunk_id = raw[idx - 1].chunk_id if idx > 0 else None
        rc.next_chunk_id = raw[idx + 1].chunk_id if idx + 1 < len(raw) else None

    # Resolve related chunk_ids from text placeholders (bidirectional).
    by_id = {rc.chunk_id: rc for rc in raw}
    media_related: dict[str, list[str]] = {rc.chunk_id: [] for rc in raw if rc.chunk_type in ("table", "image")}
    for rc in raw:
        if rc.chunk_type != "text":
            continue
        refs: list[str] = []
        for m in re.finditer(r"\[(表|图):\s*([A-Za-z0-9_-]+)\]", rc.content):
            marker, cid = m.group(1), m.group(2)
            target = by_id.get(cid)
            if target is None:
                continue
            expected_type = "table" if marker == "表" else "image"
            if target.chunk_type != expected_type:
                continue
            if cid not in refs:
                refs.append(cid)
        rc.related_chunk_ids = refs
        for cid in refs:
            if rc.chunk_id not in media_related.setdefault(cid, []):
                media_related[cid].append(rc.chunk_id)
    for rc in raw:
        if rc.chunk_type in ("table", "image"):
            rc.related_chunk_ids = media_related.get(rc.chunk_id, [])

    # Warnings for undersized text chunks.
    chunk_warnings: list[str] = []
    threshold = cfg.chunking.min_chunk_tokens
    for i, rc in enumerate(raw):
        if rc.chunk_type != "text" or rc.token_count >= threshold:
            continue
        prev_same = i > 0 and raw[i - 1].chunk_type == "text" and raw[i - 1].chapter == rc.chapter
        next_same = i + 1 < len(raw) and raw[i + 1].chunk_type == "text" and raw[i + 1].chapter == rc.chapter
        neighbour = (
            "adjacent same-chapter text chunk exists but merge would exceed target_max"
            if (prev_same or next_same) else "no same-chapter text neighbour (chapter boundary)"
        )
        msg = f"text chunk {rc.chunk_id} below min_chunk_tokens ({rc.token_count} < {threshold}); {neighbour}"
        rc.warnings.append(msg)
        chunk_warnings.append(msg)

    # Output dicts and asset payloads.
    text_chunks = [_chunk_dict(rc, extraction.doc_hash, extraction.source_file, counter)
                   for rc in raw if rc.chunk_type == "text"]
    table_chunks = [_chunk_dict(rc, extraction.doc_hash, extraction.source_file, counter)
                    for rc in raw if rc.chunk_type == "table"]
    image_chunks = [_chunk_dict(rc, extraction.doc_hash, extraction.source_file, counter)
                    for rc in raw if rc.chunk_type == "image"]

    assets = []
    for rc in raw:
        if rc.chunk_type == "table" and rc.table is not None:
            assets.append({"chunk_id": rc.chunk_id, "kind": "table",
                           "path": f"assets/tables/{rc.chunk_id}.png", "png_bytes": rc.table.png_bytes})
        elif rc.chunk_type == "image" and rc.figure is not None:
            assets.append({"chunk_id": rc.chunk_id, "kind": "image",
                           "path": f"assets/images/{rc.chunk_id}.png", "png_bytes": rc.figure.png_bytes})

    overlap_info = []
    for rc in raw:
        if rc.chunk_type == "text" and rc.overlap_text:
            overlap_info.append({
                "chunk_id": rc.chunk_id,
                "from_chunk_id": rc.overlap_prev.chunk_id if rc.overlap_prev is not None else None,
                "overlap_tokens": rc.overlap_tokens,
                "overlap_text": rc.overlap_text,
            })

    return {
        "text_chunks": text_chunks,
        "table_chunks": table_chunks,
        "image_chunks": image_chunks,
        "asset_payloads": assets,
        "merged_chapters": merge_stats,
        "overlap": overlap_info,
        "warnings": media_warnings + chunk_warnings,
        "raw_chunks": raw,
    }
