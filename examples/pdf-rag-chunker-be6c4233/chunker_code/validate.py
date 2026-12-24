"""Automatic validation of chunk outputs against the chunker specification."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from config import PARSER_VERSION
from models import ExtractionResult
from token_utils import build_embedding_text

COMMON_FIELDS = [
    "chunk_id", "doc_id", "source_file", "chunk_type", "chunk_index",
    "page_start", "page_end", "bbox", "heading_path", "content", "embedding_text",
    "token_count", "content_hash", "prev_chunk_id", "next_chunk_id",
    "related_chunk_ids", "parser_version", "extraction_method", "is_ocr",
    "ocr_confidence",
]
TABLE_FIELDS = [
    "table_title", "table_image_uri", "table_html", "caption", "columns",
    "has_printed_header", "row_count", "context_before", "context_after",
]
IMAGE_FIELDS = [
    "image_uri", "caption", "context_before", "context_after", "ocr_text",
    "source_xref", "width_px", "height_px",
]
TEXT_FIELDS = ["contains_code", "code_languages"]
FORBIDDEN_FIELDS = {
    "table_id", "image_id", "part_index", "part_total",
    "source_row_start", "source_row_end", "table_ids", "image_ids",
}
TABLE_PH_RE = re.compile(r"\[表:\s*([A-Za-z0-9_-]+)\]")
IMAGE_PH_RE = re.compile(r"\[图:\s*([A-Za-z0-9_-]+)\]")
ID_RE = re.compile(r"^(text|table|image)-([0-9a-f]{8})-(\d{4})$")


def _check(checks: list[dict[str, Any]], name: str, ok: bool, detail: str = "") -> None:
    checks.append({"name": name, "passed": bool(ok), "detail": detail})


def _fences_balanced(text: str) -> bool:
    runs = re.findall(r"`{3,}", text or "")
    if not runs:
        return True
    # Count fences per line; all fence lines must appear in matched pairs.
    n = sum(1 for line in (text or "").splitlines() if line.strip().startswith("```"))
    return n % 2 == 0


def validate_outputs(text_chunks: list[dict[str, Any]], table_chunks: list[dict[str, Any]],
                     image_chunks: list[dict[str, Any]], extraction: ExtractionResult,
                     counter, cfg, output_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    all_chunks = sorted(text_chunks + table_chunks + image_chunks, key=lambda c: c["chunk_index"])
    by_id = {c["chunk_id"]: c for c in all_chunks}
    doc8 = extraction.doc_hash[:8]

    # 1. IDs unique, format and type/index consistency.
    ids = [c["chunk_id"] for c in all_chunks]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    _check(checks, "chunk_ids_unique", not dup and len(ids) == len(set(ids)),
           f"{len(ids)} chunks" + (f"; duplicates={dup[:5]}" if dup else ""))
    if dup:
        errors.append(f"duplicate chunk_id(s): {dup[:5]}")

    bad_ids = []
    for c in all_chunks:
        m = ID_RE.fullmatch(c["chunk_id"])
        if not m:
            bad_ids.append(f"{c['chunk_id']}:format")
            continue
        ctype, d8, idx = m.group(1), m.group(2), int(m.group(3))
        if ctype != c["chunk_type"] or d8 != doc8 or idx != c["chunk_index"]:
            bad_ids.append(f"{c['chunk_id']}:type/doc/index mismatch")
    _check(checks, "chunk_id_format_and_type_index", not bad_ids, f"bad={bad_ids[:5]}")
    if bad_ids:
        errors.append(f"bad chunk_id format/consistency: {bad_ids[:5]}")

    idxs = [c["chunk_index"] for c in all_chunks]
    _check(checks, "chunk_index_contiguous", idxs == list(range(len(all_chunks))),
           f"indices {min(idxs) if idxs else None}..{max(idxs) if idxs else None}")
    _check(checks, "chunk_type_partition",
           all(c["chunk_type"] == "text" for c in text_chunks)
           and all(c["chunk_type"] == "table" for c in table_chunks)
           and all(c["chunk_type"] == "image" for c in image_chunks),
           "each output file contains only its chunk type")

    # 2. required / forbidden fields.
    missing: list[str] = []
    forbidden: list[str] = []
    for c in all_chunks:
        need = COMMON_FIELDS + (
            TABLE_FIELDS if c["chunk_type"] == "table"
            else IMAGE_FIELDS if c["chunk_type"] == "image"
            else TEXT_FIELDS
        )
        for f in need:
            if f not in c:
                missing.append(f"{c.get('chunk_id')}:{f}")
        for f in FORBIDDEN_FIELDS:
            if f in c:
                forbidden.append(f"{c.get('chunk_id')}:{f}")
    _check(checks, "required_fields_present", not missing, f"missing={missing[:6]}")
    _check(checks, "no_legacy_or_part_fields", not forbidden, f"forbidden={forbidden[:6]}")
    if missing:
        errors.append(f"missing required fields: {missing[:6]}")
    if forbidden:
        errors.append(f"legacy/part fields still present: {forbidden[:6]}")

    # 3. token count and embedding_text.
    over_hard = [c["chunk_id"] for c in all_chunks if c["token_count"] > cfg.chunking.hard_max_tokens]
    _check(checks, "no_chunk_over_hard_max", not over_hard,
           f"hard_max={cfg.chunking.hard_max_tokens}; over={over_hard[:5]}")
    if over_hard:
        errors.append(f"chunks over hard max: {over_hard[:5]}")
    count_mismatch = []
    emb_mismatch = []
    for c in all_chunks:
        expected_emb = build_embedding_text(c["heading_path"], c["content"])
        if c["embedding_text"] != expected_emb:
            emb_mismatch.append(c["chunk_id"])
        if counter.count(c["embedding_text"]) != c["token_count"]:
            count_mismatch.append(c["chunk_id"])
    _check(checks, "token_count_matches_tokenizer", not count_mismatch,
           f"mismatches={count_mismatch[:5]}")
    _check(checks, "embedding_text_is_heading_path_plus_content", not emb_mismatch,
           f"mismatches={emb_mismatch[:5]}")
    if count_mismatch:
        errors.append(f"token_count mismatch: {count_mismatch[:5]}")

    # 4. content hashes, code fences, content non-empty.
    hash_bad = [c["chunk_id"] for c in all_chunks
                if c["content_hash"] != hashlib.sha256(c["content"].encode("utf-8")).hexdigest()]
    _check(checks, "content_hash_matches", not hash_bad, f"mismatches={hash_bad[:5]}")
    if hash_bad:
        errors.append(f"content_hash mismatch: {hash_bad[:5]}")
    bad_fences = [c["chunk_id"] for c in all_chunks if not _fences_balanced(c["content"])]
    _check(checks, "code_fences_balanced", not bad_fences, f"unbalanced={bad_fences[:5]}")
    if bad_fences:
        errors.append(f"unbalanced code fences: {bad_fences[:5]}")
    empty = [c["chunk_id"] for c in all_chunks if not c["content"].strip()]
    _check(checks, "no_empty_content", not empty, f"empty={empty[:5]}")
    if empty:
        errors.append(f"empty content: {empty[:5]}")

    # 5. prev / next chain.
    chain_bad = []
    for i, c in enumerate(all_chunks):
        exp_prev = all_chunks[i - 1]["chunk_id"] if i > 0 else None
        exp_next = all_chunks[i + 1]["chunk_id"] if i + 1 < len(all_chunks) else None
        if c.get("prev_chunk_id") != exp_prev or c.get("next_chunk_id") != exp_next:
            chain_bad.append(c["chunk_id"])
    _check(checks, "prev_next_chain_consistent", not chain_bad, f"broken={chain_bad[:5]}")
    if chain_bad:
        errors.append(f"prev/next chain broken: {chain_bad[:5]}")

    # 6. related IDs exist and are not self.
    bad_rel = []
    for c in all_chunks:
        for rid in c.get("related_chunk_ids", []):
            if rid not in by_id:
                bad_rel.append(f"{c['chunk_id']}->{rid}")
            if rid == c["chunk_id"]:
                bad_rel.append(f"{c['chunk_id']}->self")
    _check(checks, "related_chunk_ids_exist", not bad_rel, f"bad={bad_rel[:5]}")
    if bad_rel:
        errors.append(f"related IDs missing/self: {bad_rel[:5]}")

    # 7. Media self-marker first line.
    marker_bad = []
    for c in table_chunks:
        first = c["content"].splitlines()[0].strip() if c["content"].splitlines() else ""
        if first != f"[表: {c['chunk_id']}]":
            marker_bad.append(f"{c['chunk_id']}:self marker {first!r}")
    for c in image_chunks:
        first = c["content"].splitlines()[0].strip() if c["content"].splitlines() else ""
        if first != f"[图: {c['chunk_id']}]":
            marker_bad.append(f"{c['chunk_id']}:self marker {first!r}")
    _check(checks, "media_self_markers_use_chunk_id", not marker_bad, f"bad={marker_bad[:5]}")
    if marker_bad:
        errors.append(f"media self-marker mismatch: {marker_bad[:5]}")

    # 8. placeholders <-> related chunk_ids bidirectional.
    placeholder_bad: list[str] = []
    text_refs: dict[str, list[str]] = {}
    for c in text_chunks:
        expected: list[str] = []
        for m in TABLE_PH_RE.finditer(c["content"]):
            ref = m.group(1)
            target = by_id.get(ref)
            if target is None:
                placeholder_bad.append(f"{c['chunk_id']}:unknown table {ref}")
            elif target["chunk_type"] != "table":
                placeholder_bad.append(f"{c['chunk_id']}:{ref} is not table")
            elif ref not in expected:
                expected.append(ref)
        for m in IMAGE_PH_RE.finditer(c["content"]):
            ref = m.group(1)
            target = by_id.get(ref)
            if target is None:
                placeholder_bad.append(f"{c['chunk_id']}:unknown image {ref}")
            elif target["chunk_type"] != "image":
                placeholder_bad.append(f"{c['chunk_id']}:{ref} is not image")
            elif ref not in expected:
                expected.append(ref)
        if set(expected) != set(c.get("related_chunk_ids", [])):
            placeholder_bad.append(
                f"{c['chunk_id']}:related mismatch {sorted(expected)} vs {sorted(c.get('related_chunk_ids', []))}"
            )
        if expected:
            text_refs[c["chunk_id"]] = expected

    for media in table_chunks + image_chunks:
        referencing = [tid for tid, refs in text_refs.items() if media["chunk_id"] in refs]
        if set(referencing) != set(media.get("related_chunk_ids", [])):
            placeholder_bad.append(
                f"{media['chunk_id']}:related text mismatch {sorted(referencing)} vs {sorted(media.get('related_chunk_ids', []))}"
            )
        if not referencing:
            placeholder_bad.append(f"{media['chunk_id']}:not referenced by any text placeholder")
    _check(checks, "placeholders_and_related_ids_bidirectional", not placeholder_bad,
           f"problems={placeholder_bad[:5]}")
    if placeholder_bad:
        errors.append(f"placeholder/related mismatch: {placeholder_bad[:5]}")

    # 9. No temporary/internal reference markers left.
    leftover = []
    for c in all_chunks:
        for m in re.finditer(r"\[(?:表|图):\s*([A-Za-z0-9_-]+)\]", c["content"]):
            ref = m.group(1)
            if ref not in by_id:
                leftover.append(f"{c['chunk_id']}:{ref}")
    _check(checks, "no_unresolved_placeholders", not leftover, f"leftover={leftover[:5]}")
    if leftover:
        errors.append(f"unresolved placeholders: {leftover[:5]}")

    # 10. Assets path convention, existence and non-empty content.
    asset_bad = []
    for c in table_chunks:
        expected_uri = f"assets/tables/{c['chunk_id']}.png"
        if c["table_image_uri"] != expected_uri:
            asset_bad.append(f"{c['chunk_id']}:uri {c['table_image_uri']}")
        path = output_dir / c["table_image_uri"]
        if not path.is_file() or path.stat().st_size == 0:
            asset_bad.append(f"{c['chunk_id']}:missing/empty {c['table_image_uri']}")
        elif path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            asset_bad.append(f"{c['chunk_id']}:not png")
    for c in image_chunks:
        expected_uri = f"assets/images/{c['chunk_id']}.png"
        if c["image_uri"] != expected_uri:
            asset_bad.append(f"{c['chunk_id']}:uri {c['image_uri']}")
        path = output_dir / c["image_uri"]
        if not path.is_file() or path.stat().st_size == 0:
            asset_bad.append(f"{c['chunk_id']}:missing/empty {c['image_uri']}")
        elif path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
            asset_bad.append(f"{c['chunk_id']}:not png")
    _check(checks, "assets_use_chunk_id_and_exist", not asset_bad, f"problems={asset_bad[:5]}")
    if asset_bad:
        errors.append(f"asset problems: {asset_bad[:5]}")

    # 11. Table structure & content rows.
    table_bad = []
    for c in table_chunks:
        html = c.get("table_html", "")
        if not html.lstrip().startswith("<table") or not html.rstrip().endswith("</table>"):
            table_bad.append(f"{c['chunk_id']}:html wrapper")
        if c.get("row_count", 0) < 1:
            table_bad.append(f"{c['chunk_id']}:row_count")
        if not isinstance(c.get("columns"), list) or not c["columns"]:
            table_bad.append(f"{c['chunk_id']}:columns")
        if "行数据：" not in c["content"]:
            table_bad.append(f"{c['chunk_id']}:missing 行数据")
        row_lines = [ln for ln in c["content"].splitlines() if ln.startswith("- ")]
        if len(row_lines) != c.get("row_count"):
            table_bad.append(f"{c['chunk_id']}:row lines {len(row_lines)} != row_count {c.get('row_count')}")
        if isinstance(c.get("columns"), list) and len(c["columns"]) > 1:
            for ln in row_lines:
                if " | " not in ln:
                    table_bad.append(f"{c['chunk_id']}:row missing separators")
                    break
    _check(checks, "table_structure_and_content", not table_bad, f"problems={table_bad[:5]}")
    if table_bad:
        errors.append(f"table problems: {table_bad[:5]}")

    # 12. Image metadata types.
    image_bad = []
    for c in image_chunks:
        for f in ("caption", "context_before", "context_after", "ocr_text"):
            if not isinstance(c.get(f), str):
                image_bad.append(f"{c['chunk_id']}:{f} not str")
        if not isinstance(c.get("width_px"), int) or c.get("width_px", 0) <= 0:
            image_bad.append(f"{c['chunk_id']}:width_px")
        if not isinstance(c.get("height_px"), int) or c.get("height_px", 0) <= 0:
            image_bad.append(f"{c['chunk_id']}:height_px")
    _check(checks, "image_metadata_types", not image_bad, f"problems={image_bad[:5]}")
    if image_bad:
        errors.append(f"image metadata problems: {image_bad[:5]}")

    # 13. doc-level fields, page ranges, text metadata.
    doc_bad = [c["chunk_id"] for c in all_chunks
               if c["doc_id"] != extraction.doc_hash or c["parser_version"] != PARSER_VERSION
               or c["source_file"] != extraction.source_file]
    _check(checks, "doc_id_source_parser_consistent", not doc_bad, f"bad={doc_bad[:5]}")
    if doc_bad:
        errors.append(f"doc field mismatch: {doc_bad[:5]}")
    page_bad = [c["chunk_id"] for c in all_chunks if not (1 <= c["page_start"] <= c["page_end"])]
    _check(checks, "page_ranges_valid", not page_bad, f"bad={page_bad[:5]}")
    if page_bad:
        errors.append(f"page ranges invalid: {page_bad[:5]}")
    text_bad = []
    for c in text_chunks:
        if c["contains_code"] != ("```" in c["content"]):
            text_bad.append(f"{c['chunk_id']}:contains_code")
        if not isinstance(c["code_languages"], list):
            text_bad.append(f"{c['chunk_id']}:code_languages")
        if not isinstance(c["heading_path"], list) or not all(isinstance(x, str) for x in c["heading_path"]):
            text_bad.append(f"{c['chunk_id']}:heading_path")
    _check(checks, "text_metadata_consistent", not text_bad, f"bad={text_bad[:5]}")
    if text_bad:
        errors.append(f"text metadata problems: {text_bad[:5]}")

    # 14. Hard max check should already hold; also ensure target_max overflow is reported
    # as a warning only if it came from final chunk_id token growth (not a hard error).
    over_target = [c["chunk_id"] for c in all_chunks if c["token_count"] > cfg.chunking.target_max_tokens]
    checks.append({
        "name": "within_target_max_preferred",
        "passed": True,
        "detail": f"chunks above target_max={cfg.chunking.target_max_tokens} (warning only): {over_target[:8]}",
    })

    passed = all(ch["passed"] for ch in checks)
    return {
        "passed": passed,
        "checks": checks,
        "errors": errors,
        "chunk_count": len(all_chunks),
    }
