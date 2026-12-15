"""Automatic validation of chunk outputs."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .chunker import IMAGE_ID_RE, TABLE_ID_RE
from .code import fences_balanced
from .config import AppConfig, PARSER_VERSION
from .token_utils import TokenCounter, build_embedding_text


COMMON_FIELDS = [
    "chunk_id", "doc_id", "source_file", "chunk_type", "chunk_index",
    "page_start", "page_end", "bbox", "heading_path", "content", "embedding_text",
    "token_count", "content_hash", "prev_chunk_id", "next_chunk_id",
    "related_chunk_ids", "parser_version",
]
TABLE_FIELDS = ["table_id", "table_html", "table_image_uri", "part_index", "part_total"]
IMAGE_FIELDS = ["image_id", "image_uri", "caption", "context_before", "context_after"]
TEXT_FIELDS = ["contains_code", "code_languages"]


def _check(checks: list[dict[str, Any]], name: str, ok: bool, detail: str = "") -> None:
    checks.append({"name": name, "passed": bool(ok), "detail": detail})


def validate_chunks(text_chunks: list[dict[str, Any]], table_chunks: list[dict[str, Any]],
                    image_chunks: list[dict[str, Any]], extraction,
                    counter: TokenCounter, cfg: AppConfig) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    all_chunks = sorted(text_chunks + table_chunks + image_chunks, key=lambda c: c["chunk_index"])
    by_id = {c["chunk_id"]: c for c in all_chunks}

    # 1. IDs unique
    ids = [c["chunk_id"] for c in all_chunks]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    _check(checks, "chunk_ids_unique", not dup and len(ids) == len(set(ids)),
           f"{len(ids)} chunks" + (f"; duplicates={dup[:5]}" if dup else ""))
    if dup:
        errors.append(f"duplicate chunk_id(s): {dup[:5]}")

    # 2. chunk_index contiguous & unique, file partition matches type
    idxs = [c["chunk_index"] for c in all_chunks]
    _check(checks, "chunk_index_contiguous", idxs == list(range(len(all_chunks))),
           f"indices {min(idxs) if idxs else None}..{max(idxs) if idxs else None}")
    _check(checks, "chunk_type_partition",
           all(c["chunk_type"] == "text" for c in text_chunks) and
           all(c["chunk_type"] == "table" for c in table_chunks) and
           all(c["chunk_type"] == "image" for c in image_chunks),
           "each output file contains only its chunk type")

    # 3. required fields
    missing: list[str] = []
    for c in all_chunks:
        need = COMMON_FIELDS + (TABLE_FIELDS if c["chunk_type"] == "table"
                                else IMAGE_FIELDS if c["chunk_type"] == "image" else TEXT_FIELDS)
        for f in need:
            if f not in c:
                missing.append(f"{c.get('chunk_id')}:{f}")
    _check(checks, "required_fields_present", not missing, f"missing={missing[:6]}")
    if missing:
        errors.append(f"missing required fields: {missing[:6]}")

    # 4. token counts <= hard max and exact with tokenizer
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

    # 5. content hashes
    hash_bad = [c["chunk_id"] for c in all_chunks
                if c["content_hash"] != hashlib.sha256(c["content"].encode("utf-8")).hexdigest()]
    _check(checks, "content_hash_matches", not hash_bad, f"mismatches={hash_bad[:5]}")
    if hash_bad:
        errors.append(f"content_hash mismatch: {hash_bad[:5]}")

    # 6. code fences balanced in every chunk
    bad_fences = [c["chunk_id"] for c in all_chunks if not fences_balanced(c["content"])]
    _check(checks, "code_fences_balanced", not bad_fences, f"unbalanced={bad_fences[:5]}")
    if bad_fences:
        errors.append(f"unbalanced code fences: {bad_fences[:5]}")

    # 7. prev / next chain
    chain_bad = []
    for i, c in enumerate(all_chunks):
        exp_prev = all_chunks[i - 1]["chunk_id"] if i > 0 else None
        exp_next = all_chunks[i + 1]["chunk_id"] if i + 1 < len(all_chunks) else None
        if c.get("prev_chunk_id") != exp_prev or c.get("next_chunk_id") != exp_next:
            chain_bad.append(c["chunk_id"])
    _check(checks, "prev_next_chain_consistent", not chain_bad, f"broken={chain_bad[:5]}")
    if chain_bad:
        errors.append(f"prev/next chain broken: {chain_bad[:5]}")

    # 8. related IDs exist
    bad_rel = []
    for c in all_chunks:
        for rid in c.get("related_chunk_ids", []):
            if rid not in by_id:
                bad_rel.append(f"{c['chunk_id']}->{rid}")
            if rid == c["chunk_id"]:
                bad_rel.append(f"{c['chunk_id']}->self")
    _check(checks, "related_chunk_ids_exist", not bad_rel, f"bad={bad_rel[:5]}")
    if bad_rel:
        errors.append(f"related IDs missing: {bad_rel[:5]}")

    # 9. table consistency
    table_ids = {c["table_id"] for c in table_chunks}
    by_table: dict[str, list[dict[str, Any]]] = defaultdict(list)
    table_bad = []
    for c in table_chunks:
        by_table[c["table_id"]].append(c)
    for tid, parts in by_table.items():
        parts_sorted = sorted(parts, key=lambda p: p["part_index"])
        total = parts_sorted[0]["part_total"]
        if len(parts) != total or [p["part_index"] for p in parts_sorted] != list(range(1, total + 1)):
            table_bad.append(f"{tid}:part_index/part_total")
        if len({p["table_html"] for p in parts}) != 1:
            table_bad.append(f"{tid}:table_html differs across parts")
        if not parts_sorted[0]["table_html"].lstrip().startswith("<table"):
            table_bad.append(f"{tid}:html_wrapper")
        for p in parts:
            uri = cfg.output_dir / p["table_image_uri"]
            if not uri.exists():
                table_bad.append(f"{tid}:missing_image {p['table_image_uri']}")
            if p["source_row_end"] < p["source_row_start"]:
                table_bad.append(f"{tid}:row range")
    for c in table_chunks:
        if not c.get("table_id"):
            table_bad.append(c["chunk_id"])
    _check(checks, "table_structure_and_assets", not table_bad, f"problems={table_bad[:5]}")
    if table_bad:
        errors.append(f"table validation problems: {table_bad[:5]}")

    # 10. image assets & unique ids
    image_ids = [c["image_id"] for c in image_chunks]
    image_bad = []
    if len(image_ids) != len(set(image_ids)):
        image_bad.append("duplicate image_id")
    for c in image_chunks:
        if not (cfg.output_dir / c["image_uri"]).exists():
            image_bad.append(f"{c['chunk_id']}:missing_image {c['image_uri']}")
        if not isinstance(c.get("caption"), str) or not isinstance(c.get("context_before"), str) or not isinstance(c.get("context_after"), str):
            image_bad.append(f"{c['chunk_id']}:caption/context types")
    _check(checks, "image_assets_and_ids", not image_bad, f"problems={image_bad[:5]}")
    if image_bad:
        errors.append(f"image validation problems: {image_bad[:5]}")

    # 11. placeholders <-> related IDs bidirectional consistency
    table_chunk_ids: dict[str, list[str]] = defaultdict(list)
    for c in table_chunks:
        table_chunk_ids[c["table_id"]].append(c["chunk_id"])
    image_chunk_ids = {c["image_id"]: c["chunk_id"] for c in image_chunks}
    placeholder_bad = []
    for c in text_chunks:
        expected = set()
        for tid in TABLE_ID_RE.findall(c["content"]):
            if tid not in table_ids:
                placeholder_bad.append(f"{c['chunk_id']}:unknown table {tid}")
            expected.update(table_chunk_ids.get(tid, []))
        for iid in IMAGE_ID_RE.findall(c["content"]):
            if iid not in image_chunk_ids:
                placeholder_bad.append(f"{c['chunk_id']}:unknown image {iid}")
            if iid in image_chunk_ids:
                expected.add(image_chunk_ids[iid])
        expected.discard(c["chunk_id"])
        if expected != set(c["related_chunk_ids"]):
            placeholder_bad.append(f"{c['chunk_id']}:related mismatch {sorted(expected)} vs {sorted(c['related_chunk_ids'])}")
    # media -> referencing text chunk exists
    for c in table_chunks + image_chunks:
        if c["chunk_type"] == "table":
            ref_pat = re.compile(r"\[表:\s*" + re.escape(c["table_id"]) + r"\]")
        else:
            ref_pat = re.compile(r"\[图:\s*" + re.escape(c["image_id"]) + r"\]")
        referencing = {t["chunk_id"] for t in text_chunks if ref_pat.search(t["content"])}
        for rid in c["related_chunk_ids"]:
            if rid not in referencing:
                placeholder_bad.append(f"{c['chunk_id']}:related text {rid} lacks placeholder")
        if referencing and not set(c["related_chunk_ids"]) >= referencing:
            placeholder_bad.append(f"{c['chunk_id']}:missing related text ids {sorted(referencing - set(c['related_chunk_ids']))}")
    _check(checks, "placeholders_and_related_ids_bidirectional", not placeholder_bad,
           f"problems={placeholder_bad[:5]}")
    if placeholder_bad:
        errors.append(f"placeholder/related mismatch: {placeholder_bad[:5]}")

    # 12. non-empty content, page ranges, doc-level fields
    empty = [c["chunk_id"] for c in all_chunks if not c["content"].strip()]
    _check(checks, "no_empty_content", not empty, f"empty={empty[:5]}")
    page_bad = [c["chunk_id"] for c in all_chunks if not (1 <= c["page_start"] <= c["page_end"])]
    _check(checks, "page_ranges_valid", not page_bad, f"bad={page_bad[:5]}")
    doc_bad = [c["chunk_id"] for c in all_chunks
               if c["doc_id"] != extraction.doc_hash or c["parser_version"] != PARSER_VERSION
               or c["source_file"] != extraction.source_file]
    _check(checks, "doc_id_source_parser_consistent", not doc_bad, f"bad={doc_bad[:5]}")
    # text types + code metadata coherence
    text_bad = []
    for c in text_chunks:
        if c["contains_code"] != ("```" in c["content"]):
            text_bad.append(f"{c['chunk_id']}:contains_code")
        if not isinstance(c["code_languages"], list):
            text_bad.append(f"{c['chunk_id']}:code_languages")
    _check(checks, "text_code_metadata_consistent", not text_bad, f"bad={text_bad[:5]}")

    passed = all(ch["passed"] for ch in checks)
    return {
        "passed": passed,
        "checks": checks,
        "errors": errors,
        "chunk_count": len(all_chunks),
    }
