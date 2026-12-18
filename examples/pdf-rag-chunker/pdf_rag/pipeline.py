"""End-to-end pipeline entry point."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .chunker import chunk_document, raw_chunk_to_dict
from .config import AppConfig, default_config
from .export import build_report, write_json, write_preview
from .extract import extract_document
from .token_utils import TokenCounter
from .validate import validate_chunks


def run_pipeline(cfg: AppConfig) -> dict:
    cfg.chunking.validate()
    pdf_path = Path(cfg.input_pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale generated assets from earlier runs so the asset folders match
    # the JSON outputs exactly.
    for sub in (cfg.images.images_subdir, cfg.images.tables_subdir):
        d = cfg.output_dir / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    extraction = extract_document(pdf_path, cfg)
    counter = TokenCounter(cfg.chunking.embedding_model, local_only=cfg.chunking.tokenizer_local_only)
    raw_chunks, chunk_stats = chunk_document(extraction, counter, cfg)

    text_chunks, table_chunks, image_chunks = [], [], []
    for rc in raw_chunks:
        d = raw_chunk_to_dict(rc, extraction, cfg)
        if d["chunk_type"] == "text":
            text_chunks.append(d)
        elif d["chunk_type"] == "table":
            table_chunks.append(d)
        else:
            image_chunks.append(d)
    text_chunks.sort(key=lambda c: c["chunk_index"])
    table_chunks.sort(key=lambda c: c["chunk_index"])
    image_chunks.sort(key=lambda c: c["chunk_index"])

    validation = validate_chunks(text_chunks, table_chunks, image_chunks, extraction, counter, cfg)
    report = build_report(extraction, text_chunks, table_chunks, image_chunks, validation, chunk_stats, cfg, counter)

    write_json(cfg.output_dir / "text_chunks.json", text_chunks)
    write_json(cfg.output_dir / "table_chunks.json", table_chunks)
    write_json(cfg.output_dir / "image_chunks.json", image_chunks)
    write_preview(cfg.output_dir, text_chunks, table_chunks, image_chunks, report)
    write_json(cfg.output_dir / "report.json", report)

    if not validation["passed"]:
        raise RuntimeError("Validation failed: " + "; ".join(validation["errors"]))

    return {
        "output_dir": str(cfg.output_dir),
        "doc_id": extraction.doc_hash,
        "counts": report["counts"],
        "text_token_range": (
            report["token_distribution"]["by_type"]["text"].get("min"),
            report["token_distribution"]["by_type"]["text"].get("max"),
        ),
        "validation_passed": validation["passed"],
        "overlaps": report["overlap"]["applied_count"],
        "warnings": {
            "over_hard_limit": len(report["warnings"]["over_hard_limit"]),
            "over_target_max": len(report["warnings"]["over_target_max"]),
            "under_min_chunk_text": len(report["warnings"]["under_min_chunk_text"]),
            "suspected_broken_tables": len(report["warnings"]["suspected_broken_tables"]),
            "low_confidence_pages": len(report["warnings"]["low_confidence_pages"]),
            "low_confidence_lines": len(report["warnings"]["low_confidence_lines"]),
            "unmapped_headings": len(report["warnings"]["unmapped_headings"]),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m pdf_rag",
        description="Parse, clean and chunk a PDF for RAG (no embedding, no DB, no VLM).",
    )
    p.add_argument("input_pdf", nargs="?", default=None, help="input PDF path (default from config)")
    p.add_argument("--output-dir", default=None, help="output directory (default: rag_output)")
    p.add_argument("--target-min", type=int, default=None, help="target minimum tokens (default 500)")
    p.add_argument("--target-max", type=int, default=None, help="target maximum tokens (default 800)")
    p.add_argument("--hard-max", type=int, default=None, help="hard token limit (default 8192)")
    p.add_argument("--min-chunk", type=int, default=None, help="merge text chunks below this size (default 100)")
    p.add_argument("--overlap-ratio", type=float, default=None, help="sentence overlap ratio between adjacent text chunks (default 0.10)")
    p.add_argument("--embedding-model", default=None, help="embedding model whose tokenizer counts tokens (default BAAI/bge-m3)")
    p.add_argument("--no-ocr-cache", action="store_true", help="ignore cached Vision OCR JSON results")
    return p


def cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = default_config()
    overrides: dict = {}
    if args.input_pdf is not None:
        overrides["input_pdf"] = Path(args.input_pdf)
    if args.output_dir is not None:
        overrides["output_dir"] = Path(args.output_dir)
    if args.target_min is not None:
        overrides["target_min_tokens"] = args.target_min
    if args.target_max is not None:
        overrides["target_max_tokens"] = args.target_max
    if args.hard_max is not None:
        overrides["hard_max_tokens"] = args.hard_max
    if args.min_chunk is not None:
        overrides["min_chunk_tokens"] = args.min_chunk
    if args.overlap_ratio is not None:
        overrides["overlap_ratio"] = args.overlap_ratio
    if args.embedding_model is not None:
        overrides["embedding_model"] = args.embedding_model
    if args.no_ocr_cache:
        overrides["use_ocr_cache"] = False
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    summary = run_pipeline(cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
