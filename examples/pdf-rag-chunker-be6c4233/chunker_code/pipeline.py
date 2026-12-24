"""End-to-end pipeline: extract PDF -> chunk -> write assets/JSON/preview/report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from chunker import build_chunks
from config import AppConfig
from export import build_report, write_json, write_preview
from extract import extract_document, sha256_file
from ocr import VisionOCR
from token_utils import TokenCounter
from validate import validate_outputs


def _clean_outputs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("text_chunks.json", "table_chunks.json", "image_chunks.json", "preview.md", "report.json"):
        p = output_dir / name
        if p.exists():
            p.unlink()
    for sub in ("assets/images", "assets/tables"):
        d = output_dir / sub
        if d.exists():
            for f in d.glob("*.png"):
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)


def run(pdf_path: Path, code_dir: Path | None = None, quiet: bool = False) -> dict:
    code_dir = (code_dir or Path(__file__).resolve().parent).resolve()
    work_dir = code_dir.parent
    project_root = work_dir.parent
    if not pdf_path.is_absolute():
        cand = (Path.cwd() / pdf_path).resolve()
        if not cand.exists():
            cand = (project_root / pdf_path).resolve()
        pdf_path = cand
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc_hash = sha256_file(pdf_path)
    hash8 = doc_hash[:8]
    expected_name = f"pdf-rag-chunker-{hash8}"
    if work_dir.name != expected_name:
        raise RuntimeError(
            f"work directory {work_dir.name!r} does not match PDF hash directory {expected_name!r}"
        )

    output_dir = work_dir / "chunk_output"
    _clean_outputs(output_dir)

    cfg = AppConfig(work_dir=work_dir, output_dir=output_dir, code_dir=code_dir)
    cfg.validate()

    ocr = VisionOCR(cfg.ocr, cache_root=code_dir / cfg.ocr.cache_dir)
    if not quiet:
        print(f"[1/5] Extracting layout/tables/figures from {pdf_path.name} ...")
    extraction = extract_document(pdf_path, cfg, ocr)

    if not quiet:
        print("[2/5] Loading embedding tokenizer and chunking ...")
    counter = TokenCounter(cfg.chunking.embedding_model, cfg.chunking.tokenizer_local_only)
    result = build_chunks(extraction, counter, cfg)

    if not quiet:
        print("[3/5] Writing image/table assets ...")
    for asset in result["asset_payloads"]:
        target = output_dir / asset["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(asset["png_bytes"])

    validation = validate_outputs(
        result["text_chunks"], result["table_chunks"], result["image_chunks"],
        extraction, counter, cfg, output_dir,
    )

    warnings = extraction.warnings + result["warnings"]
    report = build_report(
        extraction, result["text_chunks"], result["table_chunks"], result["image_chunks"],
        validation, result["merged_chapters"], result["overlap"], warnings, cfg, counter,
    )

    if not quiet:
        print("[4/5] Writing JSON / preview / report ...")
    write_json(output_dir / "text_chunks.json", result["text_chunks"])
    write_json(output_dir / "table_chunks.json", result["table_chunks"])
    write_json(output_dir / "image_chunks.json", result["image_chunks"])
    write_preview(output_dir, result["text_chunks"], result["table_chunks"],
                  result["image_chunks"], report)
    write_json(output_dir / "report.json", report)

    if not quiet:
        print("[5/5] Done.")
        print(
            f"chunks: text={len(result['text_chunks'])}, "
            f"table={len(result['table_chunks'])}, image={len(result['image_chunks'])}"
        )
        print(f"validation passed: {validation['passed']}")
        if not validation["passed"]:
            for err in validation["errors"]:
                print("  ERROR:", err, file=sys.stderr)
        if warnings:
            print(f"warnings: {len(warnings)}")
            for w in warnings:
                print("  WARN:", w)
        print(f"output: {output_dir}")
    return {
        "report": report,
        "validation": validation,
        "text_chunks": result["text_chunks"],
        "table_chunks": result["table_chunks"],
        "image_chunks": result["image_chunks"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract and chunk KSM137 PDF for RAG.")
    parser.add_argument(
        "--pdf",
        default="KSM137-user-guide.pdf",
        help="Path to the PDF (default: KSM137-user-guide.pdf, resolved from cwd then project root).",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    args = parser.parse_args(argv)
    out = run(Path(args.pdf), quiet=args.quiet)
    return 0 if out["validation"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
