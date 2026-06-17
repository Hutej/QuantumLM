#!/usr/bin/env python3
"""
QuantumLM Document Worker — One worker per document.

Models loaded ONCE. PDF opened ONCE. All chunks processed sequentially.
Merge happens inside the worker. Only the final merged JSON is written.

When this process exits, the OS reclaims ALL native memory and CUDA contexts.

Used by SubprocessDoclingExtractor as the primary extraction path.
Falls back to subprocess_chunk_worker.py only for recovery (CPU/alt backend).
"""

import os
import sys
import gc
import json
import argparse
import logging
import time
import traceback
from pathlib import Path

# Add project root for chunk_merge import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("DocumentWorker")


def write_status(path, data):
    """Atomic status write."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="Docling Document Worker")
    parser.add_argument("--pdf", type=str, required=True)
    parser.add_argument("--total-pages", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--adaptive-backoff", type=str, default="3,2,1",
                        help="Comma-separated backoff sizes")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to write final merged DoclingDocument JSON")
    parser.add_argument("--status-output", type=str, required=True,
                        help="Path to write per-chunk status JSON")
    parser.add_argument("--do-ocr", type=str, default="false")
    parser.add_argument("--do-table-structure", type=str, default="true")
    parser.add_argument("--images-scale", type=float, default=1.0)
    parser.add_argument("--backend", type=str, default="docling_parse",
                        choices=["docling_parse", "pypdfium2"])
    args = parser.parse_args()

    do_ocr = args.do_ocr.lower() == "true"
    do_table = args.do_table_structure.lower() == "true"
    backoff_sizes = [int(x) for x in args.adaptive_backoff.split(",") if x.strip()]
    chunk_sizes_to_try = [args.chunk_size] + backoff_sizes

    status = {
        "completed": False,
        "success": False,
        "total_pages": args.total_pages,
        "models_load_time": 0.0,
        "chunk_results": [],
        "pages_validated": [],
        "pages_failed": [],
        "pages_skipped": [],
        "total_duration": 0.0,
        "error": None,
    }

    total_start = time.time()

    try:
        # ── Phase 1: Load models (ONCE) ──────────────────────────
        model_start = time.time()
        logger.info("Loading Docling models...")

        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat
        from scripts.extraction.extractors.chunk_merge import merge_docling_documents

        pipeline_opts = PdfPipelineOptions()
        pipeline_opts.do_ocr = do_ocr
        pipeline_opts.do_table_structure = do_table
        pipeline_opts.images_scale = args.images_scale

        format_opts = {InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}

        if args.backend == "pypdfium2":
            try:
                from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
                format_opts[InputFormat.PDF] = PdfFormatOption(
                    pipeline_options=pipeline_opts,
                    backend=PyPdfiumDocumentBackend,
                )
                logger.info("Using pypdfium2 backend")
            except ImportError:
                logger.warning("pypdfium2 backend unavailable, using default")

        converter = DocumentConverter(format_options=format_opts)
        status["models_load_time"] = round(time.time() - model_start, 2)
        logger.info(f"Models loaded in {status['models_load_time']}s")

        # ── Phase 2: Process chunks sequentially ─────────────────
        merged_doc = None
        current_page = 1
        total_pages = args.total_pages
        all_validated = []
        all_failed = []

        while current_page <= total_pages:
            chunk_success = False

            for size in chunk_sizes_to_try:
                end_page = min(current_page + size - 1, total_pages)
                chunk_start = time.time()
                chunk_id = f"{current_page}-{end_page}"
                chunk_result = {
                    "start_page": current_page,
                    "end_page": end_page,
                    "chunk_size": size,
                    "success": False,
                    "pages_found": [],
                    "pages_missing": [],
                    "duration_seconds": 0.0,
                    "error": None,
                }

                try:
                    logger.info(f"Processing pages {chunk_id} (size={size})")
                    result = converter.convert(
                        str(args.pdf),
                        page_range=(current_page, end_page),
                    )
                    chunk_doc = result.document

                    # Validate: check page keys
                    page_keys = set()
                    if hasattr(chunk_doc, "pages") and isinstance(chunk_doc.pages, dict):
                        page_keys = {int(k) for k in chunk_doc.pages.keys()}

                    requested = set(range(current_page, end_page + 1))
                    found = sorted(page_keys & requested)
                    missing = sorted(requested - page_keys)

                    chunk_result["pages_found"] = found
                    chunk_result["pages_missing"] = missing
                    chunk_result["duration_seconds"] = round(time.time() - chunk_start, 2)

                    if missing:
                        chunk_result["error"] = f"Missing pages: {missing}"
                        logger.warning(f"Chunk {chunk_id}: missing pages {missing}, retrying smaller")
                        # Release failed chunk
                        del chunk_doc, result
                        gc.collect()
                        continue

                    # ── Merge into accumulated document ──
                    if merged_doc is None:
                        merged_doc = chunk_doc
                    else:
                        merged_doc = merge_docling_documents([merged_doc, chunk_doc])
                        del chunk_doc
                    del result
                    gc.collect()

                    chunk_result["success"] = True
                    all_validated.extend(found)
                    logger.info(
                        f"Chunk {chunk_id} OK ({chunk_result['duration_seconds']}s) — "
                        f"merged {len(all_validated)}/{total_pages} pages"
                    )
                    chunk_success = True
                    status["chunk_results"].append(chunk_result)

                    # Write incremental progress
                    status["pages_validated"] = sorted(all_validated)
                    write_status(args.status_output, status)
                    break

                except Exception as e:
                    chunk_result["duration_seconds"] = round(time.time() - chunk_start, 2)
                    chunk_result["error"] = str(e)
                    logger.warning(f"Chunk {chunk_id} FAILED (size={size}): {e}")
                    gc.collect()
                    continue

            if not chunk_success:
                # All adaptive sizes exhausted for this page
                failed_range = list(range(current_page,
                    min(current_page + chunk_sizes_to_try[0] - 1, total_pages) + 1))
                all_failed.extend(failed_range)
                status["chunk_results"].append(chunk_result)
                logger.error(f"All backoffs exhausted for page {current_page}. Marking failed.")
                current_page += 1
            else:
                current_page = end_page + 1

        # ── Phase 3: Write final merged JSON ─────────────────────
        if merged_doc is not None:
            logger.info("Writing final merged document...")
            merged_doc.save_as_json(args.output)
            status["success"] = True
        else:
            status["error"] = "No chunks succeeded"
            logger.error("No chunks succeeded. No output written.")

        status["completed"] = True
        status["pages_validated"] = sorted(set(all_validated))
        status["pages_failed"] = sorted(set(all_failed))
        status["total_duration"] = round(time.time() - total_start, 2)
        write_status(args.status_output, status)

        logger.info(
            f"Document worker finished: "
            f"{len(all_validated)} pages OK, {len(all_failed)} failed, "
            f"{status['total_duration']}s total "
            f"(models: {status['models_load_time']}s)"
        )
        sys.exit(0)

    except Exception as e:
        status["completed"] = False
        status["error"] = str(e)
        status["total_duration"] = round(time.time() - total_start, 2)
        write_status(args.status_output, status)
        logger.error(f"Document worker CRASHED: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
