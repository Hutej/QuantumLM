#!/usr/bin/env python3
"""
QuantumLM Subprocess Chunk Worker — Production v3

Invoked as a SEPARATE PYTHON PROCESS for each page-range chunk.
Constructs a fresh DocumentConverter, processes pages, serializes to JSON, exits.

OS reclaims ALL native memory, CUDA contexts, and torch leaks on exit.

This script is NEVER imported. Only invoked via subprocess by
SubprocessDoclingExtractor.

Accepts --backend flag for recovery strategies that switch backends.

Environment variables for offline model paths are set by the parent process.
"""

import os
import sys
import json
import argparse
import logging
import time
import traceback

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ChunkWorker")


def main():
    parser = argparse.ArgumentParser(description="Docling Subprocess Chunk Worker")
    parser.add_argument("--pdf", type=str, required=True)
    parser.add_argument("--start-page", type=int, required=True)
    parser.add_argument("--end-page", type=int, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--do-ocr", type=str, default="false")
    parser.add_argument("--do-table-structure", type=str, default="true")
    parser.add_argument("--images-scale", type=float, default=1.0)
    parser.add_argument("--backend", type=str, default="docling_parse",
                        choices=["docling_parse", "pypdfium2"],
                        help="PDF parsing backend")
    args = parser.parse_args()

    do_ocr = args.do_ocr.lower() == "true"
    do_table = args.do_table_structure.lower() == "true"

    # Log environment for diagnostics
    hf_home = os.environ.get("HF_HOME", "NOT SET")
    docling_art = os.environ.get("DOCLING_ARTIFACTS_PATH", "NOT SET")
    hf_offline = os.environ.get("HF_HUB_OFFLINE", "NOT SET")
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "all")

    logger.info(
        f"Worker started: pages {args.start_page}-{args.end_page} | "
        f"backend={args.backend} | OCR={do_ocr} | Tables={do_table} | "
        f"Scale={args.images_scale} | CUDA={cuda_visible} | "
        f"HF_HOME={hf_home} | OFFLINE={hf_offline}"
    )

    start_time = time.time()

    try:
        # Import Docling ONLY inside this subprocess
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat

        pipeline_opts = PdfPipelineOptions()
        pipeline_opts.do_ocr = do_ocr
        pipeline_opts.do_table_structure = do_table
        pipeline_opts.images_scale = args.images_scale

        format_opts = {
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)
        }

        # Backend selection for recovery strategies
        if args.backend == "pypdfium2":
            try:
                from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
                format_opts[InputFormat.PDF] = PdfFormatOption(
                    pipeline_options=pipeline_opts,
                    backend=PyPdfiumDocumentBackend,
                )
                logger.info("Using pypdfium2 backend (recovery mode)")
            except ImportError:
                logger.warning("pypdfium2 backend not available, using default")

        converter = DocumentConverter(format_options=format_opts)

        result = converter.convert(
            str(args.pdf),
            page_range=(args.start_page, args.end_page)
        )

        doc = result.document

        # Write extracted pages info for validation
        page_keys = []
        if hasattr(doc, 'pages') and isinstance(doc.pages, dict):
            page_keys = sorted([int(k) for k in doc.pages.keys()])

        # Serialize
        doc.save_as_json(args.output)

        duration = time.time() - start_time
        logger.info(
            f"Worker completed: pages {args.start_page}-{args.end_page} | "
            f"extracted_pages={page_keys} | Time={duration:.1f}s"
        )

        # Write status file
        status_path = args.output + ".status"
        with open(status_path, "w") as f:
            json.dump({
                "success": True,
                "start_page": args.start_page,
                "end_page": args.end_page,
                "extracted_pages": page_keys,
                "duration_seconds": round(duration, 2),
                "backend": args.backend,
                "output_file": args.output,
            }, f)

        sys.exit(0)

    except Exception as e:
        duration = time.time() - start_time
        tb = traceback.format_exc()
        logger.error(
            f"Worker FAILED: pages {args.start_page}-{args.end_page} | "
            f"Error={e} | Time={duration:.1f}s"
        )
        logger.error(tb)

        status_path = args.output + ".status"
        with open(status_path, "w") as f:
            json.dump({
                "success": False,
                "start_page": args.start_page,
                "end_page": args.end_page,
                "duration_seconds": round(duration, 2),
                "backend": args.backend,
                "error": str(e),
                "traceback": tb[-1000:],
            }, f)

        sys.exit(1)


if __name__ == "__main__":
    main()
