#!/usr/bin/env python3
"""
Investigate Memory Leak

Processes a PDF in chunks and meticulously tracks Python garbage collection,
tracemalloc snapshots, and native object counts to identify exactly which 
Docling objects are surviving cleanup and leaking system RAM.
"""

import os
import gc
import sys
import psutil
import argparse
import tracemalloc
import logging
from pathlib import Path

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import pypdfium2 as pdfium
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling.backend.docling_parse_backend import DoclingParseDocumentBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.document import ConversionResult
from docling_core.types.doc.document import DoclingDocument
from docling.models.stages.layout.layout_model import LayoutModel
from docling.models.stages.table_structure.table_structure_model import TableStructureModel

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def get_ram():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def get_vram():
    if HAS_TORCH and torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0

def get_target_classes():
    classes = [
        DocumentConverter,
        StandardPdfPipeline,
        DoclingParseDocumentBackend,
        PyPdfiumDocumentBackend,
        ConversionResult,
        DoclingDocument,
        LayoutModel,
        TableStructureModel
    ]
    try:
        from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel
        classes.append(RapidOcrModel)
    except ImportError: pass
    try:
        from docling.models.stages.ocr.tesseract_ocr_model import TesseractOcrModel
        classes.append(TesseractOcrModel)
    except ImportError: pass
    try:
        from docling.models.stages.ocr.easyocr_model import EasyOcrModel
        classes.append(EasyOcrModel)
    except ImportError: pass
    try:
        from docling.models.stages.code_formula.code_formula_model import CodeFormulaModel
        classes.append(CodeFormulaModel)
    except ImportError: pass
    
    return classes

def format_referrer(ref):
    try:
        if isinstance(ref, dict):
            return "dict"
        if isinstance(ref, list):
            return "list"
        if isinstance(ref, tuple):
            return "tuple"
        if hasattr(ref, "__class__"):
            return f"Instance of {ref.__class__.__name__}"
        return str(type(ref))
    except Exception:
        return "Unknown"

def main():
    parser = argparse.ArgumentParser(description="Investigate memory leaks in Docling")
    parser.add_argument("--pdf", type=str, required=True, help="Path to PDF")
    parser.add_argument("--chunk-size", type=int, default=5, help="Chunk size")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        logger.error("PDF not found.")
        sys.exit(1)

    try:
        pdf = pdfium.PdfDocument(str(pdf_path))
        total_pages = len(pdf)
        pdf.close()
    except Exception as e:
        logger.error(f"Failed to read PDF: {e}")
        sys.exit(1)

    logger.info("=========================================================")
    logger.info("MEMORY LEAK INVESTIGATOR")
    logger.info(f"Target: {pdf_path.name}")
    logger.info(f"Total Pages: {total_pages} | Chunk Size: {args.chunk_size}")
    logger.info("=========================================================\n")

    tracemalloc.start()
    snapshots = []
    
    report_lines = [
        "# Docling Memory Leak Investigation Report",
        f"**File:** {pdf_path.name}",
        f"**Total Pages:** {total_pages}",
        f"**Chunk Size:** {args.chunk_size}",
        "",
        "## Chunk Metrics",
        "| Chunk | RAM Before (MB) | RAM After (MB) | RAM Cleanup (MB) | VRAM Peak (MB) | Live Objects |",
        "|---|---|---|---|---|---|"
    ]

    current_page = 1
    chunk_index = 1
    
    surviving_instances_report = []

    while current_page <= total_pages:
        end_page = min(current_page + args.chunk_size - 1, total_pages)
        logger.info(f"--- Processing Chunk {chunk_index}: Pages {current_page}-{end_page} ---")
        
        # 1. Print RAM/VRAM before chunk
        ram_before = get_ram()
        vram_before = get_vram()
        logger.info(f"RAM Before: {ram_before:.2f} MB | VRAM Before: {vram_before:.2f} MB")
        
        # 2. Conversion
        pipeline_opts = PdfPipelineOptions()
        converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
        )
        
        try:
            res = converter.convert(str(pdf_path), page_range=(current_page, end_page))
            doc = res.document
        except Exception as e:
            logger.error(f"Chunk failed: {e}")
            res = None
            doc = None
            
        # 3. Print RAM/VRAM after conversion
        ram_after = get_ram()
        vram_after = get_vram()
        logger.info(f"RAM After Conversion: {ram_after:.2f} MB | VRAM After: {vram_after:.2f} MB")
        
        # 4. Explicit Object Deletion
        del pipeline_opts
        del doc
        del res
        del converter
        
        # 5. Cleanup
        gc.collect()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        # 6. Post Cleanup Metrics
        ram_cleanup = get_ram()
        vram_cleanup = get_vram()
        live_objects = len(gc.get_objects())
        logger.info(f"RAM After Cleanup: {ram_cleanup:.2f} MB | VRAM After Cleanup: {vram_cleanup:.2f} MB")
        logger.info(f"Total Live GC Objects: {live_objects}")
        
        report_lines.append(f"| {current_page}-{end_page} | {ram_before:.2f} | {ram_after:.2f} | {ram_cleanup:.2f} | {vram_after:.2f} | {live_objects} |")
        
        # 7. Tracemalloc Snapshot
        snapshots.append(tracemalloc.take_snapshot())
        
        # 8. Check Surviving Target Objects
        target_classes = get_target_classes()
        survivors = {cls.__name__: [] for cls in target_classes}
        
        for obj in gc.get_objects():
            for cls in target_classes:
                if isinstance(obj, cls):
                    survivors[cls.__name__].append(obj)
                    
        # Log Survivors
        chunk_survivors = []
        for cls_name, instances in survivors.items():
            if instances:
                logger.warning(f"  [!] {cls_name} SURVIVORS: {len(instances)}")
                for obj in instances:
                    referrers = gc.get_referrers(obj)
                    formatted_refs = [format_referrer(r) for r in referrers]
                    logger.warning(f"      ID: {id(obj)} | Referrers: {formatted_refs[:3]}...")
                    chunk_survivors.append(f"- **{cls_name}** (ID: {id(obj)}) - Referrers: `{formatted_refs[:3]}`")
        
        if chunk_survivors:
            surviving_instances_report.append(f"### Chunk {chunk_index} ({current_page}-{end_page})")
            surviving_instances_report.extend(chunk_survivors)
            surviving_instances_report.append("")

        current_page = end_page + 1
        chunk_index += 1

    report_lines.append("")
    report_lines.append("## Surviving Objects & Reference Chains")
    if surviving_instances_report:
        report_lines.extend(surviving_instances_report)
    else:
        report_lines.append("No targeted Docling objects survived explicit deletion and GC.")
        
    report_lines.append("")
    report_lines.append("## Tracemalloc Memory Evolution")
    if len(snapshots) >= 2:
        top_stats = snapshots[-1].compare_to(snapshots[0], 'lineno')
        report_lines.append("Top 10 memory allocations between Chunk 1 and Final Chunk:")
        for stat in top_stats[:10]:
            report_lines.append(f"- `{stat}`")
    
    with open("memory_leak_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    logger.info("Investigation complete. Memory analysis saved to memory_leak_report.md.")

if __name__ == "__main__":
    main()
