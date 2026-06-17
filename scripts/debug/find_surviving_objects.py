#!/usr/bin/env python3
"""
Find Surviving Objects (Forensic Memory Tracker)

A surgical memory investigation script that parses a PDF in chunks and
meticulously tracks Python object instances across the GC lifecycle to pinpoint 
which class is leaking instances (and holding VRAM) across DocumentConverter boundaries.
"""

import os
import gc
import sys
import time
import psutil
import argparse
import logging
from pathlib import Path
from collections import defaultdict

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat

import pypdfium2 as pdfium

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Dynamically target class names to avoid any nested import failure
TARGET_CLASS_NAMES = {
    "DocumentConverter",
    "StandardPdfPipeline",
    "BasePipeline",
    "RapidOcrModel",
    "EasyOcrModel",
    "LayoutModel",
    "TableStructureModel",
    "CodeFormulaModel",
    "DoclingParseDocumentBackend",
    "PyPdfiumDocumentBackend",
    "ThreadPoolExecutor",
    "Future",
    "Lock",
    "Queue"
}

def get_ram_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def get_vram_mb():
    if HAS_TORCH and torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0

def gather_objects():
    """Iterates through all GC objects and groups them by target class name or feature."""
    counts = defaultdict(int)
    ids_by_class = defaultdict(set)
    nn_module_count = 0
    cuda_tensors = 0
    
    for obj in gc.get_objects():
        try:
            cls_name = obj.__class__.__name__
            
            # General Tracking
            if cls_name in TARGET_CLASS_NAMES:
                counts[cls_name] += 1
                ids_by_class[cls_name].add(id(obj))
                
            # PyTorch Module Tracking
            if HAS_TORCH and isinstance(obj, torch.nn.Module):
                nn_module_count += 1
                counts["torch.nn.Module"] += 1
                ids_by_class["torch.nn.Module"].add(id(obj))
                
            # Direct CUDA Tensor Tracking
            if HAS_TORCH and isinstance(obj, torch.Tensor) and obj.is_cuda:
                cuda_tensors += 1
                
        except ReferenceError:
            pass
        except Exception:
            pass
            
    counts["CUDA_Tensors"] = cuda_tensors
    return dict(counts), dict(ids_by_class)

def format_referrer(ref):
    try:
        if isinstance(ref, dict): return "dict"
        if isinstance(ref, list): return "list"
        if isinstance(ref, tuple): return "tuple"
        if hasattr(ref, "__class__"): return f"Instance of {ref.__class__.__name__}"
        return str(type(ref))
    except Exception:
        return "Unknown"

def main():
    parser = argparse.ArgumentParser(description="Find Surviving Objects")
    parser.add_argument("--pdf", type=str, required=True, help="Path to PDF")
    parser.add_argument("--chunk-size", type=int, default=5, help="Chunk Size")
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
        logger.error(f"Failed to read total pages: {e}")
        sys.exit(1)

    logger.info("=========================================================")
    logger.info("FIND SURVIVING OBJECTS - FORENSIC TRACKER")
    logger.info("=========================================================\n")

    current_page = 1
    chunk_index = 1
    
    # Store history for analysis
    history_counts = []
    history_ids = []
    
    report_lines = [
        "# Surviving Objects Forensic Report",
        f"**Target PDF:** `{pdf_path.name}`",
        f"**Chunk Size:** `{args.chunk_size}` pages",
        "",
        "## Chunk-by-Chunk Evolution",
        "| Chunk | RAM (MB) | VRAM (MB) | Live Objects | Converter | Pipeline | LayoutModel | TableModel | RapidOCR | nn.Module | CUDA Tensors |",
        "|---|---|---|---|---|---|---|---|---|---|---|"
    ]

    while current_page <= total_pages:
        end_page = min(current_page + args.chunk_size - 1, total_pages)
        logger.info(f"--- Chunk {chunk_index}: Pages {current_page}-{end_page} ---")
        
        # 1. Initialize and execute
        pipeline_opts = PdfPipelineOptions()
        converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
        )
        
        try:
            res = converter.convert(str(pdf_path), page_range=(current_page, end_page))
            doc = res.document
        except Exception as e:
            logger.error(f"Chunk failed: {e}")
            
        # 2. Obliterate all local references
        del pipeline_opts
        del converter
        if 'res' in locals(): del res
        if 'doc' in locals(): del doc
        
        # 3. Force GC
        gc.collect()
        gc.collect() # Double collect for cyclic links
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        # 4. Gather Metrics
        ram = get_ram_mb()
        vram = get_vram_mb()
        live_obj_count = len(gc.get_objects())
        counts, ids_by_class = gather_objects()
        
        history_counts.append(counts)
        history_ids.append(ids_by_class)
        
        # 5. Delta Analysis (New vs Deleted IDs)
        if chunk_index > 1:
            prev_ids = history_ids[-2]
            for cls_name in ["DocumentConverter", "StandardPdfPipeline", "LayoutModel"]:
                old_set = prev_ids.get(cls_name, set())
                new_set = ids_by_class.get(cls_name, set())
                new_ids = new_set - old_set
                del_ids = old_set - new_set
                if new_ids or del_ids:
                    logger.debug(f"  {cls_name} -> New: {len(new_ids)}, Deleted: {len(del_ids)}")
                    
        # Add to report table
        conv_c = counts.get("DocumentConverter", 0)
        pipe_c = counts.get("StandardPdfPipeline", 0)
        lay_c = counts.get("LayoutModel", 0)
        tab_c = counts.get("TableStructureModel", 0)
        ocr_c = counts.get("RapidOcrModel", 0)
        nn_c = counts.get("torch.nn.Module", 0)
        cuda_c = counts.get("CUDA_Tensors", 0)
        
        report_lines.append(
            f"| Chunk {chunk_index} | {ram:.1f} | {vram:.1f} | {live_obj_count} | {conv_c} | {pipe_c} | {lay_c} | {tab_c} | {ocr_c} | {nn_c} | {cuda_c} |"
        )
        
        logger.info(f"RAM: {ram:.1f}MB | VRAM: {vram:.1f}MB | Tensors: {cuda_c}")
        
        current_page = end_page + 1
        chunk_index += 1

    # --- FINAL ANALYSIS ---
    logger.info("\nAnalyzing Accumulation Trends...")
    report_lines.extend([
        "",
        "## Object Accumulation Analysis",
        "Determines which single class is responsible for the leaking memory by tracking instance counts across chunks."
    ])
    
    for cls_name in set().union(*[c.keys() for c in history_counts]):
        if cls_name == "CUDA_Tensors":
            continue
            
        trend = [c.get(cls_name, 0) for c in history_counts]
        is_leaking = all(trend[i] <= trend[i+1] for i in range(len(trend)-1)) and trend[-1] > trend[0]
        is_stable = all(trend[i] == trend[0] for i in range(len(trend)))
        
        if is_leaking:
            status = "❌ Leak Candidate"
            
            # Find referrers for the surviving objects of the final chunk
            final_ids = history_ids[-1].get(cls_name, set())
            ref_info = []
            
            for obj in gc.get_objects():
                if id(obj) in final_ids:
                    referrers = gc.get_referrers(obj)
                    formatted_refs = [format_referrer(r) for r in referrers]
                    ref_info.append(f"- **ID: {id(obj)}** -> Held by: `{formatted_refs[:4]}`")
                    break # Just trace one instance to prevent massive output
                    
            report_lines.extend([
                f"### {cls_name}",
                f"**Trend:** `{' -> '.join(map(str, trend))}`",
                f"**Status:** {status}",
                "**Reference Chain Proof:**",
                "\n".join(ref_info) if ref_info else "- Reference traversal failed."
            ])
            logger.warning(f"LEAK CANDIDATE FOUND: {cls_name} (Trend: {trend})")
            
        elif is_stable and trend[0] > 0:
            status = "✅ Stable (Singleton / Cached)"
            report_lines.extend([
                f"### {cls_name}",
                f"**Trend:** `{' -> '.join(map(str, trend))}`",
                f"**Status:** {status}"
            ])
            
    with open("surviving_objects_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    logger.info("\nInvestigation complete. View results in surviving_objects_report.md.")

if __name__ == "__main__":
    main()
