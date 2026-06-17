#!/usr/bin/env python3
"""
Standalone Experiment: Page Chunking for Docling Stability

Determines whether processing PDFs in 5-page chunks eliminates 
the native C++ memory accumulation problem (std::bad_alloc).
Uses strictly Docling 2.102.1 and standard libraries.
"""

import os
import gc
import csv
import time
import psutil
import argparse
from pathlib import Path

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import pypdfium2 as pdfium
except ImportError:
    print("Error: pypdfium2 is required. Please install it.")
    exit(1)

try:
    from rich.console import Console
    from rich.table import Table
    console = Console()
except ImportError:
    print("Error: rich is required for rich logging. Please install it.")
    exit(1)

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling_core.types.doc import DocItemLabel

def get_ram_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def get_vram_peak_mb() -> float:
    if HAS_TORCH and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0

def process_chunk(pdf_path: Path, start_page: int, end_page: int) -> dict:
    ram_before = get_ram_mb()
    
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        
    vram_before = get_vram_peak_mb()
    start_time = time.time()
    
    console.print(f"\n[bold cyan]Processing Chunk: Pages {start_page} to {end_page}[/bold cyan]")
    console.print(f"RAM Before: {ram_before:.1f} MB")
    
    # 1. Create a completely fresh DocumentConverter
    pipeline_options = PdfPipelineOptions()
    # We do NOT enable OCR to keep it standard for born-digital docs
    pipeline_options.do_ocr = False
    
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    
    doc = None
    result = None
    success = False
    num_pages_extracted = 0
    counts = {
        "sections": 0, "paragraphs": 0, "pictures": 0, "tables": 0, "formulas": 0
    }
    
    try:
        # 2. Process ONLY that page range
        result = converter.convert(str(pdf_path), page_range=(start_page, end_page))
        doc = result.document
        success = True
        
        # 3. Record structure counts
        num_pages_extracted = len(doc.pages) if hasattr(doc, 'pages') else 0
        for item, _ in doc.iterate_items():
            label = item.label
            if label in (DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.LIST_ITEM, DocItemLabel.CODE):
                counts["paragraphs"] += 1
            elif label in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE):
                counts["sections"] += 1
            elif label == DocItemLabel.PICTURE:
                counts["pictures"] += 1
            elif label == DocItemLabel.TABLE:
                counts["tables"] += 1
            elif label == DocItemLabel.FORMULA:
                counts["formulas"] += 1
                
    except Exception as e:
        console.print(f"[bold red]Docling failed on pages {start_page}-{end_page}: {e}[/bold red]")
        success = False
        
    duration = time.time() - start_time
    ram_after = get_ram_mb()
    vram_peak = get_vram_peak_mb()
    
    console.print(f"RAM After Processing: {ram_after:.1f} MB")
    console.print(f"Peak VRAM: {vram_peak:.1f} MB")
    
    # 4. Force Cleanup
    del converter
    if doc is not None:
        del doc
    if result is not None:
        del result
        
    gc.collect()
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
    # 5. Record RAM after cleanup
    ram_after_cleanup = get_ram_mb()
    console.print(f"RAM After Cleanup: {ram_after_cleanup:.1f} MB")
    console.print(f"Execution Time: {duration:.1f}s")
    
    return {
        "page_range": f"{start_page}-{end_page}",
        "success": success,
        "ram_before": ram_before,
        "ram_after": ram_after,
        "ram_after_cleanup": ram_after_cleanup,
        "vram_peak": vram_peak,
        "time": duration,
        "sections": counts["sections"],
        "paragraphs": counts["paragraphs"],
        "pictures": counts["pictures"],
        "tables": counts["tables"],
        "formulas": counts["formulas"],
        "pages_extracted": num_pages_extracted
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, type=str, help="Path to the PDF file")
    parser.add_argument("--chunk-size", type=int, default=5, help="Number of pages per chunk")
    args = parser.parse_args()
    
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        console.print(f"[red]PDF not found: {pdf_path}[/red]")
        return
        
    # Get total pages
    try:
        pdf = pdfium.PdfDocument(str(pdf_path))
        total_pages = len(pdf)
        pdf.close()
    except Exception as e:
        console.print(f"[red]Failed to read PDF page count: {e}[/red]")
        return
        
    console.print(f"[bold green]Starting Chunking Experiment[/bold green]")
    console.print(f"Target PDF: {pdf_path.name}")
    console.print(f"Total Pages: {total_pages}")
    console.print(f"Chunk Size: {args.chunk_size}\n")
    
    results = []
    chunk_idx = 1
    
    for start_page in range(1, total_pages + 1, args.chunk_size):
        end_page = min(start_page + args.chunk_size - 1, total_pages)
        res = process_chunk(pdf_path, start_page, end_page)
        res["chunk_index"] = chunk_idx
        results.append(res)
        chunk_idx += 1
        
    # Generate CSV
    csv_file = Path("chunk_report.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Chunk", "Page Range", "Success", "RAM Before (MB)", "RAM After (MB)", 
            "RAM After Cleanup (MB)", "Peak VRAM (MB)", "Time (s)", 
            "Sections", "Paragraphs", "Pictures", "Tables", "Formulas", "Pages Extracted"
        ])
        for r in results:
            writer.writerow([
                r["chunk_index"], r["page_range"], r["success"], 
                round(r["ram_before"], 1), round(r["ram_after"], 1), 
                round(r["ram_after_cleanup"], 1), round(r["vram_peak"], 1), 
                round(r["time"], 1), r["sections"], r["paragraphs"], 
                r["pictures"], r["tables"], r["formulas"], r["pages_extracted"]
            ])
            
    # Generate MD Report
    md_file = Path("chunk_report.md")
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# Page Chunking Experiment Report\n\n")
        f.write(f"**Target PDF:** `{pdf_path.name}`\n")
        f.write(f"**Total Pages:** {total_pages}\n")
        f.write(f"**Chunk Size:** {args.chunk_size}\n\n")
        
        f.write("| Chunk | Page Range | Success | RAM Before | RAM After | RAM Cleanup | Peak VRAM | Time | Sections | Paragraphs | Pictures | Tables | Formulas |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        
        for r in results:
            f.write(f"| {r['chunk_index']} | {r['page_range']} | {r['success']} "
                    f"| {r['ram_before']:.1f} MB | {r['ram_after']:.1f} MB | {r['ram_after_cleanup']:.1f} MB "
                    f"| {r['vram_peak']:.1f} MB | {r['time']:.1f}s | {r['sections']} | {r['paragraphs']} "
                    f"| {r['pictures']} | {r['tables']} | {r['formulas']} |\n")
                    
        # Final Analysis Questionnaire
        f.write("\n## Final Analysis\n\n")
        f.write("1. **Did chunking eliminate `std::bad_alloc`?**\n")
        f.write(f"   > {'Yes' if all(r['success'] for r in results) else 'No'}\n\n")
        
        baseline_diff = results[-1]['ram_after_cleanup'] - results[0]['ram_before'] if results else 0
        f.write("2. **Did RAM return to baseline after each chunk?**\n")
        f.write(f"   > Net leak over full file: {baseline_diff:.1f} MB\n\n")
        
        f.write("3. **Did VRAM return to baseline after each chunk?**\n")
        f.write("   > (Review Peak VRAM column to ensure it does not climb indefinitely)\n\n")
        
        f.write("4. **Were any pages skipped?**\n")
        skipped = sum((r['pages_extracted'] < (int(r['page_range'].split('-')[1]) - int(r['page_range'].split('-')[0]) + 1)) and (r['pages_extracted'] < total_pages) for r in results)
        f.write(f"   > {'Yes' if skipped > 0 else 'No'}\n\n")
        
        f.write("5. **Did formulas disappear?**\n")
        f.write(f"   > Total formulas extracted across chunks: {sum(r['formulas'] for r in results)}\n\n")
        
        f.write("6. **Did tables disappear?**\n")
        f.write(f"   > Total tables extracted across chunks: {sum(r['tables'] for r in results)}\n\n")
        
        f.write("7. **Can this strategy safely process a 1000-page textbook?**\n")
        f.write("   > (If 'Net leak' is low and success is True for all chunks, Yes)\n\n")
        
        f.write("8. **Is chunked extraction suitable as the production strategy for QuantumLM?**\n")
        f.write("   > (If tables and formulas do not drop to zero and cross-page references aren't broken, Yes)\n\n")
        
    console.print(f"\n[bold green]Experiment Complete![/bold green]")
    console.print(f"Report saved to [bold]chunk_report.csv[/bold] and [bold]chunk_report.md[/bold]")
    
    # Print rich table summary
    table = Table(title="Chunk Results")
    table.add_column("Chunk", style="cyan")
    table.add_column("Success", style="green")
    table.add_column("RAM Cleanup", style="magenta")
    table.add_column("Peak VRAM", style="yellow")
    table.add_column("Time", justify="right")
    
    for r in results:
        table.add_row(
            r["page_range"],
            str(r["success"]),
            f"{r['ram_after_cleanup']:.1f} MB",
            f"{r['vram_peak']:.1f} MB",
            f"{r['time']:.1f}s"
        )
    console.print(table)

if __name__ == "__main__":
    main()
