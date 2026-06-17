#!/usr/bin/env python3
"""
Standalone Debugging Utility: Forensic Investigation of Page 30
Determines the exact root cause of std::bad_alloc occurring on specific pages.

Uses pypdfium2 to analyze native PDF objects, renders pages at various scales 
to measure memory bloat, and runs Docling strictly isolated on one page.
No QuantumLM production code is imported.
"""

import os
import gc
import csv
import sys
import time
import psutil
import argparse
import traceback
from pathlib import Path

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import pypdfium2 as pdfium
except ImportError:
    print("Error: pypdfium2 is required. (pip install pypdfium2)")
    sys.exit(1)

try:
    from rich.console import Console
    from rich.table import Table
    console = Console()
except ImportError:
    print("Error: rich is required for logging. (pip install rich)")
    sys.exit(1)

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat

def get_ram_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def get_vram_peak_mb() -> float:
    if HAS_TORCH and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0

def analyze_pdf_page_native(pdf_path: Path, page_num: int) -> dict:
    """Step 1: Use pypdfium2 to inspect the requested page native objects."""
    console.print(f"\n[bold cyan]Step 1: Native PDF Inspection (pypdfium2) - Page {page_num}[/bold cyan]")
    
    doc = pdfium.PdfDocument(str(pdf_path))
    page_idx = page_num - 1
    
    if page_idx < 0 or page_idx >= len(doc):
        console.print(f"[red]Page {page_num} out of range. PDF has {len(doc)} pages.[/red]")
        return {}
        
    page = doc[page_idx]
    
    width, height = page.get_size()
    rotation = page.get_rotation()
    
    total_objects = 0
    text_count = 0
    image_count = 0
    path_count = 0
    shade_count = 0
    form_count = 0
    
    try:
        for obj in page.get_objects():
            total_objects += 1
            if obj.type == pdfium.FPDF_PAGEOBJ_TEXT:
                text_count += 1
            elif obj.type == pdfium.FPDF_PAGEOBJ_IMAGE:
                image_count += 1
            elif obj.type == pdfium.FPDF_PAGEOBJ_PATH:
                path_count += 1
            elif obj.type == pdfium.FPDF_PAGEOBJ_SHADING:
                shade_count += 1
            elif obj.type == pdfium.FPDF_PAGEOBJ_FORM:
                form_count += 1
    except Exception as e:
        console.print(f"[red]Warning: Error traversing page objects: {e}[/red]")
        
    num_annotations = 0
    try:
        num_annotations = len(page.get_annotations())
    except AttributeError:
        pass
        
    # Estimated uncompressed memory footprint at 1.0 scale (width * height * 4 bytes per pixel)
    estimated_raster_mb = (width * height * 4) / (1024 * 1024)
    
    console.print(f"Dimensions: {width} x {height} (Rot: {rotation})")
    console.print(f"Total Objects: {total_objects}")
    console.print(f"  Images: {image_count}")
    console.print(f"  Paths (Vectors): {path_count}")
    console.print(f"  Text Objs: {text_count}")
    console.print(f"  Forms: {form_count}")
    console.print(f"  Shadings: {shade_count}")
    console.print(f"Annotations: {num_annotations}")
    console.print(f"Est. Rasterized Size (scale=1.0): {estimated_raster_mb:.2f} MB")
    
    doc.close()
    
    return {
        "width": width, "height": height, "rotation": rotation,
        "total_objects": total_objects, "images": image_count,
        "paths": path_count, "texts": text_count, "forms": form_count,
        "annotations": num_annotations, "est_raster_mb": estimated_raster_mb
    }

def render_page_at_scales(pdf_path: Path, page_num: int) -> list:
    """Step 2: Render the page at multiple scales."""
    console.print(f"\n[bold cyan]Step 2: Rendering Extrapolation - Page {page_num}[/bold cyan]")
    scales = [0.5, 1.0, 1.5, 2.0]
    results = []
    
    doc = pdfium.PdfDocument(str(pdf_path))
    page = doc[page_num - 1]
    
    for scale in scales:
        gc.collect()
        ram_before = get_ram_mb()
        start_time = time.time()
        
        try:
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil()
            
            # Save PNG
            img_path = f"page{page_num}_scale{scale}.png"
            if scale == 1.0:
                img_path = f"page{page_num}.png"
                pil_image.save(img_path)
            
            img_w, img_h = pil_image.size
            duration = time.time() - start_time
            ram_after = get_ram_mb()
            
            del pil_image
            del bitmap
            
            console.print(f"Scale {scale}: {img_w}x{img_h} | Time: {duration:.2f}s | RAM Inc: {ram_after - ram_before:.2f} MB | Success")
            
            results.append({
                "scale": scale,
                "success": True,
                "time": duration,
                "ram_increase": ram_after - ram_before,
                "img_w": img_w,
                "img_h": img_h
            })
            
        except Exception as e:
            duration = time.time() - start_time
            console.print(f"[red]Scale {scale} failed: {e}[/red]")
            results.append({
                "scale": scale,
                "success": False,
                "time": duration,
                "ram_increase": 0.0,
                "img_w": 0, "img_h": 0
            })
            
    doc.close()
    return results

def run_isolated_docling(pdf_path: Path, page_num: int) -> dict:
    """Steps 3-5: Run Docling on this single page and monitor GC/RAM."""
    console.print(f"\n[bold cyan]Step 3: Isolated Docling Execution - Page {page_num}[/bold cyan]")
    
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        
    start_ram = get_ram_mb()
    
    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_ocr = True # Enable OCR to test full pipeline stress
    
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)
        }
    )
    
    docling_success = False
    docling_exception = None
    docling_traceback = None
    
    start_time = time.time()
    result_doc = None
    
    try:
        res = converter.convert(str(pdf_path), page_range=(page_num, page_num))
        result_doc = res.document
        docling_success = True
        console.print("[green]Docling pipeline completed successfully.[/green]")
    except Exception as e:
        docling_success = False
        docling_exception = str(e)
        docling_traceback = traceback.format_exc()
        console.print(f"[bold red]Docling Pipeline Failed:[/bold red]")
        console.print(docling_traceback)
        
    duration = time.time() - start_time
    
    # Step 4: Immediately after Docling finishes
    console.print(f"\n[bold cyan]Step 4: Immediate Post-Execution Metrics[/bold cyan]")
    ram_after = get_ram_mb()
    vram_peak = get_vram_peak_mb()
    obj_count = len(gc.get_objects())
    gc_stats = gc.get_stats()
    
    console.print(f"RAM: {ram_after:.1f} MB (Delta: {ram_after - start_ram:+.1f} MB)")
    console.print(f"VRAM Peak: {vram_peak:.1f} MB")
    console.print(f"Python Objects: {obj_count}")
    
    # Step 5: Force Cleanup
    console.print(f"\n[bold cyan]Step 5: Force Cleanup[/bold cyan]")
    del converter
    if result_doc is not None:
        del result_doc
    
    gc.collect()
    
    if HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
    ram_cleaned = get_ram_mb()
    console.print(f"RAM After Cleanup: {ram_cleaned:.1f} MB")
    
    return {
        "docling_success": docling_success,
        "docling_exception": docling_exception,
        "time": duration,
        "ram_start": start_ram,
        "ram_after": ram_after,
        "ram_cleanup": ram_cleaned,
        "vram_peak": vram_peak,
        "obj_count": obj_count
    }

def run_forensic_experiment(pdf_path: Path, page_num: int) -> dict:
    native_stats = analyze_pdf_page_native(pdf_path, page_num)
    render_stats = render_page_at_scales(pdf_path, page_num)
    docling_stats = run_isolated_docling(pdf_path, page_num)
    
    return {
        "page": page_num,
        "native": native_stats,
        "render": render_stats,
        "docling": docling_stats
    }

def generate_reports(pdf_name: str, target_page: int, results: dict):
    # MD Report
    with open(f"page{target_page}_forensic_report.md", "w", encoding="utf-8") as f:
        f.write(f"# Forensic Investigation Report: Page {target_page}\n\n")
        f.write(f"**Target PDF:** `{pdf_name}`\n\n")
        
        f.write("## 1. Native Page Analysis (pypdfium2)\n")
        f.write("| Page | Width | Height | Total Objs | Texts | Images | Paths (Vectors) | Forms | Est. Raster (1.0) |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        
        for page in sorted(results.keys()):
            n = results[page]["native"]
            if not n: continue
            f.write(f"| {page} | {n['width']:.1f} | {n['height']:.1f} | {n['total_objects']} | {n['texts']} | {n['images']} | {n['paths']} | {n['forms']} | {n['est_raster_mb']:.2f} MB |\n")
            
        f.write("\n## 2. Rendering Extrapolation\n")
        f.write("| Page | Scale | Success | Dimensions | Time (s) | RAM Increase |\n")
        f.write("|---|---|---|---|---|---|\n")
        for page in sorted(results.keys()):
            for r in results[page]["render"]:
                f.write(f"| {page} | {r['scale']} | {r['success']} | {r['img_w']}x{r['img_h']} | {r['time']:.2f} | {r['ram_increase']:.2f} MB |\n")
                
        f.write("\n## 3. Isolated Docling Execution & Memory Tracking\n")
        f.write("| Page | Success | Time (s) | RAM Start | RAM Peak | RAM Cleanup | VRAM Peak | PyObjs Peak |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for page in sorted(results.keys()):
            d = results[page]["docling"]
            f.write(f"| {page} | {d['docling_success']} | {d['time']:.2f} | {d['ram_start']:.1f} | {d['ram_after']:.1f} | {d['ram_cleanup']:.1f} | {d['vram_peak']:.1f} | {d['obj_count']} |\n")
            
        f.write("\n## Final Analysis (To be filled using evidence)\n")
        f.write("1. **Does the target page actually contain hidden bitmap objects?**\n")
        f.write("   > (Check Image count in Native table)\n\n")
        f.write("2. **Does the target page contain abnormal vector graphics?**\n")
        f.write("   > (Check Path count in Native table)\n\n")
        f.write("3. **Is the target page larger than neighbouring pages?**\n")
        f.write("   > (Compare Dimensions/Est Raster size across pages)\n\n")
        f.write("4. **Does rendering the target page consume significantly more RAM?**\n")
        f.write("   > (Compare Rendering Extrapolation RAM increase across pages)\n\n")
        f.write("5. **Does std::bad_alloc happen before OCR?**\n")
        f.write("   > (If Docling traceback shows docling-parse exception before OCR starts)\n\n")
        f.write("6. **Does std::bad_alloc happen before layout?**\n")
        f.write("   > (If Docling traceback shows docling-parse exception before layout model loads)\n\n")
        f.write("7. **Is the failure inside pypdfium2?**\n")
        f.write("   > (If Step 2 rendering crashes, yes. If only Docling crashes, no)\n\n")
        f.write("8. **Is the failure inside docling-parse?**\n")
        f.write("   > (If traceback originates from docling.backend.docling_parse_backend)\n\n")
        f.write("9. **Is the failure deterministic?**\n")
        f.write("   > (If it reliably fails on isolated run without prior memory accumulation)\n\n")
        f.write("10. **Based only on collected evidence, what is the most likely root cause?**\n")
        f.write("   > \n")

    # CSV Report
    with open(f"page{target_page}_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Page", "MetricType", "Key", "Value"])
        for page in sorted(results.keys()):
            # Native
            for k, v in results[page]["native"].items():
                writer.writerow([page, "Native", k, v])
            # Render
            for r in results[page]["render"]:
                writer.writerow([page, f"Render_Scale_{r['scale']}", "Time", r["time"]])
                writer.writerow([page, f"Render_Scale_{r['scale']}", "RAM_Inc", r["ram_increase"]])
            # Docling
            for k, v in results[page]["docling"].items():
                if k not in ["docling_exception"]:
                    writer.writerow([page, "Docling", k, v])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, type=str, help="Path to PDF")
    parser.add_argument("--page", type=int, default=30, help="Target page to investigate")
    args = parser.parse_args()
    
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        console.print(f"[red]PDF not found.[/red]")
        return
        
    console.print(f"=========================================================")
    console.print(f"Forensic Investigation: Page {args.page}")
    console.print(f"=========================================================")
    
    pages_to_test = [args.page - 1, args.page, args.page + 1]
    
    all_results = {}
    
    for p in pages_to_test:
        if p < 1: continue
        all_results[p] = run_forensic_experiment(pdf_path, p)
        
    generate_reports(pdf_path.name, args.page, all_results)
    
    console.print(f"\n[bold green]Investigation Complete.[/bold green]")
    console.print(f"Generated page{args.page}_forensic_report.md and page{args.page}_metrics.csv")

if __name__ == "__main__":
    main()
