#!/usr/bin/env python3
"""
Verify Page Numbering

Determines whether docling preserves absolute page numbering when processing in chunks.
Simulates merging to check for page collisions.
"""

import os
import argparse
import logging
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat

import pypdfium2 as pdfium

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Verify Docling page numbering across chunks")
    parser.add_argument("--pdf", type=str, required=True, help="Path to the PDF file")
    parser.add_argument("--chunk-size", type=int, default=5, help="Chunk size in pages")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        logger.error(f"File not found: {pdf_path}")
        return

    # Determine total pages
    pdf = pdfium.PdfDocument(str(pdf_path))
    total_pages = len(pdf)
    pdf.close()

    logger.info("=========================================================")
    logger.info(f"Page Numbering Verification")
    logger.info(f"PDF: {pdf_path.name}")
    logger.info(f"Total Pages: {total_pages}")
    logger.info(f"Chunk Size: {args.chunk_size}")
    logger.info("=========================================================\n")

    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_ocr = False
    pipeline_opts.do_table_structure = False

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)
        }
    )

    current_page = 1
    simulated_merged_pages = {}
    
    collisions_detected = 0
    total_chunks = 0
    
    report_content = [
        "# Docling Page Numbering & Collision Report",
        f"**File:** {pdf_path.name}",
        f"**Total Pages:** {total_pages}",
        f"**Chunk Size:** {args.chunk_size}",
        "",
        "## Chunk Execution Details",
    ]

    while current_page <= total_pages:
        end_page = min(current_page + args.chunk_size - 1, total_pages)
        logger.info(f"--- Chunk: {current_page} to {end_page} ---")
        
        try:
            res = converter.convert(str(pdf_path), page_range=(current_page, end_page))
            doc = res.document
            total_chunks += 1
            
            page_keys = list(doc.pages.keys())
            logger.info(f"doc.pages keys: {page_keys}")
            
            # Inspect random elements for provenance
            prov_page_nos = set()
            for item, level in doc.iterate_items():
                if hasattr(item, "prov") and item.prov:
                    for p in item.prov:
                        if hasattr(p, "page_no"):
                            prov_page_nos.add(p.page_no)
                            
            logger.info(f"Provenance page numbers found: {sorted(list(prov_page_nos))}")
            
            report_content.append(f"### Chunk {current_page}-{end_page}")
            report_content.append(f"- **doc.pages keys:** `{page_keys}`")
            report_content.append(f"- **Provenance `page_no`s:** `{sorted(list(prov_page_nos))}`")
            
            # Simulate Merge Collision
            for k in page_keys:
                if k in simulated_merged_pages:
                    logger.error(f"  [!] COLLISION DETECTED ON PAGE KEY: {k}")
                    collisions_detected += 1
            
            # Merge
            simulated_merged_pages.update(doc.pages)
            
        except Exception as e:
            logger.error(f"Failed chunk {current_page}-{end_page}: {e}")
            
        current_page = end_page + 1
        
    logger.info("\n=========================================================")
    logger.info("MERGE SIMULATION RESULTS")
    logger.info(f"Final merged page keys count: {len(simulated_merged_pages)}")
    logger.info(f"Expected page count: {total_pages}")
    
    report_content.append("")
    report_content.append("## Merge Simulation Results")
    report_content.append(f"- **Expected Page Count:** {total_pages}")
    report_content.append(f"- **Actual Merged Keys Count:** {len(simulated_merged_pages)}")
    report_content.append(f"- **Collisions Detected:** {collisions_detected}")
    report_content.append("")
    report_content.append("## Answers to Audit Questions")
    
    if collisions_detected > 0 or len(simulated_merged_pages) != total_pages:
        logger.error("VERDICT: PAGE COLLISION DETECTED.")
        logger.error("Docling re-indexes chunks starting from page 1.")
        
        report_content.append("1. **Does Docling preserve absolute page numbering?** NO. It resets or re-indexes chunk keys.")
        report_content.append("2. **Would merged.pages.update() silently overwrite pages?** YES. Subsequent chunks will overwrite keys 1, 2, 3...")
        report_content.append("3. **Is chunk_merge.py currently safe?** NO. It blindly updates `merged.pages` without offset shifting.")
        report_content.append("4. **Exact minimum patch required:**")
        report_content.append("```python\n# In chunk_merge.py, instead of:\n# merged.pages.update(deepcopy(doc.pages))\n")
        report_content.append("page_offset = len(merged.pages)\nfor k, page in doc.pages.items():\n    new_k = page_offset + k\n    page.page_no = new_k\n    merged.pages[new_k] = deepcopy(page)\n```")
        report_content.append("Note: Provenance references (`node.prov[i].page_no`) must also be shifted by `page_offset`.")
    else:
        logger.info("VERDICT: SAFE. NO COLLISIONS.")
        logger.info("Docling preserves absolute page numbers perfectly.")
        
        report_content.append("1. **Does Docling preserve absolute page numbering?** YES. Keys correspond exactly to absolute PDF pages.")
        report_content.append("2. **Would merged.pages.update() silently overwrite pages?** NO. Keys naturally append without intersection.")
        report_content.append("3. **Is chunk_merge.py currently safe?** YES. Native page management is collision-free.")
        report_content.append("4. **Exact minimum patch required:** N/A.")

    with open("page_numbering_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_content))
    logger.info("Report saved to page_numbering_report.md")

if __name__ == "__main__":
    main()
