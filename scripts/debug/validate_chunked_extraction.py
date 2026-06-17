#!/usr/bin/env python3
"""
Validate Chunked Extraction (Chunk-to-Chunk Comparison)

Validates the semantic consistency of ChunkedDoclingExtractor by comparing 
extractions performed with different chunk sizes.
Chunk size 1 is considered the absolute ground truth.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import itertools

# Setup path so we can import from scripts
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from docling_core.types.doc.labels import DocItemLabel
from scripts.extraction.extractors.chunked_docling_extractor import ChunkedDoclingExtractor

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def extract_chunked(pdf_path: Path, chunk_size: int):
    logger.info(f"Executing Extraction: Chunk Size = {chunk_size}...")
    
    # Mock config matching extraction.yaml
    config = {
        "paths": {"reports_dir": "quantum_corpus/processed/reports"},
        "docling": {
            "do_ocr": False,
            "do_table_structure": True,
            "chunking": {
                "initial_chunk_size": chunk_size,
                "adaptive_backoff": [], # Disable backoff for strict testing
                "converter_lifecycle": "recreate_per_chunk",
                "retry_failed_chunks": False,
                "checkpoint_interval": 1,
                "memory_cleanup": True
            }
        }
    }
    
    extractor = ChunkedDoclingExtractor(config)
    res = extractor.extract(pdf_path, {})
    if not res or not res.success:
        raise RuntimeError(f"Extraction failed for chunk size {chunk_size}")
    return res.data

def gather_semantics(doc):
    """Gathers all semantic counts and structural metadata."""
    stats = {
        "page_count": len(doc.pages) if hasattr(doc, "pages") else 0,
        "section_count": 0,
        "subsection_count": 0,
        "paragraph_count": 0,
        "figure_count": len(doc.pictures) if hasattr(doc, "pictures") else 0,
        "caption_count": 0,
        "equation_count": 0,
        "table_count": len(doc.tables) if hasattr(doc, "tables") else 0,
        "list_count": 0,
        "code_block_count": 0,
        "reference_count": 0,
        "duplicate_ids": 0,
        "missing_ids": 0,
        "orphan_nodes": 0,
        "max_hierarchy_depth": 0,
        "reading_order_items": 0,
        "total_bbox_area": 0.0,
        "linked_captions": 0
    }
    
    seen_ids = set()
    reachable_refs = set()
    
    for item, level in doc.iterate_items():
        stats["reading_order_items"] += 1
        stats["max_hierarchy_depth"] = max(stats["max_hierarchy_depth"], level)
        
        if hasattr(item, "self_ref"):
            if item.self_ref in seen_ids:
                stats["duplicate_ids"] += 1
            seen_ids.add(item.self_ref)
            reachable_refs.add(item.self_ref)
            
        if hasattr(item, "prov") and item.prov:
            for p in item.prov:
                if hasattr(p, "bbox") and p.bbox:
                    # Some coordinate systems might vary slightly across chunks if scaling differs,
                    # but typically bounding boxes are absolute PDF coordinates.
                    stats["total_bbox_area"] += (p.bbox.r - p.bbox.l) * (p.bbox.b - p.bbox.t)
                    
        label = getattr(item, "label", None)
        if label == DocItemLabel.SECTION_HEADER:
            if level <= 2:
                stats["section_count"] += 1
            else:
                stats["subsection_count"] += 1
        elif label == DocItemLabel.PARAGRAPH:
            stats["paragraph_count"] += 1
        elif label == DocItemLabel.CAPTION:
            stats["caption_count"] += 1
        elif label == DocItemLabel.FORMULA:
            stats["equation_count"] += 1
        elif label == DocItemLabel.LIST_ITEM:
            stats["list_count"] += 1
        elif label == DocItemLabel.CODE:
            stats["code_block_count"] += 1
        elif label == DocItemLabel.REFERENCE:
            stats["reference_count"] += 1
            
        if hasattr(item, "captions") and item.captions:
            stats["linked_captions"] += len(item.captions)

    # Missing IDs / Orphans
    all_items = (getattr(doc, "texts", []) + 
                 getattr(doc, "pictures", []) + 
                 getattr(doc, "tables", []) + 
                 getattr(doc, "key_value_items", []) + 
                 getattr(doc, "form_items", []) + 
                 getattr(doc, "groups", []))
    all_refs = {item.self_ref for item in all_items if hasattr(item, "self_ref")}
    
    stats["orphan_nodes"] = len(all_refs - reachable_refs)
    stats["missing_ids"] = len(reachable_refs - all_refs)
    
    return stats

def compare_semantics(stats_a, stats_b, name_a, name_b):
    results = []
    total_metrics = len(stats_a)
    passed_metrics = 0
    
    mismatches = []
    
    for key in stats_a.keys():
        val_a = stats_a[key]
        val_b = stats_b[key]
        
        # Bbox area can float diverge due to tiny precision rounding
        if key == "total_bbox_area":
            match = abs(val_a - val_b) < 1.0
        else:
            match = (val_a == val_b)
            
        if match:
            passed_metrics += 1
            results.append(f"| {key.replace('_', ' ').title()} | {val_a} | {val_b} | ✅ PASS |")
        else:
            results.append(f"| {key.replace('_', ' ').title()} | {val_a} | {val_b} | ❌ FAIL |")
            mismatches.append({
                "metric": key,
                "expected": val_a,
                "actual": val_b,
                "reason": f"Chunk boundary disruption between {name_a} and {name_b}."
            })
            
    score = int((passed_metrics / total_metrics) * 100)
    return results, mismatches, score

def generate_report(pdf_name, comparisons):
    lines = [
        "# Chunked Extraction Semantic Validation Report",
        f"**Target PDF:** `{pdf_name}`",
        "",
        "> **Note:** Chunk Size = 1 is utilized as the absolute Ground Truth baseline.",
        ""
    ]
    
    for comp in comparisons:
        name_a, name_b = comp["names"]
        lines.extend([
            f"## Comparison: {name_a} vs {name_b}",
            f"**Semantic Preservation Score: {comp['score']} / 100**",
            "",
            "### Metrics",
            f"| Metric | Expected ({name_a}) | Actual ({name_b}) | Status |",
            "|---|---|---|---|"
        ])
        lines.extend(comp["results"])
        lines.append("")
        
        if comp["mismatches"]:
            lines.append("### ❌ Mismatch Analysis")
            for m in comp["mismatches"]:
                lines.append(f"#### {m['metric'].replace('_', ' ').title()}")
                lines.append(f"- **Expected:** {m['expected']}")
                lines.append(f"- **Actual:** {m['actual']}")
                lines.append(f"- **Reason:** {m['reason']}")
                lines.append("")
        else:
            lines.append("### ✅ Mismatch Analysis")
            lines.append("PERFECT MATCH. Zero semantic degradation detected.")
            lines.append("")
            
        lines.append("---")
        lines.append("")
        
    with open("validation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        
    logger.info("\nValidation report saved to validation_report.md")

def main():
    parser = argparse.ArgumentParser(description="Validate Chunked Extraction Semantics (Self-Validation)")
    parser.add_argument("--pdf", type=str, required=True, help="Path to PDF")
    parser.add_argument("--chunks", type=int, nargs="+", default=[1, 2, 5], 
                        help="List of chunk sizes to run and compare (e.g. 1 2 5)")
    args = parser.parse_args()
    
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        logger.error("PDF not found.")
        sys.exit(1)
        
    logger.info("==================================================")
    logger.info("SEMANTIC VALIDATION FRAMEWORK")
    logger.info("==================================================")
    
    documents = {}
    stats = {}
    
    for size in args.chunks:
        try:
            doc = extract_chunked(pdf_path, size)
            documents[size] = doc
            stats[size] = gather_semantics(doc)
            logger.info(f"-> Extraction {size} complete.")
        except Exception as e:
            logger.error(f"Extraction for chunk size {size} failed: {e}")
            sys.exit(1)
            
    logger.info("\nAnalyzing semantics...")
    
    comparisons = []
    
    # Generate all requested pairwise comparisons (e.g., 1 vs 2, 1 vs 5, 2 vs 5)
    # Ensure 1 is always treated as the ground truth expected value if present
    pairs = list(itertools.combinations(args.chunks, 2))
    for size_a, size_b in pairs:
        name_a = f"Size {size_a}"
        name_b = f"Size {size_b}"
        
        res, mis, score = compare_semantics(stats[size_a], stats[size_b], name_a, name_b)
        comparisons.append({
            "names": (name_a, name_b),
            "results": res,
            "mismatches": mis,
            "score": score
        })
        
    generate_report(pdf_path.name, comparisons)

if __name__ == "__main__":
    main()
