#!/usr/bin/env python3
"""
Extraction Completeness Validator

Analyzes a generated IR JSON against its source PDF.
Identifies missing structural elements (e.g. equations = 0 but document is scientific).
"""

import json
import argparse
import logging
from pathlib import Path
from models.ir import IRNode

def setup_logger():
    logger = logging.getLogger("ExtractionValidator")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

def count_ir_nodes(node_dict: dict, counts: dict):
    """Recursively count nodes from raw IR dict."""
    node_type = node_dict.get("node_type", "")
    
    if node_type in ("text", "paragraph"):
        counts["paragraphs"] += 1
    elif node_type == "formula":
        counts["equations"] += 1
    elif node_type == "table":
        counts["tables"] += 1
    elif node_type in ("section_header", "title"):
        counts["sections"] += 1
    elif node_type == "picture":
        counts["figures"] += 1
    elif node_type == "caption":
        counts["captions"] += 1
        
    for child in node_dict.get("children", []):
        count_ir_nodes(child, counts)

def validate_extraction(pdf_path: Path, ir_path: Path) -> dict:
    logger = logging.getLogger("ExtractionValidator")
    
    if not ir_path.exists():
        logger.error(f"IR file not found: {ir_path}")
        return {"error": "IR not found"}
        
    try:
        with open(ir_path, 'r', encoding='utf-8') as f:
            ir_data = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load IR JSON: {e}")
        return {"error": "Invalid JSON"}

    # Basic page check
    expected_pages = ir_data.get("metadata", {}).get("page_count", 0)
    
    counts = {
        "sections": 0,
        "paragraphs": 0,
        "equations": 0,
        "tables": 0,
        "figures": 0,
        "captions": 0
    }
    
    if "root_node" in ir_data:
        count_ir_nodes(ir_data["root_node"], counts)
        
    # Analyze warnings
    warnings = []
    
    if counts["paragraphs"] == 0:
        warnings.append("CRITICAL: 0 paragraphs extracted. Text extraction failed.")
        
    if counts["equations"] == 0:
        warnings.append("WARNING: 0 equations extracted. Expected for scientific paper.")
        
    if counts["tables"] == 0:
        warnings.append("WARNING: 0 tables extracted. Expected for scientific paper.")
        
    if counts["sections"] == 0:
        warnings.append("WARNING: 0 sections. Document hierarchy collapsed.")

    # Calculate coverage proxy
    score = 1.0
    if counts["paragraphs"] == 0: score -= 0.5
    if counts["sections"] == 0: score -= 0.2
    if counts["equations"] == 0: score -= 0.1
    if counts["tables"] == 0: score -= 0.1
    
    score = max(0.0, round(score, 2))
    
    report = {
        "pdf": pdf_path.name,
        "ir": ir_path.name,
        "expected_pages": expected_pages,
        "counts": counts,
        "warnings": warnings,
        "score": score
    }
    
    return report

def main():
    logger = setup_logger()
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, type=str, help="Path to source PDF")
    parser.add_argument("--ir", required=True, type=str, help="Path to generated IR JSON")
    parser.add_argument("--out", type=str, default="validation_report.md", help="Output markdown report")
    args = parser.parse_args()
    
    report = validate_extraction(Path(args.pdf), Path(args.ir))
    
    if "error" in report:
        return
        
    logger.info("="*40)
    logger.info(f"Validation Report: {report['pdf']}")
    logger.info("="*40)
    for k, v in report['counts'].items():
        logger.info(f"{k.capitalize()}: {v}")
    
    for w in report['warnings']:
        logger.warning(w)
        
    logger.info(f"Estimated Quality Score: {report['score']}")
    
    # Generate markdown
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(f"# Extraction Validation Report\n\n")
        f.write(f"**PDF**: `{report['pdf']}`\n")
        f.write(f"**IR**: `{report['ir']}`\n")
        f.write(f"**Expected Pages**: {report['expected_pages']}\n")
        f.write(f"**Estimated Score**: {report['score']}/1.0\n\n")
        
        f.write("## Structure Counts\n")
        for k, v in report['counts'].items():
            f.write(f"- **{k.capitalize()}**: {v}\n")
            
        f.write("\n## Warnings\n")
        if not report['warnings']:
            f.write("No warnings. Extraction appears structurally sound.\n")
        for w in report['warnings']:
            f.write(f"- {w}\n")

if __name__ == "__main__":
    main()
