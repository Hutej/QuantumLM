#!/usr/bin/env python3
"""
QuantumLM Corpus Verifier — Single Authoritative Auditor

Reads normalized_inventory.jsonl, verifies every document against the
filesystem, runs ExtractionValidator + QualityValidator, and generates
an authoritative repair_queue.json.

Never depends on extraction_index.json or any stale runtime state.
"""

import sys
import json
import yaml
import logging
import argparse
from pathlib import Path
from dataclasses import asdict
import pypdfium2 as pdfium
from models.ir import IRNode

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from docling_core.types.doc.document import DoclingDocument
from models.ir import IRDocument, IRNode
from scripts.extraction.quality_validator import QualityValidator
from scripts.extraction.extraction_validator import ExtractionValidator

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("CorpusVerifier")


def load_ir(ir_path: Path) -> IRDocument:
    """Deserialize an IR using the canonical dataclass constructor."""
    with open(ir_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    def build_node(d: dict) -> IRNode:
        children = [build_node(c) for c in d.pop("children", [])]
        return IRNode(**d, children=children)

    root_data = data.pop("root_node", {})
    furniture_data = data.pop("furniture", [])
    quality_metrics = data.pop("quality_metrics", {})
    extraction_log = data.pop("extraction_log", {})

    root_node = build_node(root_data) if root_data else IRNode(
        id="root", node_type="document", parser_provenance="system"
    )
    furniture = [build_node(f) for f in furniture_data]

    ir = IRDocument(
        document_id=data.get("document_id", ""),
        source_path=data.get("source_path", ""),
        schema_version=data.get("schema_version", "2.0.0"),
        metadata=data.get("metadata", {}),
        root_node=root_node,
        furniture=furniture,
        quality_metrics=quality_metrics,
        extraction_log=extraction_log,
    )
    return ir


def _collect_ir_pages(node: IRNode, pages_set: set):
    """Walk the IR tree and collect all referenced page numbers."""
    if hasattr(node, 'bbox') and node.bbox:
        if isinstance(node.bbox.page, (int, str)):
            try:
                pages_set.add(int(node.bbox.page))
            except (ValueError, TypeError):
                pass
    if hasattr(node, 'prov') and node.prov:
        for pr in node.prov:
            if hasattr(pr, 'page_no'):
                pages_set.add(int(pr.page_no))
                
    for child in getattr(node, 'children', []):
        _collect_ir_pages(child, pages_set)

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Corpus Verifier")
    parser.add_argument("--base-dir", type=str,
                        default=str(Path(__file__).resolve().parent.parent.parent))
    parser.add_argument("--config", type=str, default="config/extraction.yaml")
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()

    with open(base_dir / args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    inventory_file = base_dir / config['paths']['inventory_file']
    ir_dir         = base_dir / config['paths']['ir_output_dir']
    cache_dir      = base_dir / config['paths']['docling_cache_dir']
    reports_dir    = base_dir / config['paths']['runtime_reports_dir']

    reports_dir.mkdir(parents=True, exist_ok=True)

    if not inventory_file.exists():
        logger.error(f"Inventory not found: {inventory_file}")
        sys.exit(1)

    # Load inventory
    documents = {}
    with open(inventory_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            doc_id = record.get("document_id")
            if doc_id:
                documents[doc_id] = record

    logger.info(f"Loaded {len(documents)} documents from inventory\n")

    quality_validator = QualityValidator()
    ext_validator = ExtractionValidator(config)

    repair_queue = []
    consistency_report = []
    stats = {
        "total_documents": len(documents),
        "complete": 0,
        "partial": 0,
        "failed": 0,
        "repairable": 0,
        "missing_pdf": 0,
        "missing_ir": 0,
        "missing_raw_cache": 0,
    }

    for doc_id, record in documents.items():
        source_path_rel = record.get("source_path", "")
        pdf_path = base_dir / source_path_rel if source_path_rel else Path("")
        ir_path = ir_dir / f"{doc_id}.json"
        cache_path = cache_dir / f"{doc_id}.json"

        pdf_exists = pdf_path.is_file()
        ir_exists = ir_path.is_file()
        cache_exists = cache_path.is_file()

        if not pdf_exists:
            stats["missing_pdf"] += 1
            stats["failed"] += 1
            logger.error(f"Missing PDF for {doc_id}")
            continue

        if not ir_exists:
            stats["missing_ir"] += 1
        if not cache_exists:
            stats["missing_raw_cache"] += 1

        try:
            pdf_doc = pdfium.PdfDocument(str(pdf_path))
            total_pdf_pages = len(pdf_doc)
            pdf_doc.close()
        except Exception as e:
            logger.error(f"Failed to read PDF {pdf_path.name}: {e}")
            stats["failed"] += 1
            continue

        repair_required = False
        repair_reason = ""
        pages_missing = []
        blank_pages = []
        duplicate_pages = []
        unreachable_pages = []
        page_gaps = []
        extracted_pages = 0

        if not cache_exists or not ir_exists:
            repair_required = True
            repair_reason = "missing_cache_or_ir"
        else:
            try:
                base_doc = DoclingDocument.load_from_json(cache_path)
                ir = load_ir(ir_path)

                doc_val = ext_validator.validate_structure(base_doc, total_pdf_pages, doc_id)
                q_metrics = quality_validator.validate(ir)

                ir_pages = set()
                _collect_ir_pages(ir.root_node, ir_pages)
                for f in ir.furniture:
                    _collect_ir_pages(f, ir_pages)
                ir_referenced_pages = len(ir_pages)

                pages_missing = doc_val.pages_missing
                duplicate_pages = doc_val.pages_duplicate
                unreachable_pages = doc_val.unreachable_pages
                blank_pages = doc_val.pages_with_zero_items
                page_gaps = doc_val.page_gaps
                extracted_pages = len(doc_val.pages_found)

                if pages_missing:
                    repair_required = True
                    repair_reason = "missing_pages"
                elif blank_pages and doc_val.empty_page_ratio > 0.15:
                    repair_required = True
                    repair_reason = "excessive_blank_pages"
                elif duplicate_pages:
                    repair_required = True
                    repair_reason = "duplicate_pages"
                elif unreachable_pages:
                    repair_required = True
                    repair_reason = "unreachable_pages"
                elif page_gaps:
                    repair_required = True
                    repair_reason = "page_gaps"
                elif ir_referenced_pages < extracted_pages:
                    # IR inspection check
                    repair_required = True
                    repair_reason = "ir_missing_pages"

            except Exception as e:
                logger.warning(f"Validation fault for {doc_id} (corrupted cache): {e}")
                repair_required = True
                repair_reason = "cache_corrupted"

        logger.info("=" * 52)
        logger.info(f"Document:\n{doc_id}")
        logger.info(f"Original PDF pages:\n{total_pdf_pages}")
        logger.info(f"Docling pages:\n{extracted_pages}")
        logger.info(f"IR referenced pages:\n{ir_referenced_pages if ir_exists else 0}")
        logger.info(f"Missing pages:\n{pages_missing}")
        logger.info(f"Blank pages:\n{blank_pages}")
        logger.info(f"Duplicate pages:\n{duplicate_pages}")
        logger.info(f"Unreachable pages:\n{unreachable_pages}")
        logger.info(f"Repair required:\n{'YES' if repair_required else 'NO'}")
        logger.info(f"Reason:\n{repair_reason if repair_required else 'None'}")
        logger.info("=" * 52)

        if repair_required:
            repair_queue.append({
                "document_id": doc_id,
                "source_path": source_path_rel,
                "total_pdf_pages": total_pdf_pages,
                "extracted_pages": extracted_pages,
                "missing_pages": pages_missing,
                "duplicate_pages": duplicate_pages,
                "unreachable_pages": unreachable_pages,
                "blank_pages": blank_pages,
                "page_gaps": page_gaps,
                "page_order_valid": len(page_gaps) == 0,
                "repair_required": repair_required,
                "repair_reason": repair_reason,
            })
            stats["repairable"] += 1
            stats["partial"] += 1
        else:
            stats["complete"] += 1

        consistency_report.append({
            "document_id": doc_id,
            "pdf_exists": pdf_exists,
            "ir_exists": ir_exists,
            "raw_cache_exists": cache_exists,
            "repairable": repair_required,
        })

    # Integrity check
    if len(repair_queue) != stats["repairable"]:
        raise ValueError(
            f"Queue length ({len(repair_queue)}) != repairable count "
            f"({stats['repairable']})"
        )

    # Write reports
    with open(reports_dir / "repair_queue.json", 'w', encoding='utf-8') as f:
        json.dump(repair_queue, f, indent=2, ensure_ascii=False)

    with open(reports_dir / "corpus_consistency_report.json", 'w', encoding='utf-8') as f:
        json.dump(consistency_report, f, indent=2, ensure_ascii=False)

    with open(reports_dir / "corpus_validation_report.json", 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    logger.info("\n" + "=" * 60)
    logger.info("Corpus Validation Report")
    logger.info(f"Total documents: {stats['total_documents']}")
    logger.info(f"Complete: {stats['complete']}")
    logger.info(f"Repairable: {stats['repairable']}")
    logger.info(f"Failed: {stats['failed']}")
    
    total_missing = sum(len(q.get("missing_pages", [])) for q in repair_queue)
    logger.info(f"Pages missing: {total_missing}")
    logger.info(f"\nRepair queue written: {len(repair_queue)} documents")


if __name__ == "__main__":
    main()
