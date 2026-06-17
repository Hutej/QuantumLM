"""
MergeEngine: Fuses multi-parser outputs into a unified hierarchical IR.

Current scope (Stage 2 stabilization):
- Docling provides the structural skeleton via DoclingTreeWalker.
- GROBID injects metadata (authors, DOI, abstract) into ir.metadata.
- pdfplumber, Nougat, PaddleOCR: NOT implemented. Stubs remain for future use.

Merge rules:
- Docling is authoritative for layout, reading order, section hierarchy, and content.
- GROBID is authoritative for metadata (authors, DOI, title, abstract).
- No element-level cross-parser alignment is attempted.
"""
import logging
from typing import Dict

from models.ir import IRDocument, IRNode
from models.extraction_result import ExtractionResult
from scripts.extraction.tree_walker import DoclingTreeWalker


class MergeEngine:
    """Fuses multi-parser outputs into a unified hierarchical IR."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.tree_walker = DoclingTreeWalker()

    def merge(self, document_id: str, source_path: str, parser_results: Dict[str, ExtractionResult]) -> IRDocument:
        self.logger.info(f"Merging parser outputs for {document_id}")

        ir_doc = IRDocument(document_id=document_id, source_path=source_path)

        # 1. Base Structure from Docling (authoritative for layout + content)
        docling_result = parser_results.get("docling")
        if docling_result and docling_result.success and docling_result.data is not None:
            docling_native = docling_result.data
            root_node, furniture = self.tree_walker.walk(docling_native)
            ir_doc.root_node = root_node
            ir_doc.furniture = furniture

            # Capture Docling-level document metadata from origin if available
            origin = getattr(docling_native, 'origin', None)
            if origin:
                ir_doc.metadata["docling_origin"] = {
                    "filename": getattr(origin, 'filename', None),
                    "mimetype": getattr(origin, 'mimetype', None),
                }

            # Capture page count
            pages = getattr(docling_native, 'pages', {})
            if isinstance(pages, dict):
                ir_doc.metadata["page_count"] = len(pages)
        else:
            self.logger.warning("Docling failed or missing. IR structural tree will be empty.")
            if docling_result:
                ir_doc.extraction_log["docling_errors"] = docling_result.errors
                ir_doc.extraction_log["docling_failure_category"] = docling_result.failure_category.value

        # 2. Metadata Injection from GROBID (authoritative for metadata)
        grobid_result = parser_results.get("grobid")
        if grobid_result and grobid_result.success and grobid_result.data:
            grobid_data = grobid_result.data
            # Strip internal cache fields before storing
            cleaned = {k: v for k, v in grobid_data.items() if not k.startswith("_")}
            ir_doc.metadata.update(cleaned)
            self.logger.info("GROBID metadata injected successfully.")
        else:
            self.logger.warning("GROBID metadata unavailable. IR will lack structured metadata.")
            if grobid_result:
                ir_doc.extraction_log["grobid_errors"] = grobid_result.errors
                ir_doc.extraction_log["grobid_failure_category"] = grobid_result.failure_category.value

        # Record parser durations
        for name, result in parser_results.items():
            ir_doc.extraction_log[f"{name}_duration_seconds"] = result.duration_seconds
            ir_doc.extraction_log[f"{name}_success"] = result.success

        return ir_doc
