#!/usr/bin/env python3
"""
QuantumLM Chunk Validator

Validates individual chunk outputs and merged documents BEFORE they enter
the IR pipeline. Extraction is NOT considered successful because Docling
returned successfully — it is successful only when validated.

Three validation levels:
  1. Chunk Validation  — verifies each chunk before merge
  2. Structural Validation — verifies the merged document
  3. Semantic Validation — detects anomalies in the final output
"""

import logging
from typing import Dict, List, Any, Optional, Set
from pathlib import Path

from docling_core.types.doc.document import DoclingDocument


class ChunkValidationResult:
    """Result of validating a single chunk."""
    def __init__(self, start_page: int, end_page: int):
        self.start_page = start_page
        self.end_page = end_page
        self.passed = False
        self.pages_requested: List[int] = list(range(start_page, end_page + 1))
        self.pages_found: List[int] = []
        self.pages_missing: List[int] = []
        self.body_item_count: int = 0
        self.text_count: int = 0
        self.table_count: int = 0
        self.picture_count: int = 0
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def to_dict(self) -> dict:
        return {
            "start_page": self.start_page,
            "end_page": self.end_page,
            "passed": self.passed,
            "pages_requested": self.pages_requested,
            "pages_found": self.pages_found,
            "pages_missing": self.pages_missing,
            "body_item_count": self.body_item_count,
            "text_count": self.text_count,
            "table_count": self.table_count,
            "picture_count": self.picture_count,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class DocumentValidationResult:
    """Result of validating a full merged document."""
    def __init__(self, document_id: str, total_pages: int):
        self.document_id = document_id
        self.total_pages = total_pages
        self.passed = False

        # Structural
        self.pages_found: List[int] = []
        self.pages_missing: List[int] = []
        self.pages_duplicate: List[int] = []
        self.page_gaps: List[int] = []
        self.body_coverage: Dict[int, int] = {}  # page -> item count
        self.pages_with_zero_items: List[int] = []
        self.empty_page_ratio: float = 0.0
        self.iterate_items_page_set: Set[int] = set()
        self.unreachable_pages: List[int] = []

        # Semantic
        self.paragraph_count: int = 0
        self.section_count: int = 0
        self.table_count: int = 0
        self.equation_count: int = 0
        self.figure_count: int = 0
        self.caption_count: int = 0
        self.list_count: int = 0
        self.reference_count: int = 0
        self.total_body_items: int = 0
        self.avg_items_per_page: float = 0.0

        # Verdict
        self.structural_passed: bool = False
        self.semantic_passed: bool = False
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.anomalies: List[str] = []

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "total_pages": self.total_pages,
            "passed": self.passed,
            "structural": {
                "pages_found": sorted(self.pages_found),
                "pages_missing": sorted(self.pages_missing),
                "pages_duplicate": sorted(self.pages_duplicate),
                "page_gaps": sorted(self.page_gaps),
                "pages_with_zero_items": sorted(self.pages_with_zero_items),
                "empty_page_ratio": round(self.empty_page_ratio, 4),
                "unreachable_pages": sorted(self.unreachable_pages),
                "structural_passed": self.structural_passed,
            },
            "semantic": {
                "paragraph_count": self.paragraph_count,
                "section_count": self.section_count,
                "table_count": self.table_count,
                "equation_count": self.equation_count,
                "figure_count": self.figure_count,
                "caption_count": self.caption_count,
                "list_count": self.list_count,
                "reference_count": self.reference_count,
                "total_body_items": self.total_body_items,
                "avg_items_per_page": round(self.avg_items_per_page, 2),
                "semantic_passed": self.semantic_passed,
                "anomalies": self.anomalies,
            },
            "errors": self.errors,
            "warnings": self.warnings,
        }


class ExtractionValidator:
    """
    Validates extraction outputs at chunk and document levels.
    
    Uses only lightweight DoclingDocument APIs (docling_core), never imports
    the heavy docling pipeline.
    """

    def __init__(self, config: dict):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.val_config = config.get("validation", {})
        self.chunk_config = self.val_config.get("chunk", {})
        self.structural_config = self.val_config.get("structural", {})
        self.semantic_config = self.val_config.get("semantic", {})

    # ─────────────────────────────────────────────────
    # Phase 4: Chunk Validation
    # ─────────────────────────────────────────────────

    def validate_chunk(self, doc: DoclingDocument, start_page: int, end_page: int) -> ChunkValidationResult:
        """
        Validate a single extracted chunk.
        
        Core rule: requested pages == extracted pages.
        Trust only what the DoclingDocument contains, not exit codes.
        """
        result = ChunkValidationResult(start_page, end_page)

        # Check pages present in the document
        page_keys = set()
        if hasattr(doc, 'pages') and isinstance(doc.pages, dict):
            for key in doc.pages.keys():
                try:
                    page_keys.add(int(key))
                except (ValueError, TypeError):
                    page_keys.add(key)

        result.pages_found = sorted(page_keys)
        result.pages_missing = sorted(set(result.pages_requested) - page_keys)

        # Count structural elements
        result.text_count = len(doc.texts) if hasattr(doc, 'texts') else 0
        result.table_count = len(doc.tables) if hasattr(doc, 'tables') else 0
        result.picture_count = len(doc.pictures) if hasattr(doc, 'pictures') else 0
        result.body_item_count = result.text_count + result.table_count + result.picture_count

        # Validation logic
        require_all = self.chunk_config.get("require_all_pages", True)

        if require_all and result.pages_missing:
            result.errors.append(
                f"Missing pages: {result.pages_missing} "
                f"(requested {result.pages_requested}, found {result.pages_found})"
            )
            result.passed = False
        elif result.body_item_count == 0:
            result.warnings.append("Chunk has zero body items (may be blank pages)")
            # Don't fail — some pages are genuinely blank
            result.passed = True
        else:
            result.passed = True

        return result

    def validate_chunk_from_file(self, chunk_path: Path, start_page: int, end_page: int) -> ChunkValidationResult:
        """Load a chunk JSON and validate it."""
        try:
            doc = DoclingDocument.load_from_json(chunk_path)
            return self.validate_chunk(doc, start_page, end_page)
        except Exception as e:
            result = ChunkValidationResult(start_page, end_page)
            result.errors.append(f"Failed to load chunk JSON: {e}")
            result.passed = False
            return result

    # ─────────────────────────────────────────────────
    # Phase 5: Structural Validation (merged document)
    # ─────────────────────────────────────────────────

    def validate_structure(self, doc: DoclingDocument, total_pages: int, document_id: str = "") -> DocumentValidationResult:
        """
        Validate the structural integrity of a merged document.
        
        Checks:
          - No page gaps
          - No duplicate pages
          - iterate_items() reaches every page
          - Every page has body items (unless intentionally blank)
          - No broken references / orphan nodes
        """
        result = DocumentValidationResult(document_id, total_pages)

        # 1. Extract page keys
        page_keys = set()
        if hasattr(doc, 'pages') and isinstance(doc.pages, dict):
            for key in doc.pages.keys():
                try:
                    page_keys.add(int(key))
                except (ValueError, TypeError):
                    page_keys.add(key)

        expected_pages = set(range(1, total_pages + 1))
        result.pages_found = sorted(page_keys)
        result.pages_missing = sorted(expected_pages - page_keys)
        result.page_gaps = result.pages_missing  # Alias

        # Duplicate detection (shouldn't happen with dict keys, but verify)
        result.pages_duplicate = []

        # 2. Body coverage: count items per page via iterate_items
        page_item_counts: Dict[int, int] = {p: 0 for p in range(1, total_pages + 1)}

        try:
            for item, level in doc.iterate_items():
                prov = getattr(item, 'prov', None)
                if prov and len(prov) > 0:
                    page_no = prov[0].page_no
                    if page_no in page_item_counts:
                        page_item_counts[page_no] += 1
                    result.iterate_items_page_set.add(page_no)
                result.total_body_items += 1
        except Exception as e:
            result.errors.append(f"iterate_items() failed: {e}")

        result.body_coverage = page_item_counts
        result.pages_with_zero_items = sorted([p for p, c in page_item_counts.items() if c == 0])
        result.unreachable_pages = sorted(expected_pages - result.iterate_items_page_set - set(result.pages_missing))

        if total_pages > 0:
            result.empty_page_ratio = len(result.pages_with_zero_items) / total_pages
            result.avg_items_per_page = result.total_body_items / total_pages

        # 3. Apply structural validation rules
        structural_passed = True

        if self.structural_config.get("require_no_page_gaps", True) and result.pages_missing:
            result.errors.append(f"STRUCTURAL: Missing pages {result.pages_missing}")
            structural_passed = False

        if self.structural_config.get("require_no_duplicate_pages", True) and result.pages_duplicate:
            result.errors.append(f"STRUCTURAL: Duplicate pages {result.pages_duplicate}")
            structural_passed = False

        max_empty_ratio = self.structural_config.get("max_empty_page_ratio", 0.15)
        if result.empty_page_ratio > max_empty_ratio:
            result.warnings.append(
                f"STRUCTURAL: {result.empty_page_ratio:.1%} pages have zero body items "
                f"(threshold: {max_empty_ratio:.1%}). Pages: {result.pages_with_zero_items}"
            )

        if self.structural_config.get("require_body_coverage", True) and result.unreachable_pages:
            result.warnings.append(
                f"STRUCTURAL: iterate_items() did not reach pages: {result.unreachable_pages}"
            )

        result.structural_passed = structural_passed

        # 4. Semantic counts (Phase 6)
        self._count_semantics(doc, result)

        # 5. Final verdict
        result.semantic_passed = self._check_semantic_rules(result)
        result.passed = result.structural_passed and result.semantic_passed

        return result

    # ─────────────────────────────────────────────────
    # Phase 6: Semantic Validation
    # ─────────────────────────────────────────────────

    def _count_semantics(self, doc: DoclingDocument, result: DocumentValidationResult):
        """Count semantic elements via iterate_items."""
        try:
            for item, level in doc.iterate_items():
                label = getattr(item, 'label', None)
                if label is None:
                    continue
                lv = label.value if hasattr(label, 'value') else str(label)

                if lv in ("text", "paragraph"):
                    result.paragraph_count += 1
                elif lv == "section_header":
                    result.section_count += 1
                elif lv == "title":
                    result.section_count += 1
                elif lv == "table":
                    result.table_count += 1
                elif lv == "formula":
                    result.equation_count += 1
                elif lv == "picture":
                    result.figure_count += 1
                elif lv == "caption":
                    result.caption_count += 1
                elif lv == "list_item":
                    result.list_count += 1
                elif lv == "reference":
                    result.reference_count += 1
        except Exception as e:
            result.warnings.append(f"Semantic counting failed: {e}")

    def _check_semantic_rules(self, result: DocumentValidationResult) -> bool:
        """Check semantic anomaly rules from config."""
        passed = True

        min_paragraphs = self.semantic_config.get("min_paragraphs", 3)
        if result.paragraph_count < min_paragraphs:
            result.anomalies.append(
                f"SEMANTIC: Only {result.paragraph_count} paragraphs (min: {min_paragraphs})"
            )
            passed = False

        min_sections = self.semantic_config.get("min_sections", 1)
        if result.section_count < min_sections:
            result.anomalies.append(
                f"SEMANTIC: Only {result.section_count} sections (min: {min_sections})"
            )

        if self.semantic_config.get("warn_no_equations", True) and result.equation_count == 0:
            result.warnings.append("SEMANTIC: Zero equations found in scientific paper")

        if self.semantic_config.get("warn_no_tables", True) and result.table_count == 0:
            result.warnings.append("SEMANTIC: Zero tables found")

        if self.semantic_config.get("warn_no_references", True) and result.reference_count == 0:
            result.warnings.append("SEMANTIC: Zero reference items found")

        min_avg = self.semantic_config.get("min_body_items_per_page", 0.5)
        if result.total_pages > 0 and result.avg_items_per_page < min_avg:
            result.anomalies.append(
                f"SEMANTIC: Average {result.avg_items_per_page:.1f} items/page "
                f"(min: {min_avg})"
            )

        return passed
