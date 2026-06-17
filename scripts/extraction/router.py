"""
ExtractionRouter: Determines the correct sequence of parsers for a given document.

Stage 2 scope: Only routes to extractors that are implemented and enabled in config.
Currently: docling, grobid.
Future: pdfplumber, nougat, paddleocr (when implemented).
"""
import logging
from typing import List


class ExtractionRouter:
    """Determines the correct sequence of parsers for a given document."""

    def __init__(self, config: dict):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.extractor_configs = config.get("extractors", {})

    def route(self, inventory_record: dict, initial_metrics: dict) -> List[str]:
        """
        Constructs the extraction route based on enabled extractors.

        Only returns extractor names that are enabled in extraction.yaml.
        The pipeline must have a matching registered extractor for each name returned.
        """
        route_plan = []

        # Docling is always first (structural parser)
        if self.extractor_configs.get("docling", {}).get("enabled", False):
            route_plan.append("docling")

        # GROBID is always second (metadata)
        if self.extractor_configs.get("grobid", {}).get("enabled", False):
            route_plan.append("grobid")

        # Future fallback parsers — only added when enabled AND implemented
        # pdfplumber, nougat, paddleocr will be added here when their extractors
        # are production-ready. They are currently disabled in extraction.yaml.

        self.logger.debug(f"Route plan for {inventory_record.get('title', 'unknown')}: {route_plan}")
        return route_plan
