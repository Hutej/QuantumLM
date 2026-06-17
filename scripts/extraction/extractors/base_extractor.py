from abc import ABC, abstractmethod
import logging
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))
from models.extraction_result import ExtractionResult


class BaseExtractor(ABC):
    """Abstract base class ensuring all extractors conform to the same interface."""

    def __init__(self, config: dict):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        """
        Executes extraction logic.
        Must return a standardized ExtractionResult with classified failures.
        """
        pass
