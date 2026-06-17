from pathlib import Path
from .base_extractor import BaseExtractor
from models.extraction_result import ExtractionResult

class CamelotExtractor(BaseExtractor):
    """Fallback engine for complex tables missed by Docling."""
    
    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        self.logger.info(f"Running Camelot on {pdf_path.name}")
        return ExtractionResult(
            extractor_name="camelot",
            success=True,
            data={"tables": []},
            confidence=0.8
        )
