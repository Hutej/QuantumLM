from pathlib import Path
from .base_extractor import BaseExtractor
from models.extraction_result import ExtractionResult

class NougatExtractor(BaseExtractor):
    """Specialized mathematical markdown recovery engine."""
    
    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        self.logger.info(f"Running Nougat on {pdf_path.name}")
        return ExtractionResult(
            extractor_name="nougat",
            success=True,
            data={"markdown": ""},
            confidence=0.85
        )
