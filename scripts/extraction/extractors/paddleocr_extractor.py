from pathlib import Path
from .base_extractor import BaseExtractor
from models.extraction_result import ExtractionResult

class PaddleOCRExtractor(BaseExtractor):
    """OCR engine strictly for scanned or image-heavy pages."""
    
    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        self.logger.info(f"Running PaddleOCR on {pdf_path.name}")
        return ExtractionResult(
            extractor_name="paddleocr",
            success=True,
            data={"text_blocks": []},
            confidence=0.75
        )
