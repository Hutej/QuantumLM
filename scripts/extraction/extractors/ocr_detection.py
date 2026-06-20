import logging
import pypdfium2 as pdfium

logger = logging.getLogger("OCRDetection")

def detect_scanned_pdf(pdf_path: str, max_pages_to_check: int = 5, text_density_threshold: int = 50) -> bool:
    """
    Deterministic detection of scanned PDFs based on text density.
    Returns True if the document is primarily an image/scanned.
    """
    try:
        doc = pdfium.PdfDocument(pdf_path)
        total_pages = len(doc)
        if total_pages == 0:
            return False
            
        pages_to_check = min(max_pages_to_check, total_pages)
        total_text_chars = 0
        
        for i in range(pages_to_check):
            page = doc[i]
            textpage = page.get_textpage()
            # get_text_range returns the extracted text string
            text = textpage.get_text_range()
            total_text_chars += len(text.strip())
            
        doc.close()
        
        avg_text_per_page = total_text_chars / pages_to_check
        
        # If extremely low text density, assume it's scanned and needs OCR
        if avg_text_per_page < text_density_threshold:
            logger.info(f"Detected scanned PDF (Avg text/page: {avg_text_per_page:.1f}). Enabling OCR.")
            return True
            
        logger.info(f"Detected native digital PDF (Avg text/page: {avg_text_per_page:.1f}).")
        return False
        
    except Exception as e:
        logger.warning(f"Failed to detect OCR status for {pdf_path}: {e}")
        return False
