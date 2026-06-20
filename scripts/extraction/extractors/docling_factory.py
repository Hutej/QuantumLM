import logging

logger = logging.getLogger("DoclingFactory")

def get_docling_converter(pdf_path: str, base_do_ocr: bool, do_table_structure: bool, images_scale: float, backend: str):
    """
    Shared Docling initialization logic ensuring identical configuration across the entire architecture.
    """
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.datamodel.base_models import InputFormat

    use_ocr = base_do_ocr
    
    # If OCR is not strictly disabled/enabled by the user (meaning it could be 'auto' or we check dynamically),
    # or if we want deterministic fallback:
    if not use_ocr:
        try:
            from scripts.extraction.extractors.ocr_detection import detect_scanned_pdf
            use_ocr = detect_scanned_pdf(pdf_path)
        except ImportError:
            pass

    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_ocr = use_ocr
    pipeline_opts.do_table_structure = do_table_structure
    pipeline_opts.images_scale = images_scale
    pipeline_opts.ocr_options = RapidOcrOptions(lang=["en"])

    format_opts = {InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}

    if backend == "pypdfium2":
        try:
            from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
            format_opts[InputFormat.PDF] = PdfFormatOption(
                pipeline_options=pipeline_opts,
                backend=PyPdfiumDocumentBackend,
            )
            logger.info("Using pypdfium2 backend")
        except ImportError:
            logger.warning("pypdfium2 backend unavailable, using default")

    import os
    import importlib.metadata
    import torch
    
    try:
        docling_ver = importlib.metadata.version('docling')
    except Exception:
        docling_ver = "Unknown"
        
    try:
        import onnxruntime
        onnx_ver = onnxruntime.__version__
        engine = "ONNXRuntime"
    except ImportError:
        onnx_ver = "Not Installed"
        engine = "Torch"

    try:
        rapidocr_ver = importlib.metadata.version('rapidocr-onnxruntime')
    except Exception:
        rapidocr_ver = "Not Installed"
        
    cuda_avail = torch.cuda.is_available()
    
    base_dir = os.environ.get("DOCLING_ARTIFACTS_PATH", "models/docling")
    backend_key = "onnx" if engine == "ONNXRuntime" else "torch"
    ext = "onnx" if engine == "ONNXRuntime" else "pth"
    
    converter = DocumentConverter(format_options=format_opts)
    
    return converter, use_ocr
