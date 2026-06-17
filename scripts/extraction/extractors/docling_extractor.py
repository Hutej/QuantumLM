"""
DoclingExtractor: Primary structural parser using Docling 2.102.1.

Configuration is driven entirely by extraction.yaml.
Implements targeted stabilization of the Preprocessing Stage to prevent std::bad_alloc:
- Throttles queue_max_size
- Allows backend selection (docling_parse vs pypdfium2)
- Logs memory diagnostics (System RAM / VRAM)

Forces OFFLINE model caching:
- Reads paths from extraction.yaml
- Sets HF_HOME, TRANSFORMERS_CACHE, DOCLING_ARTIFACTS_PATH, RAPIDOCR_CACHE_DIR
"""
import os
import time
import psutil
import traceback
from pathlib import Path

from .base_extractor import BaseExtractor
from models.extraction_result import ExtractionResult, FailureCategory


def _get_ram_usage_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def _get_vram_usage_mb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            # torch.cuda.max_memory_allocated returns bytes
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
    except Exception:
        pass
    return 0.0


class DoclingExtractor(BaseExtractor):
    """Primary structural parser using native Docling Document model."""

    def __init__(self, config: dict):
        super().__init__(config)
        self._installed = False
        self._converter = None
        self._cpu_converter = None

        self._enforce_offline_mode(config)

        try:
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.datamodel.accelerator_options import AcceleratorOptions
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.backend_options import ThreadedDoclingParseBackendOptions

            self._DocumentConverter = DocumentConverter
            self._PdfFormatOption = PdfFormatOption
            self._PdfPipelineOptions = PdfPipelineOptions
            self._AcceleratorOptions = AcceleratorOptions
            self._InputFormat = InputFormat
            self._ThreadedDoclingParseBackendOptions = ThreadedDoclingParseBackendOptions

            # Resolve Backend
            docling_config = config.get("docling", {})
            self.backend_choice = docling_config.get("backend", "docling_parse")
            
            if self.backend_choice == "pypdfium2":
                from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
                self._backend_class = PyPdfiumDocumentBackend
            else:
                from docling.backend.docling_parse_backend import DoclingParseDocumentBackend
                self._backend_class = DoclingParseDocumentBackend

            self._converter = self._build_converter(device="auto")
            self._installed = True

            self.logger.info(f"DoclingExtractor initialized. Backend: {self.backend_choice} | Offline Mode: Active")

        except ImportError as e:
            self.logger.error(f"Docling not installed or dependency missing: {e}")

    def _enforce_offline_mode(self, config: dict):
        """Forces all underlying ML libraries to use the centralized offline cache directory."""
        paths = config.get("paths", {})
        
        # Calculate base directory (assume we are in scripts/extraction/extractors)
        base_dir = Path(__file__).resolve().parent.parent.parent.parent
        
        hf_home = str(base_dir / paths.get("hf_home", "models/huggingface"))
        docling_home = str(base_dir / paths.get("docling_home", "models/docling"))
        rapidocr_home = str(base_dir / paths.get("rapidocr_home", "models/rapidocr"))
        
        # Must set environment variables before importing docling or torch
        os.environ["HF_HOME"] = hf_home
        os.environ["TRANSFORMERS_CACHE"] = hf_home
        os.environ["DOCLING_ARTIFACTS_PATH"] = docling_home
        os.environ["RAPIDOCR_CACHE_DIR"] = rapidocr_home
        
        # We explicitly prevent automatic downloading during execution.
        # If the model isn't there, Docling will throw an error, which we catch gracefully.

    def _build_converter(self, device: str):
        docling_config = self.config.get("docling", {})
        pipeline_opts = self._PdfPipelineOptions()

        # Map pipeline feature options
        feature_options = [
            "do_table_structure", "do_ocr", "do_formula_enrichment",
            "do_code_enrichment", "do_picture_classification",
            "do_picture_description", "do_chart_extraction",
            "document_timeout",
        ]
        for key in feature_options:
            if key in docling_config and hasattr(pipeline_opts, key):
                setattr(pipeline_opts, key, docling_config[key])

        # Map targeted preprocessing and memory tuning options
        memory_tuning_options = [
            "images_scale", "queue_max_size", "layout_batch_size",
            "table_batch_size", "ocr_batch_size"
        ]
        for key in memory_tuning_options:
            if key in docling_config and hasattr(pipeline_opts, key):
                setattr(pipeline_opts, key, docling_config[key])

        # Setup Accelerator Options
        accel_config = docling_config.get("accelerator", {})
        pipeline_opts.accelerator_options = self._AcceleratorOptions(
            device=device if device != "auto" else accel_config.get("device", "auto"),
            num_threads=accel_config.get("num_threads", 4)
        )

        # Setup Backend Options (especially for docling_parse native memory release)
        backend_opts = None
        if self.backend_choice == "docling_parse":
            release_n = docling_config.get("release_native_memory_every_n_pages", 128)
            backend_opts = self._ThreadedDoclingParseBackendOptions(
                release_native_memory_every_n_pages=release_n
            )

        format_option = self._PdfFormatOption(
            pipeline_options=pipeline_opts,
            backend=self._backend_class,
            backend_options=backend_opts
        )

        return self._DocumentConverter(
            format_options={self._InputFormat.PDF: format_option}
        )

    def _create_cpu_converter(self):
        """Create a CPU-only converter for OOM fallback. Lazy initialization."""
        if self._cpu_converter is not None:
            return self._cpu_converter

        self.logger.info("Creating CPU-only fallback converter...")
        self._cpu_converter = self._build_converter(device="cpu")
        return self._cpu_converter

    def _log_pre_extraction_diagnostics(self, pdf_path: Path):
        docling_config = self.config.get("docling", {})
        self.logger.info(
            f"Docling Diagnostics PRE-Extraction for {pdf_path.name}:\n"
            f"  Backend: {self.backend_choice}\n"
            f"  queue_max_size: {docling_config.get('queue_max_size', 100)}\n"
            f"  images_scale: {docling_config.get('images_scale', 2.0)}\n"
            f"  layout_batch_size: {docling_config.get('layout_batch_size', 4)}\n"
            f"  table_batch_size: {docling_config.get('table_batch_size', 4)}\n"
            f"  do_ocr: {docling_config.get('do_ocr', True)}\n"
            f"  release_native_memory_every_n_pages: {docling_config.get('release_native_memory_every_n_pages', 'N/A')}\n"
            f"  Initial RAM: {_get_ram_usage_mb():.1f} MB | Initial Peak VRAM: {_get_vram_usage_mb():.1f} MB"
        )

    def _log_post_extraction_diagnostics(self, duration: float, num_pages: int, mode: str):
        self.logger.info(
            f"Docling Diagnostics POST-Extraction:\n"
            f"  Mode: {mode}\n"
            f"  Pages processed: {num_pages}\n"
            f"  Execution time: {duration:.1f}s\n"
            f"  Peak RAM usage: {_get_ram_usage_mb():.1f} MB\n"
            f"  Peak VRAM usage: {_get_vram_usage_mb():.1f} MB"
        )

    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        self.logger.info(f"Docling: Starting extraction for {pdf_path.name}")

        if not self._installed:
            return ExtractionResult(
                extractor_name="docling", success=False, data=None, confidence=0.0,
                failure_category=FailureCategory.PARSER_FAILURE,
                errors=["Docling not installed or dependency failed."]
            )

        self._log_pre_extraction_diagnostics(pdf_path)

        # Reset VRAM tracker if CUDA is available
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

        start_time = time.time()

        try:
            result = self._converter.convert(str(pdf_path))
            native_doc = result.document
            duration = time.time() - start_time
            num_pages = len(native_doc.pages) if hasattr(native_doc, 'pages') else 0

            self._log_post_extraction_diagnostics(duration, num_pages, "primary")
            self.logger.info(f"Docling: Extraction complete in {duration:.1f}s for {pdf_path.name}")
            return ExtractionResult(
                extractor_name="docling", success=True, data=native_doc, confidence=1.0,
                metadata={"mode": "primary"},
                duration_seconds=duration,
            )

        except Exception as primary_err:
            # Check for Missing Offline Model
            err_str = str(primary_err).lower()
            if "not found" in err_str or "download" in err_str or "huggingface" in err_str or "repo_id" in err_str or "safetensors" in err_str or "missing" in err_str:
                self.logger.error("="*60)
                self.logger.error("OFFLINE MODEL MISSING")
                self.logger.error(f"Docling attempted to use a model that is not cached: {primary_err}")
                self.logger.error("Please run the model downloader script:")
                self.logger.error("  python scripts/setup/download_models.py")
                self.logger.error("="*60)
                return ExtractionResult(
                    extractor_name="docling", success=False, data=None, confidence=0.0,
                    failure_category=FailureCategory.PARSER_FAILURE,
                    errors=[f"Offline model missing: {primary_err}"], duration_seconds=time.time() - start_time,
                )
                
            # Check for CUDA OOM specifically
            is_cuda_oom = False
            try:
                import torch
                if isinstance(primary_err, torch.cuda.OutOfMemoryError):
                    is_cuda_oom = True
                elif "CUDA out of memory" in str(primary_err) or "OutOfMemoryError" in str(primary_err):
                    is_cuda_oom = True
            except ImportError:
                pass

            if is_cuda_oom:
                self.logger.warning(f"CUDA OOM on {pdf_path.name}. Retrying on CPU...")
                try:
                    import torch
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                except Exception:
                    pass

                try:
                    cpu_converter = self._create_cpu_converter()
                    result = cpu_converter.convert(str(pdf_path))
                    native_doc = result.document
                    duration = time.time() - start_time
                    num_pages = len(native_doc.pages) if hasattr(native_doc, 'pages') else 0

                    self._log_post_extraction_diagnostics(duration, num_pages, "cpu_fallback")
                    self.logger.info(f"Docling: CPU fallback succeeded in {duration:.1f}s for {pdf_path.name}")
                    return ExtractionResult(
                        extractor_name="docling", success=True, data=native_doc, confidence=0.9,
                        metadata={"mode": "cpu_fallback"},
                        duration_seconds=duration,
                    )
                except Exception as cpu_err:
                    duration = time.time() - start_time
                    err_msg = f"Docling CPU fallback also failed on {pdf_path.name}: {cpu_err}"
                    self.logger.error(err_msg)
                    return ExtractionResult(
                        extractor_name="docling", success=False, data=None, confidence=0.0,
                        failure_category=FailureCategory.CPU_MEMORY,
                        errors=[err_msg], duration_seconds=duration,
                    )
            else:
                duration = time.time() - start_time
                err_msg = f"Docling failed on {pdf_path.name}: {primary_err}"
                self.logger.error(err_msg)
                self.logger.debug(traceback.format_exc())

                if "password" in err_str or "encrypted" in err_str:
                    category = FailureCategory.INVALID_PDF
                elif "timeout" in err_str:
                    category = FailureCategory.TIMEOUT
                elif "bad_alloc" in err_str:
                    category = FailureCategory.CPU_MEMORY
                else:
                    category = FailureCategory.PARSER_FAILURE

                return ExtractionResult(
                    extractor_name="docling", success=False, data=None, confidence=0.0,
                    failure_category=category,
                    errors=[err_msg], duration_seconds=duration,
                )
