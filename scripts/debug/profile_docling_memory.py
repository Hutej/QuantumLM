#!/usr/bin/env python3
import os
import gc
import sys
import time
import yaml
import psutil
import threading
from pathlib import Path

# Try to import torch for VRAM
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.backend.docling_parse_backend import DoclingParseDocumentBackend
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline, ThreadedPipelineStage, RunContext, PreprocessThreadedStage

# We will subclass StandardPdfPipeline to inject profiling into each stage
profile_records = []
profile_lock = threading.Lock()

def get_ram_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def get_vram_mb():
    if HAS_TORCH and torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0

def get_vram_reserved_mb():
    if HAS_TORCH and torch.cuda.is_available():
        return torch.cuda.memory_reserved() / (1024 * 1024)
    return 0.0

class ProfilingWrapper:
    def __init__(self, name, model):
        self.name = name
        self.model = model

    def __call__(self, conv_res, pages):
        ram_before = get_ram_mb()
        vram_before = get_vram_mb()
        start_t = time.time()
        
        result = list(self.model(conv_res, pages))
        
        dur = time.time() - start_t
        ram_after = get_ram_mb()
        vram_after = get_vram_mb()
        
        with profile_lock:
            for p in pages:
                profile_records.append({
                    "page_no": p.page_no,
                    "stage": self.name,
                    "ram_before": ram_before,
                    "ram_after": ram_after,
                    "vram_before": vram_before,
                    "vram_after": vram_after,
                    "duration": dur,
                    "image_size": p.size.width * p.size.height if getattr(p, "size", None) else 0
                })
        return result

class ProfilingStandardPdfPipeline(StandardPdfPipeline):
    def _create_run_ctx(self) -> RunContext:
        ctx = super()._create_run_ctx()
        # Wrap the models in the stages
        for stage in ctx.stages:
            stage.model = ProfilingWrapper(stage.name, stage.model)
        return ctx

def enforce_offline_mode(config: dict):
    paths = config.get("paths", {})
    base_dir = Path(__file__).resolve().parent.parent.parent
    hf_home = str(base_dir / paths.get("hf_home", "models/huggingface"))
    docling_home = str(base_dir / paths.get("docling_home", "models/docling"))
    rapidocr_home = str(base_dir / paths.get("rapidocr_home", "models/rapidocr"))
    os.environ["HF_HOME"] = hf_home
    os.environ["TRANSFORMERS_CACHE"] = hf_home
    os.environ["DOCLING_ARTIFACTS_PATH"] = docling_home
    os.environ["RAPIDOCR_CACHE_DIR"] = rapidocr_home

def main():
    if len(sys.argv) < 2:
        print("Usage: python profile_docling_memory.py <pdf_path>")
        sys.exit(1)
        
    pdf_path = Path(sys.argv[1])
    
    with open("config/extraction.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        
    enforce_offline_mode(config)
    docling_config = config.get("docling", {})
    
    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_formula_enrichment = docling_config.get("do_formula_enrichment", True)
    pipeline_opts.do_table_structure = docling_config.get("do_table_structure", True)
    
    accel_config = docling_config.get("accelerator", {})
    pipeline_opts.accelerator_options = AcceleratorOptions(
        device=accel_config.get("device", "auto"),
        num_threads=accel_config.get("num_threads", 4)
    )
    
    # We substitute standard pipeline with our profiling one
    # Note: DocumentConverter uses _pipeline_class map, but we can override it via a Custom Pipeline
    format_option = PdfFormatOption(
        pipeline_cls=ProfilingStandardPdfPipeline,
        pipeline_options=pipeline_opts,
        backend=DoclingParseDocumentBackend
    )
    
    converter = DocumentConverter(format_options={InputFormat.PDF: format_option})
    
    print(f"Starting conversion of {pdf_path.name}...")
    try:
        converter.convert(str(pdf_path))
    except Exception as e:
        print(f"Conversion failed or stopped: {e}")
        
    # Write output
    import csv
    with open("memory_profile.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "page_no", "stage", "ram_before", "ram_after", "vram_before", "vram_after", "duration", "image_size"
        ])
        writer.writeheader()
        for r in profile_records:
            writer.writerow(r)
            
    with open("memory_profile.md", "w", encoding="utf-8") as f:
        f.write("# Memory Profiling Results\n\n")
        f.write("Data has been recorded to `memory_profile.csv`.\n")

if __name__ == "__main__":
    main()
