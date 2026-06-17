#!/usr/bin/env python3
"""
QuantumLM Chunked Docling Extractor

Implements the Chunked Extraction Architecture to protect against native C++ 
memory leaks (std::bad_alloc) during high-throughput PDF processing.
"""

import os
import gc
import time
import json
import logging
import psutil
from pathlib import Path

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import pypdfium2 as pdfium
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat

from models.extraction_result import ExtractionResult, FailureCategory
from .base_extractor import BaseExtractor
from .chunk_merge import merge_docling_documents

class ChunkedDoclingExtractor(BaseExtractor):
    def __init__(self, config: dict):
        super().__init__(config)
        self.config = config
        self.docling_cfg = config.get("docling", {})
        self.chunk_cfg = self.docling_cfg.get("chunking", {})
        
        # Chunking Params
        self.initial_chunk_size = self.chunk_cfg.get("initial_chunk_size", 10)
        self.adaptive_backoff = self.chunk_cfg.get("adaptive_backoff", [5, 2, 1])
        self.lifecycle = self.chunk_cfg.get("converter_lifecycle", "recreate_per_chunk")
        self.retry_failed = self.chunk_cfg.get("retry_failed_chunks", True)
        self.checkpoint_interval = self.chunk_cfg.get("checkpoint_interval", 1)
        self.memory_cleanup = self.chunk_cfg.get("memory_cleanup", True)
        
        # Pipeline setup
        self.pipeline_opts = PdfPipelineOptions()
        self.pipeline_opts.do_ocr = self.docling_cfg.get("do_ocr", False)
        self.pipeline_opts.do_table_structure = self.docling_cfg.get("do_table_structure", True)
        self.pipeline_opts.images_scale = self.docling_cfg.get("images_scale", 1.0)
        
        # Instantiate reusable converter if mode is "reuse"
        self.reusable_converter = None
        if self.lifecycle == "reuse":
            self.reusable_converter = self._create_converter()

    def _create_converter(self) -> DocumentConverter:
        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=self.pipeline_opts)
            }
        )

    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        """
        Executes chunked extraction with adaptive backoff and merging.
        Returns an ExtractionResult exactly like the original DoclingExtractor.
        """
        doc_id = pdf_path.stem
        out_path = Path(self.config["paths"]["reports_dir"]) # Assuming reports or log dir from context/config if needed
        out_path.mkdir(parents=True, exist_ok=True)
        
        # 1. Total Pages
        try:
            pdf = pdfium.PdfDocument(str(pdf_path))
            total_pages = len(pdf)
            pdf.close()
        except Exception as e:
            logging.error(f"[{doc_id}] Failed to read total pages: {e}")
            return None

        logging.info(f"[{doc_id}] Starting Chunked Extraction ({total_pages} pages)")
        
        current_page = 1
        chunk_docs = []
        stats = []
        
        # 2. Main Chunking Loop
        while current_page <= total_pages:
            chunk_success = False
            chunk_doc = None
            
            chunk_sizes_to_try = [self.initial_chunk_size] + self.adaptive_backoff
            
            for attempt_idx, chunk_size in enumerate(chunk_sizes_to_try):
                end_page = min(current_page + chunk_size - 1, total_pages)
                logging.info(f"[{doc_id}] Processing pages {current_page}-{end_page} (size: {chunk_size}, mode: {self.lifecycle})")
                
                start_time = time.time()
                ram_before = self._get_ram()
                vram_before = self._get_vram()
                
                converter = self.reusable_converter if self.lifecycle == "reuse" else self._create_converter()
                
                try:
                    res = converter.convert(str(pdf_path), page_range=(current_page, end_page))
                    chunk_doc = res.document
                    chunk_success = True
                except Exception as e:
                    logging.warning(f"[{doc_id}] Chunk {current_page}-{end_page} failed: {e}")
                    chunk_success = False
                    
                duration = time.time() - start_time
                ram_after = self._get_ram()
                vram_peak = self._get_vram()
                
                # Cleanup
                if self.lifecycle == "recreate_per_chunk":
                    del converter
                    
                if self.memory_cleanup:
                    self._force_cleanup()
                
                stats.append({
                    "chunk_range": f"{current_page}-{end_page}",
                    "success": chunk_success,
                    "time": duration,
                    "ram_before_mb": ram_before,
                    "ram_after_mb": ram_after,
                    "vram_peak_mb": vram_peak,
                    "chunk_size_attempted": chunk_size
                })
                
                if chunk_success:
                    chunk_docs.append(chunk_doc)
                    current_page = end_page + 1
                    break # Success! Break out of adaptive backoff loop
                else:
                    if not self.retry_failed:
                        break # Stop backoff if retries disabled
                        
            if not chunk_success:
                logging.error(f"[{doc_id}] Chunk starting at {current_page} failed completely after all backoffs. Skipping page {current_page}.")
                # Skip the problematic page to prevent total document failure
                current_page += 1
                
        # 3. Merging
        logging.info(f"[{doc_id}] Merging {len(chunk_docs)} successful chunks...")
        merged_doc = merge_docling_documents(chunk_docs)
        
        # 4. Save diagnostics
        stats_file = out_path / f"{doc_id}_chunk_statistics.json"
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
            
        logging.info(f"[{doc_id}] Chunked extraction finished. Diagnostics saved to {stats_file.name}")
        
        if merged_doc:
            return ExtractionResult(
                extractor_name="docling_chunked", 
                success=True, 
                data=merged_doc, 
                confidence=1.0,
                metadata={"mode": "chunked", "chunks_merged": len(chunk_docs)},
                duration_seconds=sum(s["time"] for s in stats)
            )
            
        return ExtractionResult(
            extractor_name="docling_chunked", 
            success=False, 
            data=None, 
            confidence=0.0,
            failure_category=FailureCategory.PARSER_FAILURE,
            errors=[f"Failed to extract any chunks for {doc_id}"], 
            duration_seconds=sum(s["time"] for s in stats)
        )

    def _get_ram(self) -> float:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        
    def _get_vram(self) -> float:
        if HAS_TORCH and torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
        return 0.0
        
    def _force_cleanup(self):
        gc.collect()
        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
