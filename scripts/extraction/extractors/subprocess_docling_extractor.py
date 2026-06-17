#!/usr/bin/env python3
"""
QuantumLM Subprocess Docling Extractor — Production v3

Memory-safe, validated, resumable extraction using subprocess isolation.
Each page-range chunk is extracted in a separate Python process for full
OS-level memory reclamation. Every chunk is validated before merge.
Recovery is automatic for failed pages.

Architecture:
  1. Split PDF into page-range chunks
  2. For each chunk: spawn subprocess -> validate output -> mark state
  3. Failed chunks trigger automatic recovery (smaller size, CPU, alt backend)
  4. Only validated chunks enter the merge
  5. Merged document is structurally validated before returning
  6. State file survives crashes for full resume

This extractor NEVER imports docling or torch. Those live only in the worker.
"""

import os
import gc
import sys
import json
import time
import logging
import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import pypdfium2 as pdfium
from docling_core.types.doc.document import DoclingDocument

from models.extraction_result import ExtractionResult, FailureCategory
from .base_extractor import BaseExtractor
from .chunk_merge import merge_docling_documents
from scripts.extraction.document_state import (
    DocumentStateManager, DocumentState, ChunkState, PageState
)
from scripts.extraction.extraction_validator import ExtractionValidator


class SubprocessDoclingExtractor(BaseExtractor):

    def __init__(self, config: dict):
        super().__init__(config)
        self.config = config
        self.docling_cfg = config.get("docling", {})
        self.chunk_cfg = self.docling_cfg.get("chunking", {})
        self.val_cfg = config.get("validation", {})
        self.recovery_cfg = self.val_cfg.get("recovery", {})

        # Chunking parameters
        self.initial_chunk_size = self.chunk_cfg.get("initial_chunk_size", 5)
        self.adaptive_backoff = self.chunk_cfg.get("adaptive_backoff", [3, 2, 1])
        self.retry_failed = self.chunk_cfg.get("retry_failed_chunks", True)

        # Pipeline options (forwarded to subprocess as strings)
        self.do_ocr = str(self.docling_cfg.get("do_ocr", False)).lower()
        self.do_table_structure = str(self.docling_cfg.get("do_table_structure", True)).lower()
        self.images_scale = self.docling_cfg.get("images_scale", 1.0)
        self.backend = self.docling_cfg.get("backend", "docling_parse")

        # Worker script path
        self.worker_script = Path(__file__).parent / "subprocess_chunk_worker.py"

        # Subprocess timeout (seconds)
        self.subprocess_timeout = self.docling_cfg.get("document_timeout", 600)
        self.cpu_timeout_multiplier = self.recovery_cfg.get("cpu_timeout_multiplier", 2.0)

        # Debug mode
        self.keep_debug_files = self.chunk_cfg.get("keep_debug_files", False)

        # Max retries per chunk
        self.max_retries = self.recovery_cfg.get("max_retries_per_chunk", 5)

        # Recovery strategies
        self.retry_strategies = self.recovery_cfg.get("retry_strategies", [
            "same_config", "smaller_chunk", "single_page", "cpu_mode", "alternative_backend"
        ])

        # Offline model paths
        paths_cfg = config.get("paths", {})
        self.model_env = {}
        if paths_cfg.get("hf_home"):
            self.model_env["HF_HOME"] = str(Path(paths_cfg["hf_home"]).resolve())
            self.model_env["TRANSFORMERS_OFFLINE"] = "1"
            self.model_env["HF_HUB_OFFLINE"] = "1"
        if paths_cfg.get("docling_home"):
            self.model_env["DOCLING_ARTIFACTS_PATH"] = str(Path(paths_cfg["docling_home"]).resolve())
        if paths_cfg.get("rapidocr_home"):
            self.model_env["RAPIDOCR_CACHE_DIR"] = str(Path(paths_cfg["rapidocr_home"]).resolve())

        # State manager
        state_dir = Path(paths_cfg.get("state_dir", "quantum_corpus/processed/state"))
        self.state_mgr = DocumentStateManager(state_dir)

        # Validator
        self.validator = ExtractionValidator(config)

    def _build_subprocess_env(self, force_cpu: bool = False) -> dict:
        """Build environment for subprocess."""
        env = os.environ.copy()
        env.update(self.model_env)
        if force_cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    def _build_worker_cmd(self, pdf_path: str, start_page: int, end_page: int,
                          output_file: str, backend: str = None,
                          force_cpu: bool = False) -> List[str]:
        """Build the subprocess command line."""
        cmd = [
            sys.executable,
            str(self.worker_script),
            "--pdf", str(pdf_path),
            "--start-page", str(start_page),
            "--end-page", str(end_page),
            "--output", str(output_file),
            "--do-ocr", self.do_ocr,
            "--do-table-structure", self.do_table_structure,
            "--images-scale", str(self.images_scale),
        ]
        if backend:
            cmd.extend(["--backend", backend])
        return cmd

    def _run_chunk_subprocess(self, pdf_path: Path, start_page: int, end_page: int,
                              output_file: Path, strategy: str,
                              state: DocumentState) -> ChunkState:
        """
        Execute a single chunk extraction as a subprocess.
        Returns a populated ChunkState.
        """
        chunk_id = f"chunk_{start_page}_{end_page}"
        cs = ChunkState(chunk_id, start_page, end_page)
        cs.strategy = strategy

        # Determine backend and CPU mode from strategy
        backend = self.backend
        force_cpu = False
        timeout = self.subprocess_timeout

        if strategy == "cpu_mode":
            force_cpu = True
            timeout = int(self.subprocess_timeout * self.cpu_timeout_multiplier)
        elif strategy == "alternative_backend":
            backend = "pypdfium2" if self.backend == "docling_parse" else "docling_parse"

        env = self._build_subprocess_env(force_cpu=force_cpu)
        cmd = self._build_worker_cmd(
            str(pdf_path), start_page, end_page,
            str(output_file), backend=backend, force_cpu=force_cpu
        )

        # Mark pages as extracting in state
        state.mark_pages_extracting(start_page, end_page, chunk_id)
        self.state_mgr.save(state)

        self.logger.info(
            f"[{state.document_id}] Subprocess: pages {start_page}-{end_page} "
            f"(strategy={strategy}, backend={backend}, cpu_only={force_cpu}, timeout={timeout}s)"
        )

        start_time = time.time()

        try:
            proc = subprocess.run(
                cmd,
                timeout=timeout,
                capture_output=True,
                text=True,
                env=env,
            )
            cs.exit_code = proc.returncode
            cs.error = proc.stderr[-500:] if proc.stderr else None
        except subprocess.TimeoutExpired:
            cs.exit_code = -1
            cs.error = f"TimeoutExpired after {timeout}s"
            self.logger.warning(f"[{state.document_id}] Chunk {chunk_id} TIMEOUT")
        except Exception as e:
            cs.exit_code = -2
            cs.error = str(e)
            self.logger.error(f"[{state.document_id}] Chunk {chunk_id} EXCEPTION: {e}")

        cs.duration_seconds = round(time.time() - start_time, 2)
        cs.timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        # Check status file written by worker
        status_file = Path(str(output_file) + ".status")
        if cs.exit_code == 0 and status_file.exists():
            try:
                with open(status_file, "r") as f:
                    worker_status = json.load(f)
                if worker_status.get("success"):
                    cs.status = ChunkState.STATUS_EXTRACTED
                    cs.output_file = str(output_file)
                else:
                    cs.status = ChunkState.STATUS_FAILED
                    cs.error = worker_status.get("error", cs.error)
            except Exception:
                cs.status = ChunkState.STATUS_FAILED
        else:
            cs.status = ChunkState.STATUS_FAILED

        return cs

    def _validate_chunk(self, cs: ChunkState, state: DocumentState) -> bool:
        """
        Validate an extracted chunk. Returns True if validation passes.
        Updates ChunkState and PageState accordingly.
        """
        if cs.status != ChunkState.STATUS_EXTRACTED or not cs.output_file:
            return False

        output_path = Path(cs.output_file)
        if not output_path.exists():
            cs.status = ChunkState.STATUS_FAILED
            cs.error = "Output file missing after extraction"
            return False

        val_result = self.validator.validate_chunk_from_file(
            output_path, cs.start_page, cs.end_page
        )

        cs.pages_extracted = val_result.pages_found
        cs.pages_missing = val_result.pages_missing
        cs.validation_passed = val_result.passed

        if val_result.passed:
            cs.status = ChunkState.STATUS_VALIDATED
            state.mark_pages_extracted(val_result.pages_found, cs.chunk_id)
            state.mark_pages_validated(val_result.pages_found)
            self.logger.info(
                f"[{state.document_id}] Chunk {cs.chunk_id} VALIDATED: "
                f"pages={val_result.pages_found}, items={val_result.body_item_count}"
            )
            return True
        else:
            cs.status = ChunkState.STATUS_FAILED
            cs.error = "; ".join(val_result.errors)
            state.mark_pages_failed(val_result.pages_missing, cs.error)
            self.logger.warning(
                f"[{state.document_id}] Chunk {cs.chunk_id} VALIDATION FAILED: "
                f"missing={val_result.pages_missing}, errors={val_result.errors}"
            )
            return False

    def _get_recovery_strategy(self, attempt: int) -> Optional[str]:
        """Return the recovery strategy for the given attempt index."""
        if attempt < len(self.retry_strategies):
            return self.retry_strategies[attempt]
        return None

    def _get_chunk_size_for_strategy(self, strategy: str, original_size: int) -> int:
        """Return chunk size based on recovery strategy."""
        if strategy == "smaller_chunk":
            return max(1, original_size // 2)
        elif strategy in ("single_page", "cpu_mode", "alternative_backend"):
            return 1
        return original_size

    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        doc_id = pdf_path.stem
        total_start = time.time()

        # 1. Get total pages
        try:
            pdf = pdfium.PdfDocument(str(pdf_path))
            total_pages = len(pdf)
            pdf.close()
        except Exception as e:
            self.logger.error(f"[{doc_id}] Cannot read PDF: {e}")
            return ExtractionResult(
                extractor_name="docling_subprocess",
                success=False, data=None, confidence=0.0,
                failure_category=FailureCategory.INVALID_PDF,
                errors=[str(e)]
            )

        # 2. Create or resume state
        state = self.state_mgr.create_or_resume(doc_id, total_pages, str(pdf_path))
        chunk_dir = self.state_mgr.get_chunk_dir(doc_id)
        reports_dir = self.state_mgr.get_reports_dir(doc_id)

        state.current_status = DocumentState.STATUS_EXTRACTING
        state.started_at = state.started_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.state_mgr.save(state)

        self.logger.info(
            f"[{doc_id}] Production Extraction: {total_pages} pages, "
            f"chunk_size={self.initial_chunk_size}, "
            f"pending={len(state.get_pending_pages())} pages"
        )

        # 3. Main extraction loop — process pending pages in chunks
        pending = state.get_pending_pages()
        validated_chunks: List[ChunkState] = []

        # Also collect previously validated chunks from resumed state
        for cs in state.chunks.values():
            if cs.validation_passed and cs.output_file and Path(cs.output_file).exists():
                validated_chunks.append(cs)

        while pending:
            # Take the next contiguous range
            current_page = pending[0]
            chunk_size = self.initial_chunk_size
            end_page = min(current_page + chunk_size - 1, total_pages)

            # Shrink to only cover pending pages in this range
            end_page = min(end_page, pending[min(chunk_size - 1, len(pending) - 1)])

            chunk_success = False

            for attempt in range(self.max_retries):
                strategy = self._get_recovery_strategy(attempt)
                if strategy is None:
                    break

                # Adjust chunk size for recovery strategies
                effective_size = self._get_chunk_size_for_strategy(strategy, chunk_size)
                effective_end = min(current_page + effective_size - 1, total_pages)

                output_file = chunk_dir / f"chunk_{current_page}_{effective_end}.json"
                status_file = Path(str(output_file) + ".status")

                # Check if this exact chunk was already validated (resume)
                existing_key = f"chunk_{current_page}_{effective_end}"
                if existing_key in state.chunks:
                    existing_cs = state.chunks[existing_key]
                    if existing_cs.validation_passed and output_file.exists():
                        self.logger.info(f"[{doc_id}] Resuming: {existing_key} already validated")
                        chunk_success = True
                        break

                # Execute chunk
                cs = self._run_chunk_subprocess(
                    pdf_path, current_page, effective_end,
                    output_file, strategy, state
                )
                cs.attempt = attempt + 1

                # Record in state
                chunk_key = f"{cs.chunk_id}_attempt{cs.attempt}"
                state.chunks[chunk_key] = cs

                # Validate chunk
                if self._validate_chunk(cs, state):
                    validated_chunks.append(cs)
                    chunk_success = True
                    state.chunks[cs.chunk_id] = cs  # Store validated version
                    self.state_mgr.save(state)
                    break
                else:
                    # Record retry
                    state.retry_history.append({
                        "chunk_id": cs.chunk_id,
                        "attempt": cs.attempt,
                        "strategy": strategy,
                        "error": cs.error,
                        "timestamp": cs.timestamp,
                    })
                    self.state_mgr.save(state)

            if chunk_success:
                # Remove validated pages from pending
                cs_final = validated_chunks[-1]
                for p in range(cs_final.start_page, cs_final.end_page + 1):
                    if p in pending:
                        pending.remove(p)
            else:
                # All retries exhausted for this page range
                self.logger.error(
                    f"[{doc_id}] EXHAUSTED all retries for pages {current_page}-{end_page}. "
                    f"Marking as failed."
                )
                for p in range(current_page, min(end_page, current_page + chunk_size - 1) + 1):
                    if p in pending:
                        pending.remove(p)
                state.mark_pages_failed(
                    list(range(current_page, min(end_page, current_page + chunk_size - 1) + 1)),
                    "All retry strategies exhausted"
                )
                self.state_mgr.save(state)

        # 4. Streaming merge of validated chunks (sorted by start page)
        validated_chunks_sorted = sorted(
            [cs for cs in validated_chunks if cs.output_file and Path(cs.output_file).exists()],
            key=lambda cs: cs.start_page
        )

        # Deduplicate by page range (keep latest validated)
        seen_ranges = set()
        unique_chunks = []
        for cs in validated_chunks_sorted:
            key = (cs.start_page, cs.end_page)
            if key not in seen_ranges:
                seen_ranges.add(key)
                unique_chunks.append(cs)

        self.logger.info(f"[{doc_id}] Streaming merge of {len(unique_chunks)} validated chunks...")
        merged_doc = None

        for cs in unique_chunks:
            try:
                chunk_doc = DoclingDocument.load_from_json(cs.output_file)
            except Exception as e:
                self.logger.error(f"[{doc_id}] Failed to load {cs.chunk_id}: {e}")
                continue

            if merged_doc is None:
                merged_doc = chunk_doc
            else:
                merged_doc = merge_docling_documents([merged_doc, chunk_doc])

            del chunk_doc
            gc.collect()

        if merged_doc is None:
            state.current_status = DocumentState.STATUS_FAILED
            state.completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.state_mgr.save(state)
            return ExtractionResult(
                extractor_name="docling_subprocess",
                success=False, data=None, confidence=0.0,
                failure_category=FailureCategory.PARSER_FAILURE,
                errors=[f"No validated chunks for {doc_id}"],
                duration_seconds=time.time() - total_start,
            )

        # 5. Final structural validation (Phase 9)
        state.current_status = DocumentState.STATUS_VALIDATING
        self.state_mgr.save(state)

        doc_val = self.validator.validate_structure(merged_doc, total_pages, doc_id)
        state.validation = doc_val.to_dict()

        if doc_val.passed:
            state.current_status = DocumentState.STATUS_COMPLETE
            self.logger.info(
                f"[{doc_id}] DOCUMENT VALIDATED: "
                f"pages={len(doc_val.pages_found)}/{total_pages}, "
                f"paragraphs={doc_val.paragraph_count}, "
                f"sections={doc_val.section_count}, "
                f"tables={doc_val.table_count}, "
                f"equations={doc_val.equation_count}"
            )
        else:
            failed_pages = state.get_failed_pages()
            if failed_pages:
                state.current_status = DocumentState.STATUS_PARTIAL
                self.logger.warning(
                    f"[{doc_id}] PARTIAL EXTRACTION: "
                    f"missing pages={doc_val.pages_missing}, "
                    f"errors={doc_val.errors}"
                )
            else:
                state.current_status = DocumentState.STATUS_COMPLETE
                self.logger.warning(
                    f"[{doc_id}] EXTRACTION COMPLETE with warnings: {doc_val.warnings}"
                )

        # 6. Generate reports
        self._write_reports(state, doc_val, reports_dir)

        # 7. Cleanup
        state.completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.state_mgr.save(state)

        if not self.keep_debug_files and doc_val.passed:
            try:
                shutil.rmtree(chunk_dir)
            except Exception:
                pass

        total_duration = time.time() - total_start

        # Determine success: structural validation passed
        success = doc_val.structural_passed
        confidence = 1.0 if doc_val.passed else (0.7 if doc_val.structural_passed else 0.3)

        return ExtractionResult(
            extractor_name="docling_subprocess",
            success=success,
            data=merged_doc,
            confidence=confidence,
            failure_category=FailureCategory.SUCCESS if success else FailureCategory.LOW_QUALITY,
            metadata={
                "mode": "subprocess_v3",
                "chunks_merged": len(unique_chunks),
                "total_pages": total_pages,
                "pages_validated": len([p for p in state.pages.values() if p.verified]),
                "pages_failed": len(state.get_failed_pages()),
                "structural_passed": doc_val.structural_passed,
                "semantic_passed": doc_val.semantic_passed,
            },
            duration_seconds=total_duration,
        )

    def _write_reports(self, state: DocumentState, doc_val, reports_dir: Path):
        """Generate all report files for this document."""
        doc_id = state.document_id

        # validation_report.json
        with open(reports_dir / "validation_report.json", "w", encoding="utf-8") as f:
            json.dump(doc_val.to_dict(), f, indent=2, ensure_ascii=False)

        # retry_report.json
        with open(reports_dir / "retry_report.json", "w", encoding="utf-8") as f:
            json.dump({
                "document_id": doc_id,
                "total_retries": len(state.retry_history),
                "retries": state.retry_history,
            }, f, indent=2, ensure_ascii=False)

        # chunk_statistics.json
        chunk_stats = [cs.to_dict() for cs in state.chunks.values()]
        with open(reports_dir / "chunk_statistics.json", "w", encoding="utf-8") as f:
            json.dump(chunk_stats, f, indent=2, ensure_ascii=False)

        # quality_report.json
        quality = {
            "document_id": doc_id,
            "total_pages": state.total_pages,
            "pages_validated": len([p for p in state.pages.values() if p.verified]),
            "pages_failed": len(state.get_failed_pages()),
            "pages_pending": len(state.get_pending_pages()),
            "overall_progress": state.overall_progress,
            "status": state.current_status,
            "structural_passed": doc_val.structural_passed,
            "semantic_passed": doc_val.semantic_passed,
            "errors": doc_val.errors,
            "warnings": doc_val.warnings,
            "anomalies": doc_val.anomalies,
        }
        with open(reports_dir / "quality_report.json", "w", encoding="utf-8") as f:
            json.dump(quality, f, indent=2, ensure_ascii=False)
