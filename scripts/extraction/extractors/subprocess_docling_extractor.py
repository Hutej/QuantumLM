#!/usr/bin/env python3
"""
QuantumLM Subprocess Docling Extractor — Production v3.1 (Optimized)

Performance optimization: ONE worker per document instead of one per chunk.
Models loaded once. PDF opened once. Merge inside worker.

Architecture:
  Phase 1 (Primary): subprocess_document_worker.py
    - Loads models once, processes all chunks, merges internally
    - Handles adaptive backoff (5→3→2→1) inside the worker
    - Writes final merged JSON + status file

  Phase 2 (Recovery): subprocess_chunk_worker.py
    - Only used for pages that failed ALL internal retries
    - Separate process with different settings (CPU mode, alt backend)
    - Results merged into the primary output by the parent

Memory safety preserved: worker exits after each document → OS reclaims all.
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
from typing import List, Optional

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

        # Chunking
        self.initial_chunk_size = self.chunk_cfg.get("initial_chunk_size", 5)
        self.adaptive_backoff = self.chunk_cfg.get("adaptive_backoff", [3, 2, 1])

        # Pipeline options
        self.do_ocr = str(self.docling_cfg.get("do_ocr", False)).lower()
        self.do_table_structure = str(self.docling_cfg.get("do_table_structure", True)).lower()
        self.images_scale = self.docling_cfg.get("images_scale", 1.0)
        self.backend = self.docling_cfg.get("backend", "docling_parse")

        # Worker scripts
        self.document_worker = Path(__file__).parent / "subprocess_document_worker.py"
        self.chunk_worker = Path(__file__).parent / "subprocess_chunk_worker.py"

        # Timeouts
        self.subprocess_timeout = self.docling_cfg.get("document_timeout", 600)
        self.cpu_timeout_multiplier = self.recovery_cfg.get("cpu_timeout_multiplier", 2.0)

        # Debug / cleanup
        self.keep_debug_files = self.chunk_cfg.get("keep_debug_files", False)

        # Recovery
        self.max_recovery_retries = self.recovery_cfg.get("max_retries_per_chunk", 5)
        self.recovery_strategies = self.recovery_cfg.get("retry_strategies", [
            "same_config", "smaller_chunk", "single_page", "cpu_mode", "alternative_backend"
        ])
        # Document worker handles first 3 internally; parent handles last 2
        self.parent_recovery_strategies = ["cpu_mode", "alternative_backend"]

        # Model env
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

        # State
        state_dir = Path(paths_cfg.get("state_dir", "quantum_corpus/processed/state"))
        self.state_mgr = DocumentStateManager(state_dir)
        self.validator = ExtractionValidator(config)

    def _build_env(self, force_cpu: bool = False) -> dict:
        env = os.environ.copy()
        env.update(self.model_env)
        if force_cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    # ─────────────────────────────────────────────────────────
    # Phase 1: Document Worker (primary path)
    # ─────────────────────────────────────────────────────────

    def _run_document_worker(self, pdf_path: Path, total_pages: int,
                             output_file: Path, status_file: Path) -> dict:
        cmd = [
            sys.executable, str(self.document_worker),
            "--pdf", str(pdf_path),
            "--total-pages", str(total_pages),
            "--chunk-size", str(self.initial_chunk_size),
            "--adaptive-backoff", ",".join(str(x) for x in self.adaptive_backoff),
            "--output", str(output_file),
            "--status-output", str(status_file),
            "--do-ocr", self.do_ocr,
            "--do-table-structure", self.do_table_structure,
            "--images-scale", str(self.images_scale),
            "--backend", self.backend,
        ]

        # Use unbuffered output to avoid lost stderr
        env = self._build_env(force_cpu=False)
        env["PYTHONUNBUFFERED"] = "1"

        timeout = max(self.subprocess_timeout, total_pages * 60)
        self.logger.info(f"Running document worker (timeout {timeout}s)")
        proc_start = time.time()

        try:
            proc = subprocess.run(
                cmd, timeout=timeout, capture_output=True, text=True,
                env=env,
            )
            proc_duration = time.time() - proc_start
            
            for line in proc.stdout.splitlines():
                if line.strip():
                    self.logger.debug(f"[Worker] {line}")
            if proc.returncode != 0:
                self.logger.warning(
                    f"Document worker exited with code {proc.returncode}. "
                    f"stderr: {(proc.stderr or '')[-300:]}"
                )
        except subprocess.TimeoutExpired:
            self.logger.error(f"Document worker TIMEOUT after {timeout}s")
        except Exception as e:
            self.logger.error(f"Document worker EXCEPTION: {e}")

        # Read status
        if status_file.exists():
            try:
                with open(status_file, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"completed": False, "success": False, "pages_validated": [], "pages_failed": []}

    # ─────────────────────────────────────────────────────────
    # Phase 2: Recovery via chunk workers (for CPU/alt backend)
    # ─────────────────────────────────────────────────────────

    def _run_recovery_chunk(self, pdf_path: Path, page: int,
                            chunk_dir: Path, strategy: str) -> Optional[Path]:
        """Spawn a single-page chunk worker for recovery. Returns output path if success."""
        force_cpu = (strategy == "cpu_mode")
        backend = self.backend
        if strategy == "alternative_backend":
            backend = "pypdfium2" if self.backend == "docling_parse" else "docling_parse"

        timeout = self.subprocess_timeout
        if force_cpu:
            timeout = int(timeout * self.cpu_timeout_multiplier)

        output_file = chunk_dir / f"recovery_{page}_{page}.json"
        status_file = Path(str(output_file) + ".status")

        cmd = [
            sys.executable, str(self.chunk_worker),
            "--pdf", str(pdf_path),
            "--start-page", str(page),
            "--end-page", str(page),
            "--output", str(output_file),
            "--do-ocr", self.do_ocr,
            "--do-table-structure", self.do_table_structure,
            "--images-scale", str(self.images_scale),
            "--backend", backend,
        ]

        self.logger.info(f"Recovery: page {page} (strategy={strategy}, backend={backend}, cpu={force_cpu})")

        try:
            proc = subprocess.run(
                cmd, timeout=timeout, capture_output=True, text=True,
                env=self._build_env(force_cpu=force_cpu),
            )
            if proc.returncode == 0 and status_file.exists():
                with open(status_file, "r") as f:
                    st = json.load(f)
                if st.get("success") and output_file.exists():
                    return output_file
        except Exception as e:
            self.logger.warning(f"Recovery page {page} ({strategy}) failed: {e}")

        return None

    # ─────────────────────────────────────────────────────────
    # Main extract()
    # ─────────────────────────────────────────────────────────

    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        doc_id = pdf_path.stem
        total_start = time.time()

        # 1. Page count
        try:
            pdf = pdfium.PdfDocument(str(pdf_path))
            total_pages = len(pdf)
            pdf.close()
        except Exception as e:
            self.logger.error(f"[{doc_id}] Cannot read PDF: {e}")
            return ExtractionResult(
                extractor_name="docling_subprocess", success=False, data=None,
                confidence=0.0, failure_category=FailureCategory.INVALID_PDF,
                errors=[str(e)],
            )

        # 1.5. OCR Detection
        use_ocr = self.do_ocr.lower() == 'true'
        if not use_ocr:
            try:
                from .ocr_detection import detect_scanned_pdf
                use_ocr = detect_scanned_pdf(str(pdf_path))
            except ImportError:
                pass
        
        # Update the string flag for workers
        self.do_ocr = 'true' if use_ocr else 'false'

        # 2. State
        state = self.state_mgr.create_or_resume(doc_id, total_pages, str(pdf_path))
        work_dir = self.state_mgr.get_chunk_dir(doc_id)
        reports_dir = self.state_mgr.get_reports_dir(doc_id)

        state.current_status = DocumentState.STATUS_EXTRACTING
        state.started_at = state.started_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.state_mgr.save(state)

        output_file = work_dir / "merged_document.json"
        status_file = work_dir / "worker_status.json"

        self.logger.info(f"[{doc_id}] Extraction: {total_pages} pages, chunk_size={self.initial_chunk_size}")

        # 3. Phase 1: Document worker
        worker_status = self._run_document_worker(pdf_path, total_pages, output_file, status_file)

        # Update state from worker results
        for p in worker_status.get("pages_validated", []):
            if p in state.pages:
                state.pages[p].status = PageState.STATUS_VALIDATED
                state.pages[p].verified = True

        failed_pages = sorted(set(worker_status.get("pages_failed", [])))

        for p in failed_pages:
            if p in state.pages:
                state.pages[p].status = PageState.STATUS_FAILED
                state.pages[p].error = "Document worker internal backoff exhausted"

        # Record chunk results in state
        for cr in worker_status.get("chunk_results", []):
            cs = ChunkState(
                f"chunk_{cr['start_page']}_{cr['end_page']}",
                cr["start_page"], cr["end_page"],
            )
            cs.status = ChunkState.STATUS_VALIDATED if cr["success"] else ChunkState.STATUS_FAILED
            cs.duration_seconds = cr.get("duration_seconds", 0)
            cs.pages_extracted = cr.get("pages_found", [])
            cs.pages_missing = cr.get("pages_missing", [])
            cs.validation_passed = cr.get("success", False)
            cs.error = cr.get("error")
            state.chunks[cs.chunk_id] = cs

        self.state_mgr.save(state)

        models_time = worker_status.get("models_load_time", 0)
        self.logger.info(
            f"[{doc_id}] Document worker done: "
            f"{len(worker_status.get('pages_validated', []))} pages OK, "
            f"{len(failed_pages)} failed, models={models_time}s"
        )

        # 4. Phase 2: Recovery for failed pages
        recovery_docs = []
        if failed_pages:
            self.logger.info(f"[{doc_id}] Recovery needed for pages: {failed_pages}")

            for page in failed_pages:
                recovered = False
                for strategy in self.parent_recovery_strategies:
                    recovery_path = self._run_recovery_chunk(pdf_path, page, work_dir, strategy)
                    if recovery_path:
                        try:
                            rec_doc = DoclingDocument.load_from_json(recovery_path)
                            recovery_docs.append(rec_doc)
                            state.pages[page].status = PageState.STATUS_VALIDATED
                            state.pages[page].verified = True
                            state.retry_history.append({
                                "page": page, "strategy": strategy,
                                "success": True,
                                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            })
                            self.logger.info(f"[{doc_id}] Page {page} recovered via {strategy}")
                            recovered = True
                            break
                        except Exception as e:
                            self.logger.warning(f"[{doc_id}] Recovery load failed for page {page}: {e}")

                if not recovered:
                    state.pages[page].error = "All recovery strategies exhausted"
                    state.retry_history.append({
                        "page": page, "strategy": "all_exhausted",
                        "success": False,
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    })

            self.state_mgr.save(state)

        # 5. Load and merge
        merged_doc = None
        if worker_status.get("success") and output_file.exists():
            try:
                merged_doc = DoclingDocument.load_from_json(output_file)
            except Exception as e:
                self.logger.error(f"[{doc_id}] Failed to load merged output: {e}")

        # Merge recovery docs
        if recovery_docs and merged_doc is not None:
            for rec_doc in recovery_docs:
                merged_doc = merge_docling_documents([merged_doc, rec_doc])
                del rec_doc
            gc.collect()
        elif recovery_docs and merged_doc is None:
            # Only recovery succeeded (document worker failed entirely)
            if len(recovery_docs) == 1:
                merged_doc = recovery_docs[0]
            else:
                merged_doc = recovery_docs[0]
                for rec_doc in recovery_docs[1:]:
                    merged_doc = merge_docling_documents([merged_doc, rec_doc])

        if merged_doc is None:
            state.current_status = DocumentState.STATUS_FAILED
            state.completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.state_mgr.save(state)
            return ExtractionResult(
                extractor_name="docling_subprocess", success=False, data=None,
                confidence=0.0, failure_category=FailureCategory.PARSER_FAILURE,
                errors=[f"No extraction output for {doc_id}"],
                duration_seconds=time.time() - total_start,
            )

        # 6. Final validation
        state.current_status = DocumentState.STATUS_VALIDATING
        self.state_mgr.save(state)

        doc_val = self.validator.validate_structure(merged_doc, total_pages, doc_id)
        state.validation = doc_val.to_dict()

        still_failed = state.get_failed_pages()
        if doc_val.passed:
            state.current_status = DocumentState.STATUS_COMPLETE
        elif still_failed:
            state.current_status = DocumentState.STATUS_PARTIAL
        else:
            state.current_status = DocumentState.STATUS_COMPLETE

        self.logger.info(
            f"[{doc_id}] Validation: structural={'PASS' if doc_val.structural_passed else 'FAIL'}, "
            f"semantic={'PASS' if doc_val.semantic_passed else 'FAIL'}, "
            f"pages={len(doc_val.pages_found)}/{total_pages}"
        )

        # 7. Reports
        self._write_reports(state, doc_val, worker_status, reports_dir)

        # 8. Cleanup
        state.completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.state_mgr.save(state)

        if not self.keep_debug_files and doc_val.passed:
            try:
                shutil.rmtree(work_dir)
            except Exception:
                pass

        total_duration = time.time() - total_start
        success = doc_val.structural_passed
        confidence = 1.0 if doc_val.passed else (0.7 if success else 0.3)

        return ExtractionResult(
            extractor_name="docling_subprocess",
            success=success, data=merged_doc, confidence=confidence,
            failure_category=FailureCategory.SUCCESS if success else FailureCategory.LOW_QUALITY,
            metadata={
                "extraction_method": "ocr" if self.do_ocr == 'true' else "native",
                "ocr_used": self.do_ocr == 'true',
                "ocr_backend": "docling_native",
                "parser_version": "v3.1",
                "pipeline_version": "3.0.0",
                "mode": "document_worker_v3.1",
                "total_pages": total_pages,
                "pages_validated": len([p for p in state.pages.values() if p.verified]),
                "pages_failed": len(still_failed),
                "models_load_time": models_time,
                "structural_passed": doc_val.structural_passed,
                "semantic_passed": doc_val.semantic_passed,
            },
            duration_seconds=total_duration,
        )

    def _write_reports(self, state, doc_val, worker_status, reports_dir):
        doc_id = state.document_id

        with open(reports_dir / "validation_report.json", "w", encoding="utf-8") as f:
            json.dump(doc_val.to_dict(), f, indent=2, ensure_ascii=False)

        with open(reports_dir / "retry_report.json", "w", encoding="utf-8") as f:
            json.dump({
                "document_id": doc_id,
                "total_retries": len(state.retry_history),
                "retries": state.retry_history,
            }, f, indent=2, ensure_ascii=False)

        with open(reports_dir / "chunk_statistics.json", "w", encoding="utf-8") as f:
            json.dump(worker_status.get("chunk_results", []), f, indent=2, ensure_ascii=False)

        with open(reports_dir / "quality_report.json", "w", encoding="utf-8") as f:
            json.dump({
                "document_id": doc_id,
                "total_pages": state.total_pages,
                "pages_validated": len([p for p in state.pages.values() if p.verified]),
                "pages_failed": len(state.get_failed_pages()),
                "overall_progress": state.overall_progress,
                "status": state.current_status,
                "models_load_time": worker_status.get("models_load_time", 0),
                "structural_passed": doc_val.structural_passed,
                "semantic_passed": doc_val.semantic_passed,
                "errors": doc_val.errors,
                "warnings": doc_val.warnings,
            }, f, indent=2, ensure_ascii=False)
