#!/usr/bin/env python3
"""
QuantumLM Document State Manager

Authoritative state tracking for every document in the extraction pipeline.
All state is persisted as JSON on disk. Console logs are secondary — the state
file is the single source of truth for resume, retry, and recovery decisions.

State file: <state_dir>/<document_id>/document_state.json

Survives:
  - Power loss (atomic writes via tmp + rename)
  - OS restart
  - GPU/parser crashes
  - Interrupted extraction
"""

import json
import time
import os
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any


class PageState:
    """Tracks the extraction state of a single page."""
    STATUS_PENDING = "pending"
    STATUS_EXTRACTING = "extracting"
    STATUS_EXTRACTED = "extracted"
    STATUS_VALIDATED = "validated"
    STATUS_FAILED = "failed"
    STATUS_SKIPPED = "skipped"

    def __init__(self, page_no: int):
        self.page_no = page_no
        self.status = self.STATUS_PENDING
        self.attempts = 0
        self.chunk_id: Optional[str] = None
        self.parser: str = "docling"
        self.verified: bool = False
        self.error: Optional[str] = None
        self.last_attempt_time: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "page_no": self.page_no,
            "status": self.status,
            "attempts": self.attempts,
            "chunk_id": self.chunk_id,
            "parser": self.parser,
            "verified": self.verified,
            "error": self.error,
            "last_attempt_time": self.last_attempt_time,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PageState":
        ps = cls(d["page_no"])
        ps.status = d.get("status", cls.STATUS_PENDING)
        ps.attempts = d.get("attempts", 0)
        ps.chunk_id = d.get("chunk_id")
        ps.parser = d.get("parser", "docling")
        ps.verified = d.get("verified", False)
        ps.error = d.get("error")
        ps.last_attempt_time = d.get("last_attempt_time")
        return ps


class ChunkState:
    """Tracks the extraction state of a single chunk."""
    STATUS_PENDING = "pending"
    STATUS_RUNNING = "running"
    STATUS_EXTRACTED = "extracted"
    STATUS_VALIDATED = "validated"
    STATUS_FAILED = "failed"

    def __init__(self, chunk_id: str, start_page: int, end_page: int):
        self.chunk_id = chunk_id
        self.start_page = start_page
        self.end_page = end_page
        self.status = self.STATUS_PENDING
        self.attempt = 0
        self.chunk_size: int = end_page - start_page + 1
        self.strategy: str = "same_config"
        self.parser: str = "docling"
        self.duration_seconds: float = 0.0
        self.exit_code: Optional[int] = None
        self.error: Optional[str] = None
        self.output_file: Optional[str] = None
        self.pages_extracted: List[int] = []
        self.pages_missing: List[int] = []
        self.validation_passed: bool = False
        self.timestamp: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "status": self.status,
            "attempt": self.attempt,
            "chunk_size": self.chunk_size,
            "strategy": self.strategy,
            "parser": self.parser,
            "duration_seconds": self.duration_seconds,
            "exit_code": self.exit_code,
            "error": self.error,
            "output_file": self.output_file,
            "pages_extracted": self.pages_extracted,
            "pages_missing": self.pages_missing,
            "validation_passed": self.validation_passed,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChunkState":
        cs = cls(d["chunk_id"], d["start_page"], d["end_page"])
        cs.status = d.get("status", cls.STATUS_PENDING)
        cs.attempt = d.get("attempt", 0)
        cs.chunk_size = d.get("chunk_size", cs.end_page - cs.start_page + 1)
        cs.strategy = d.get("strategy", "same_config")
        cs.parser = d.get("parser", "docling")
        cs.duration_seconds = d.get("duration_seconds", 0.0)
        cs.exit_code = d.get("exit_code")
        cs.error = d.get("error")
        cs.output_file = d.get("output_file")
        cs.pages_extracted = d.get("pages_extracted", [])
        cs.pages_missing = d.get("pages_missing", [])
        cs.validation_passed = d.get("validation_passed", False)
        cs.timestamp = d.get("timestamp")
        return cs


class DocumentState:
    """
    Complete extraction state for a single document.
    
    Lifecycle:
        PENDING -> EXTRACTING -> VALIDATING -> COMPLETE | FAILED | PARTIAL
    """
    STATUS_PENDING = "pending"
    STATUS_EXTRACTING = "extracting"
    STATUS_VALIDATING = "validating"
    STATUS_RECOVERING = "recovering"
    STATUS_COMPLETE = "complete"
    STATUS_PARTIAL = "partial"
    STATUS_FAILED = "failed"

    def __init__(self, document_id: str, total_pages: int, source_path: str):
        self.document_id = document_id
        self.total_pages = total_pages
        self.source_path = source_path
        self.current_status = self.STATUS_PENDING
        self.overall_progress: float = 0.0

        # Per-page state
        self.pages: Dict[int, PageState] = {
            p: PageState(p) for p in range(1, total_pages + 1)
        }

        # Chunk history (all attempts, not just successful)
        self.chunks: Dict[str, ChunkState] = {}

        # Validation results
        self.validation: Dict[str, Any] = {}

        # Retry history
        self.retry_history: List[Dict[str, Any]] = []

        # Timestamps
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.updated_at: str = self.created_at
        self.started_at: Optional[str] = None
        self.completed_at: Optional[str] = None

    def compute_progress(self):
        """Recompute overall progress from page states."""
        if self.total_pages == 0:
            self.overall_progress = 1.0
            return
        validated = sum(1 for p in self.pages.values() if p.verified)
        self.overall_progress = round(validated / self.total_pages, 4)

    def get_pending_pages(self) -> List[int]:
        """Return pages that have not been validated yet."""
        return sorted([
            p.page_no for p in self.pages.values()
            if p.status not in (PageState.STATUS_VALIDATED, PageState.STATUS_SKIPPED)
        ])

    def get_failed_pages(self) -> List[int]:
        """Return pages that are in failed state."""
        return sorted([
            p.page_no for p in self.pages.values()
            if p.status == PageState.STATUS_FAILED
        ])

    def mark_pages_extracting(self, start: int, end: int, chunk_id: str):
        """Mark a page range as currently being extracted."""
        for p in range(start, end + 1):
            if p in self.pages:
                self.pages[p].status = PageState.STATUS_EXTRACTING
                self.pages[p].chunk_id = chunk_id
                self.pages[p].attempts += 1
                self.pages[p].last_attempt_time = datetime.now(timezone.utc).isoformat()

    def mark_pages_extracted(self, extracted_page_numbers: List[int], chunk_id: str):
        """Mark specific pages as extracted (pending validation)."""
        for p in extracted_page_numbers:
            if p in self.pages:
                self.pages[p].status = PageState.STATUS_EXTRACTED
                self.pages[p].chunk_id = chunk_id

    def mark_pages_validated(self, page_numbers: List[int]):
        """Mark specific pages as validated."""
        for p in page_numbers:
            if p in self.pages:
                self.pages[p].status = PageState.STATUS_VALIDATED
                self.pages[p].verified = True

    def mark_pages_failed(self, page_numbers: List[int], error: str):
        """Mark specific pages as failed."""
        for p in page_numbers:
            if p in self.pages:
                self.pages[p].status = PageState.STATUS_FAILED
                self.pages[p].error = error

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "total_pages": self.total_pages,
            "source_path": self.source_path,
            "current_status": self.current_status,
            "overall_progress": self.overall_progress,
            "pages": {str(k): v.to_dict() for k, v in self.pages.items()},
            "chunks": {k: v.to_dict() for k, v in self.chunks.items()},
            "validation": self.validation,
            "retry_history": self.retry_history,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DocumentState":
        ds = cls(d["document_id"], d["total_pages"], d["source_path"])
        ds.current_status = d.get("current_status", cls.STATUS_PENDING)
        ds.overall_progress = d.get("overall_progress", 0.0)
        ds.pages = {
            int(k): PageState.from_dict(v)
            for k, v in d.get("pages", {}).items()
        }
        ds.chunks = {
            k: ChunkState.from_dict(v)
            for k, v in d.get("chunks", {}).items()
        }
        ds.validation = d.get("validation", {})
        ds.retry_history = d.get("retry_history", [])
        ds.created_at = d.get("created_at", "")
        ds.updated_at = d.get("updated_at", "")
        ds.started_at = d.get("started_at")
        ds.completed_at = d.get("completed_at")
        return ds


class DocumentStateManager:
    """
    Manages persistence of DocumentState objects to disk.
    
    Uses atomic writes (write to tmp, then rename) to survive crashes.
    """

    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _state_path(self, document_id: str) -> Path:
        doc_dir = self.state_dir / document_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        return doc_dir / "document_state.json"

    def load(self, document_id: str) -> Optional[DocumentState]:
        """Load state from disk. Returns None if not found."""
        path = self._state_path(document_id)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return DocumentState.from_dict(data)
        except (json.JSONDecodeError, KeyError) as e:
            return None

    def save(self, state: DocumentState):
        """Atomically save state to disk."""
        state.updated_at = datetime.now(timezone.utc).isoformat()
        state.compute_progress()
        path = self._state_path(state.document_id)
        tmp_path = path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, indent=2, ensure_ascii=False)
        # Atomic rename (on Windows, os.replace is atomic for same-volume)
        os.replace(str(tmp_path), str(path))

    def create_or_resume(self, document_id: str, total_pages: int, source_path: str) -> DocumentState:
        """Load existing state or create new. Supports full resume."""
        existing = self.load(document_id)
        if existing is not None:
            # Verify total pages match (PDF hasn't changed)
            if existing.total_pages == total_pages:
                return existing
            # PDF changed, start fresh
        state = DocumentState(document_id, total_pages, source_path)
        self.save(state)
        return state

    def get_chunk_dir(self, document_id: str) -> Path:
        """Return the chunk output directory for a document."""
        chunk_dir = self.state_dir / document_id / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        return chunk_dir

    def get_reports_dir(self, document_id: str) -> Path:
        """Return the reports directory for a document."""
        reports_dir = self.state_dir / document_id / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        return reports_dir
