#!/usr/bin/env python3
"""
QuantumLM Pipeline: Stage 1 - Inventory Builder

This script scans raw corpus directories, normalizes titles, generates stable
UUIDv5 document IDs, cross-validates against manifests, and produces a strongly
typed, future-proof Intermediate Representation (IR) seed inventory.
"""

import os
import json
import yaml
import logging
import argparse
import unicodedata
import re
import uuid
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from collections import Counter

def setup_logger(dry_run: bool) -> logging.Logger:
    logger = logging.getLogger("InventoryBuilder")
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    if not logger.handlers:
        logger.addHandler(ch)
    if dry_run:
        logger.info("DRY RUN MODE ENABLED. No files will be modified.")
    return logger

def normalize_string(text: str) -> str:
    """Robust string normalization: lower, unicode strip, remove punctuation, underscores, and hyphens."""
    if not text:
        return ""
    t = unicodedata.normalize('NFKD', str(text)).encode('ASCII', 'ignore').decode('utf-8')
    t = t.lower()
    # Replace underscores and hyphens with spaces
    t = re.sub(r'[_\-]', ' ', t)
    # Remove remaining punctuation
    t = re.sub(r'[^\w\s]', ' ', t)
    # Collapse multiple spaces into one
    t = re.sub(r'\s+', ' ', t).strip()
    return t

@dataclass
class InventoryRecord:
    document_id: str
    source_type: str
    category: str
    title: str
    normalized_title: str
    source_path: str
    absolute_path: str
    
    file_extension: str
    file_size_bytes: int
    created_at: float
    modified_at: float
    
    manifest_metadata: Dict[str, Any]
    
    schema_version: str
    pipeline_version: str
    added_at: str
    
    # Future-proof placeholders for downstream extraction pipelines
    processing_status: str = "pending_extraction"
    parser_used: Optional[str] = None
    parser_version: Optional[str] = None
    extraction_method: Optional[str] = None
    requires_ocr: bool = False
    quality_score: Optional[float] = None
    noise_score: Optional[float] = None
    math_density: Optional[float] = None
    equation_count: int = 0
    table_count: int = 0
    figure_count: int = 0

@dataclass
class InventoryStats:
    total_documents: int = 0
    papers_count: int = 0
    textbooks_count: int = 0
    categories: Dict[str, int] = field(default_factory=dict)
    
    missing_manifest_entries: int = 0
    manifest_entries_missing_pdfs: int = 0
    duplicate_titles: int = 0
    duplicate_ids: int = 0
    orphan_pdfs: int = 0
    warning_count: int = 0
    
    largest_document_bytes: int = 0
    smallest_document_bytes: int = 0
    average_file_size_bytes: float = 0.0
    
    processing_duration_sec: float = 0.0
    timestamp: str = ""

class InventoryBuilder:
    def __init__(self, config_path: str, base_dir: str, dry_run: bool = False):
        self.start_time = time.time()
        self.base_dir = Path(base_dir).resolve()
        self.dry_run = dry_run
        self.logger = setup_logger(dry_run)
        self.stats = InventoryStats()
        
        config_file = Path(config_path)
        if not config_file.is_absolute():
            config_file = self.base_dir / config_file
            
        with open(config_file, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
            
        self.paths = self.config.get('paths', {})
        self.project_cfg = self.config.get('project', {})
        self.schema_version = self.project_cfg.get('schema_version', '1.0.0')
        self.pipeline_version = self.project_cfg.get('pipeline_version', '1.0.0')
        
        ns_str = self.config.get('uuid', {}).get('namespace', '6ba7b810-9dad-11d1-80b4-00c04fd430c8')
        self.namespace = uuid.UUID(ns_str)
        
        self.warnings_logged = 0

    def _log_warning(self, msg: str):
        self.logger.warning(msg)
        self.warnings_logged += 1
        
    def _get_abs_path(self, relative_path: str) -> Path:
        return self.base_dir / relative_path

    def _load_manifest(self, manifest_path: Path) -> Dict[str, Any]:
        """Loads manifest and maps entries by normalized title."""
        if not manifest_path.exists():
            self._log_warning(f"Manifest not found at {manifest_path}.")
            return {}
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                norm_dict = {}
                if isinstance(data, list):
                    for item in data:
                        t = normalize_string(item.get('title', ''))
                        if t: norm_dict[t] = item
                elif isinstance(data, dict):
                    # Fallback if manifest is a dict of titles
                    for k, v in data.items():
                        t = normalize_string(v.get('title', k))
                        if t: norm_dict[t] = v
                return norm_dict
        except Exception as e:
            self.logger.error(f"Failed to parse manifest {manifest_path}: {e}")
        return {}

    def discover_files(self, source_dir: Path, source_type: str) -> List[Dict[str, Any]]:
        entries = []
        if not source_dir.exists():
            self.logger.error(f"Directory not found: {source_dir}")
            return entries

        pdf_files = sorted(source_dir.rglob("*.pdf"))
        self.logger.info(f"Discovered {len(pdf_files)} PDFs in {source_type} directory.")

        for pdf in pdf_files:
            rel_path = pdf.relative_to(source_dir)
            parts = rel_path.parts
            
            if source_type == "papers":
                category = parts[0] if len(parts) > 1 else "uncategorized"
                title = parts[-2] if len(parts) > 1 else pdf.stem
            else:
                category = parts[0] if len(parts) > 1 else "uncategorized"
                title = pdf.stem

            if category == "uncategorized":
                self._log_warning(f"Orphan document detected (no category folder): {pdf.name}")
                self.stats.orphan_pdfs += 1

            try:
                stat = pdf.stat()
                file_size = stat.st_size
                created_at = getattr(stat, 'st_ctime', 0.0)
                modified_at = stat.st_mtime
            except OSError as e:
                self.logger.error(f"Failed to stat file {pdf}: {e}")
                file_size = 0
                created_at = 0.0
                modified_at = 0.0

            entries.append({
                "source_path": str(pdf.relative_to(self.base_dir)).replace("\\", "/"),
                "absolute_path": str(pdf),
                "source_type": source_type,
                "category": category,
                "title": title,
                "normalized_title": normalize_string(title),
                "file_extension": pdf.suffix.lower(),
                "file_size_bytes": file_size,
                "created_at": created_at,
                "modified_at": modified_at
            })
        return entries

    def build(self) -> None:
        self.logger.info("Starting Inventory Build Process...")
        
        papers_dir = self._get_abs_path(self.paths.get('papers_dir', ''))
        textbooks_dir = self._get_abs_path(self.paths.get('textbooks_dir', ''))
        
        papers_manifest = self._load_manifest(self._get_abs_path(self.paths.get('papers_manifest', '')))
        textbooks_manifest = self._load_manifest(self._get_abs_path(self.paths.get('textbooks_manifest', '')))
        
        has_papers_manifest = len(papers_manifest) > 0
        has_textbooks_manifest = len(textbooks_manifest) > 0

        all_entries = []
        all_entries.extend(self.discover_files(papers_dir, "papers"))
        all_entries.extend(self.discover_files(textbooks_dir, "textbooks"))

        inventory: List[InventoryRecord] = []
        doc_ids = []

        total_size = 0
        min_size = float('inf')
        max_size = 0

        for entry in all_entries:
            norm_title = entry["normalized_title"]
            
            # Generate Deterministic UUIDv5
            seed = f"{entry['source_type']}:{norm_title}:{entry['source_path']}"
            doc_id = str(uuid.uuid5(self.namespace, seed))

            # Cross-validation with manifest (only if manifest was found and loaded)
            manifest_data = {}
            if entry["source_type"] == "papers":
                if norm_title in papers_manifest:
                    manifest_data = papers_manifest.pop(norm_title)
                elif has_papers_manifest:
                    self.stats.missing_manifest_entries += 1
                    self._log_warning(f"PDF missing from papers manifest: '{entry['title']}' (Normalized: '{norm_title}')")
            elif entry["source_type"] == "textbooks":
                if norm_title in textbooks_manifest:
                    manifest_data = textbooks_manifest.pop(norm_title)
                elif has_textbooks_manifest:
                    self.stats.missing_manifest_entries += 1
                    self._log_warning(f"PDF missing from textbooks manifest: '{entry['title']}' (Normalized: '{norm_title}')")

            record = InventoryRecord(
                document_id=doc_id,
                source_type=entry["source_type"],
                category=entry["category"],
                title=entry["title"],
                normalized_title=norm_title,
                source_path=entry["source_path"],
                absolute_path=entry["absolute_path"],
                file_extension=entry["file_extension"],
                file_size_bytes=entry["file_size_bytes"],
                created_at=entry["created_at"],
                modified_at=entry["modified_at"],
                manifest_metadata=manifest_data,
                schema_version=self.schema_version,
                pipeline_version=self.pipeline_version,
                added_at=datetime.now(timezone.utc).isoformat()
            )
            inventory.append(record)
            
            # Stats updates
            self.stats.total_documents += 1
            if record.source_type == "papers": self.stats.papers_count += 1
            else: self.stats.textbooks_count += 1
            
            self.stats.categories[record.category] = self.stats.categories.get(record.category, 0) + 1
            
            total_size += record.file_size_bytes
            if record.file_size_bytes > max_size: max_size = record.file_size_bytes
            if record.file_size_bytes < min_size: min_size = record.file_size_bytes
            
            doc_ids.append(doc_id)

        # Validation: Check for manifest entries missing physical PDFs
        for t in papers_manifest.keys():
            self._log_warning(f"Manifest entry missing PDF (papers): {t}")
            self.stats.manifest_entries_missing_pdfs += 1
        for t in textbooks_manifest.keys():
            self._log_warning(f"Manifest entry missing PDF (textbooks): {t}")
            self.stats.manifest_entries_missing_pdfs += 1

        # Validation: Check for duplicates
        title_counts = Counter([r.normalized_title for r in inventory])
        for title, count in title_counts.items():
            if count > 1:
                self._log_warning(f"Duplicate normalized title found ({count} times): {title}")
                self.stats.duplicate_titles += (count - 1)
                
        id_counts = Counter(doc_ids)
        for d_id, count in id_counts.items():
            if count > 1:
                self._log_warning(f"Duplicate document_id generated: {d_id}")
                self.stats.duplicate_ids += (count - 1)

        # Finalize stats
        self.stats.largest_document_bytes = max_size if max_size > 0 else 0
        self.stats.smallest_document_bytes = min_size if min_size != float('inf') else 0
        self.stats.average_file_size_bytes = total_size / max(1, self.stats.total_documents)
        self.stats.warning_count = self.warnings_logged
        self.stats.processing_duration_sec = round(time.time() - self.start_time, 4)
        self.stats.timestamp = datetime.now(timezone.utc).isoformat()

        # Output preparation
        out_dir = self._get_abs_path(self.paths.get('output_dir', ''))
        inv_file = out_dir / self.paths.get('inventory_file', 'normalized_inventory.jsonl')
        stats_file = out_dir / self.paths.get('stats_file', 'inventory_stats.json')

        self.logger.info(f"Inventory Summary: {self.stats.total_documents} documents processed.")
        self.logger.info(f"Warnings Logged: {self.stats.warning_count}")

        if self.dry_run:
            self.logger.info("DRY RUN: Skipping file writes.")
            self.logger.info(f"Would create directory: {out_dir}")
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(inv_file, 'w', encoding='utf-8') as f:
                for record in inventory:
                    f.write(json.dumps(asdict(record), ensure_ascii=False) + '\n')
            
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(asdict(self.stats), f, indent=2)
                
            self.logger.info(f"Successfully wrote inventory to {inv_file}")
            self.logger.info(f"Successfully wrote stats to {stats_file}")

if __name__ == "__main__":
    # Determine default paths assuming script is in scripts/inventory/
    default_base = Path(__file__).resolve().parent.parent.parent
    default_config = default_base / "config" / "inventory_config.yaml"

    parser = argparse.ArgumentParser(description="QuantumLM Phase 1 - Advanced Inventory Builder")
    parser.add_argument("--config", type=str, default=str(default_config), help="Path to YAML configuration file")
    parser.add_argument("--base-dir", type=str, default=str(default_base), help="Base directory of the QuantumLM project")
    parser.add_argument("--dry-run", action="store_true", help="Execute without modifying any files")
    
    args = parser.parse_args()
    builder = InventoryBuilder(config_path=args.config, base_dir=args.base_dir, dry_run=args.dry_run)
    builder.build()
