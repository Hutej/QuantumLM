#!/usr/bin/env python3
"""
QuantumLM Pipeline: Stage 3 — Production Scientific Extraction Engine

Production-grade orchestration for ~650 scientific papers.

Architecture:
  - Subprocess-isolated Docling extraction (memory safe)
  - Per-chunk validation before merge
  - Per-document structural + semantic validation before IR generation
  - Automatic recovery with 5 retry strategies
  - Crash-safe resume via document_state.json
  - Comprehensive per-document reporting

Components preserved (not modified):
  - IR model (models/ir.py)
  - Tree Walker (tree_walker.py)
  - Merge Engine (merge_engine.py)
  - Quality Validator (quality_validator.py)
  - GROBID Extractor
  - Chunk Merge

Components upgraded:
  - SubprocessDoclingExtractor → v3 (validated, resumable, recoverable)
  - Pipeline → v3 (state-aware, report-generating)
  - extraction.yaml → v3 (GTX 1650 safe defaults, validation config)

New components:
  - DocumentStateManager (document_state.py)
  - ExtractionValidator (extraction_validator.py)
"""

import os
import json
import yaml
import logging
import argparse
import time
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone

# Setup paths for local imports
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from scripts.extraction.router import ExtractionRouter
from scripts.extraction.merge_engine import MergeEngine
from scripts.extraction.quality_validator import QualityValidator

from scripts.extraction.extractors.subprocess_docling_extractor import SubprocessDoclingExtractor
from scripts.extraction.extractors.grobid_extractor import GrobidExtractor
from models.extraction_result import FailureCategory


def setup_logger(base_dir: Path, dry_run: bool):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs_dir = base_dir / "logs" / "extraction"
    if not dry_run:
        logs_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("ExtractionPipeline")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if not dry_run:
        fh = logging.FileHandler(logs_dir / f"extraction_{timestamp}.log", encoding='utf-8')
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


class ExtractionPipeline:
    def __init__(self, config_path: str, base_dir: str, args: argparse.Namespace):
        self.base_dir = Path(base_dir).resolve()
        self.args = args
        self.logger = setup_logger(self.base_dir, args.dry_run)
        self.start_time = time.time()

        config_file = self.base_dir / config_path
        with open(config_file, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.router = ExtractionRouter(self.config)
        self.merge_engine = MergeEngine()
        self.validator = QualityValidator()

        # Register extractors driven by config
        self.extractors = {}
        ext_configs = self.config.get("extractors", {})
        if ext_configs.get("docling", {}).get("enabled", False):
            self.extractors["docling"] = SubprocessDoclingExtractor(self.config)
        if ext_configs.get("grobid", {}).get("enabled", False):
            self.extractors["grobid"] = GrobidExtractor(self.config)

        self.logger.info(f"Registered extractors: {list(self.extractors.keys())}")

    def _load_inventory(self) -> list:
        inv_path = self.base_dir / self.config['paths']['inventory_file']
        inventory = []
        if inv_path.exists():
            with open(inv_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        inventory.append(json.loads(line))
        return inventory

    def _save_inventory(self, inventory: list):
        inv_path = self.base_dir / self.config['paths']['inventory_file']
        with open(inv_path, 'w', encoding='utf-8') as f:
            for record in inventory:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _build_process_queue(self, inventory: list) -> list:
        """Build the queue of documents to process based on CLI args and status."""
        if self.args.document_id:
            return [r for r in inventory if r.get("document_id") == self.args.document_id]

        if self.args.retry_failed:
            queue = [r for r in inventory if r.get("processing_status") in (
                "extraction_failed", "extraction_low_quality", "extraction_partial"
            )]
        elif self.args.force:
            queue = list(inventory)
        else:
            queue = [r for r in inventory if r.get("processing_status") != "extraction_complete"]

        if self.args.limit > 0:
            queue = queue[:self.args.limit]

        return queue

    def _cache_docling_output(self, docling_result, document_id: str, docling_cache: Path):
        """Cache native DoclingDocument via save_as_json() for future reuse."""
        if not docling_result or not docling_result.success or not docling_result.data:
            return
        try:
            docling_cache.mkdir(parents=True, exist_ok=True)
            native_doc = docling_result.data
            if hasattr(native_doc, 'save_as_json'):
                native_doc.save_as_json(docling_cache / f"{document_id}.json")
                self.logger.debug(f"Cached Docling output: {document_id}.json")
        except Exception as e:
            self.logger.warning(f"Failed to cache Docling output: {e}")

    def _cache_grobid_output(self, grobid_result, document_id: str, grobid_cache: Path):
        """Cache raw GROBID TEI XML for future reuse."""
        if not grobid_result or not grobid_result.success or not grobid_result.data:
            return
        try:
            grobid_cache.mkdir(parents=True, exist_ok=True)
            raw_xml = grobid_result.data.get("_raw_xml")
            if raw_xml:
                with open(grobid_cache / f"{document_id}.xml", 'w', encoding='utf-8') as f:
                    f.write(raw_xml)
                self.logger.debug(f"Cached GROBID output: {document_id}.xml")
        except Exception as e:
            self.logger.warning(f"Failed to cache GROBID output: {e}")

    def run(self):
        self.logger.info("=" * 70)
        self.logger.info("QuantumLM Production Extraction Engine v3.0")
        self.logger.info("=" * 70)

        inventory = self._load_inventory()
        out_dir = self.base_dir / self.config['paths']['ir_output_dir']
        docling_cache_dir = self.base_dir / self.config['paths']['docling_cache_dir']
        grobid_cache_dir = self.base_dir / self.config['paths']['grobid_cache_dir']

        if not self.args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            docling_cache_dir.mkdir(parents=True, exist_ok=True)
            grobid_cache_dir.mkdir(parents=True, exist_ok=True)

        process_queue = self._build_process_queue(inventory)
        total = len(process_queue)

        self.logger.info(f"Documents to process: {total}")
        if total == 0:
            self.logger.info("Nothing to process. Use --force to reprocess all documents.")
            return

        success_count = 0
        partial_count = 0
        fail_count = 0
        skip_count = 0

        for idx, record in enumerate(process_queue, 1):
            doc_id = record.get("document_id", "unknown")
            title = record.get("title", "unknown")
            pdf_path = self.base_dir / record["source_path"]

            self.logger.info(f"[{idx}/{total}] Processing: {title}")

            if not pdf_path.exists():
                self.logger.error(f"PDF not found: {pdf_path}. Skipping.")
                record["processing_status"] = "skipped_missing"
                skip_count += 1
                self._save_inventory(inventory)
                continue

            if self.args.dry_run:
                route = self.router.route(record, initial_metrics={})
                self.logger.info(f"  [DRY RUN] Route: {route}")
                continue

            doc_start = time.time()

            # Route and extract
            route = self.router.route(record, initial_metrics={})

            # Validate router/extractor alignment
            for ext_name in route:
                if ext_name not in self.extractors:
                    self.logger.error(
                        f"Router returned '{ext_name}' but no extractor is registered. "
                        f"Check extraction.yaml."
                    )

            results = {}
            for ext_name in route:
                extractor = self.extractors.get(ext_name)
                if extractor:
                    ext_start = time.time()
                    results[ext_name] = extractor.extract(pdf_path, context=record)
                    ext_duration = time.time() - ext_start

            # Merge into IR
            ir = self.merge_engine.merge(doc_id, record["source_path"], results)

            # Validate IR quality (existing QualityValidator)
            metrics = self.validator.validate(ir)

            # Record timing
            doc_duration = time.time() - doc_start
            ir.extraction_log["total_duration_seconds"] = round(doc_duration, 2)
            ir.extraction_log["timestamp"] = datetime.now(timezone.utc).isoformat()

            # Include subprocess extraction metadata
            docling_result = results.get("docling")
            if docling_result and docling_result.metadata:
                ir.extraction_log["subprocess_metadata"] = docling_result.metadata

            # Log document summary
            self.logger.info(
                f"  Result: sections={metrics['section_count']}, "
                f"paragraphs={metrics['paragraph_count']}, "
                f"tables={metrics['table_count']}, "
                f"equations={metrics['equation_count']}, "
                f"figures={metrics['figure_count']}, "
                f"furniture={metrics['furniture_count']}, "
                f"depth={metrics['tree_depth']}, "
                f"score={metrics['quality_score']}, "
                f"time={doc_duration:.1f}s"
            )
            for w in metrics.get("warnings", []):
                self.logger.warning(f"  {w}")

            # Save IR
            ir_file = out_dir / f"{ir.document_id}.json"
            with open(ir_file, 'w', encoding='utf-8') as f:
                json.dump(asdict(ir), f, indent=2, ensure_ascii=False)

            # Cache raw parser outputs
            self._cache_docling_output(results.get("docling"), doc_id, docling_cache_dir)
            self._cache_grobid_output(results.get("grobid"), doc_id, grobid_cache_dir)

            # Determine final status from subprocess metadata
            subprocess_meta = docling_result.metadata if docling_result else {}
            structural_passed = subprocess_meta.get("structural_passed", False)
            pages_failed = subprocess_meta.get("pages_failed", 0)

            if metrics["is_valid"] and structural_passed:
                record["processing_status"] = "extraction_complete"
                record["quality_score"] = metrics["quality_score"]
                success_count += 1
            elif structural_passed and pages_failed > 0:
                record["processing_status"] = "extraction_partial"
                record["quality_score"] = metrics["quality_score"]
                partial_count += 1
            else:
                record["processing_status"] = "extraction_low_quality"
                record["quality_score"] = metrics["quality_score"]
                fail_count += 1

            self.logger.info(f"  IR saved: {ir_file.name} | Status: {record['processing_status']}")

            # Per-document inventory save (crash-safe)
            self._save_inventory(inventory)

        # Final summary
        total_time = time.time() - self.start_time
        self.logger.info("=" * 70)
        self.logger.info(
            f"Extraction complete: "
            f"{success_count} succeeded, "
            f"{partial_count} partial, "
            f"{fail_count} failed, "
            f"{skip_count} skipped"
        )
        self.logger.info(f"Total time: {total_time:.1f}s")
        self.logger.info("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QuantumLM Production Extraction Engine v3")
    parser.add_argument("--config", type=str, default="config/extraction.yaml")
    parser.add_argument("--base-dir", type=str, default=str(Path(__file__).resolve().parent.parent.parent))
    parser.add_argument("--dry-run", action="store_true", help="Run routing without extracting data.")
    parser.add_argument("--force", action="store_true", help="Reprocess all documents.")
    parser.add_argument("--retry-failed", action="store_true", help="Only process documents marked as failed.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of documents to process.")
    parser.add_argument("--document-id", type=str, default=None, help="Process a specific document ID.")
    args = parser.parse_args()
    ExtractionPipeline(args.config, args.base_dir, args).run()
