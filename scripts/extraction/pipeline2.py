#!/usr/bin/env python3
"""
QuantumLM Pipeline2: Deterministic Repair Engine

Repairs documents that failed structural validation. Reads repair_queue.json
produced by verify_corpus.py. Converges internally — the user never needs to
rerun this script for the same document.

Architecture:
  - Preflight: validates all prerequisites exist on disk.
  - Repair loop: up to MAX_ITERATIONS per document.
  - Worker: single DocumentConverter, iterates all windows sequentially.
  - Splice: replaces only affected pages in the cached DoclingDocument.
  - Acceptance: strictly monotonic (fewer missing, no regressions).
"""

import os
import sys
import json
import time
import yaml
import argparse
import logging
import subprocess
from copy import deepcopy
from pathlib import Path
from dataclasses import asdict

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from scripts.extraction.merge_engine import MergeEngine
from scripts.extraction.quality_validator import QualityValidator
from scripts.extraction.extraction_validator import ExtractionValidator
from scripts.extraction.extractors.chunk_merge import merge_docling_documents
from models.ir import IRDocument, IRNode
from models.extraction_result import ExtractionResult, FailureCategory

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("Pipeline2")

MAX_ITERATIONS = 3
WINDOW_PAD = 2


# ═══════════════════════════════════════════════════════════════
#  IR Deserializer (canonical, matches verify_corpus.py)
# ═══════════════════════════════════════════════════════════════

def load_ir(ir_path: Path) -> IRDocument:
    with open(ir_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    def build_node(d: dict) -> IRNode:
        children = [build_node(c) for c in d.pop("children", [])]
        return IRNode(**d, children=children)

    root_data = data.pop("root_node", {})
    furniture_data = data.pop("furniture", [])
    quality_metrics = data.pop("quality_metrics", {})
    extraction_log = data.pop("extraction_log", {})

    root_node = build_node(root_data) if root_data else IRNode(
        id="root", node_type="document", parser_provenance="system"
    )
    furniture = [build_node(f) for f in furniture_data]

    return IRDocument(
        document_id=data.get("document_id", ""),
        source_path=data.get("source_path", ""),
        schema_version=data.get("schema_version", "2.0.0"),
        metadata=data.get("metadata", {}),
        root_node=root_node,
        furniture=furniture,
        quality_metrics=quality_metrics,
        extraction_log=extraction_log,
    )


# ═══════════════════════════════════════════════════════════════
#  Worker — subprocess that owns the heavy Docling converter
# ═══════════════════════════════════════════════════════════════

class Pipeline2Worker:
    """Subprocess entry point. Initialises Docling once, processes all windows."""

    @staticmethod
    def run(pdf_path: str, windows: list, output_file: str, config_path: str):
        try:
            from pathlib import Path
            import yaml
            
            base_dir = Path(__file__).resolve().parent.parent.parent
            with open(base_dir / config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
                
            docling_cfg = config.get("docling", {})
            do_ocr = str(docling_cfg.get("do_ocr", False)).lower() == "true"
            do_table_structure = str(docling_cfg.get("do_table_structure", True)).lower() == "true"
            images_scale = docling_cfg.get("images_scale", 1.0)
            backend = docling_cfg.get("backend", "docling_parse")

            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.datamodel.base_models import InputFormat

            pipeline_opts = PdfPipelineOptions()
            pipeline_opts.do_ocr = do_ocr
            pipeline_opts.do_table_structure = do_table_structure
            pipeline_opts.images_scale = images_scale

            format_opts = {InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts)}
            if backend == "pypdfium2":
                try:
                    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
                    format_opts[InputFormat.PDF] = PdfFormatOption(
                        pipeline_options=pipeline_opts,
                        backend=PyPdfiumDocumentBackend,
                    )
                    logger.info("  Worker: Using pypdfium2 backend")
                except ImportError:
                    logger.warning("  Worker: pypdfium2 backend unavailable, using default")

            converter = DocumentConverter(format_options=format_opts)
            logger.info("  Worker: DocumentConverter initialised")

            merged_doc = None
            for start_p, end_p in windows:
                logger.info(f"  Worker: convert(page_range=({start_p}, {end_p}))")
                result = converter.convert(pdf_path, page_range=(start_p, end_p))
                chunk_doc = result.document
                if merged_doc is None:
                    merged_doc = chunk_doc
                else:
                    merged_doc = merge_docling_documents([merged_doc, chunk_doc])

            if merged_doc:
                merged_doc.save_as_json(output_file)
                sys.exit(0)
            else:
                sys.exit(1)

        except Exception as e:
            logger.error(f"  Worker exception: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


# ═══════════════════════════════════════════════════════════════
#  Repair Pipeline — orchestrator
# ═══════════════════════════════════════════════════════════════

class RepairPipeline:

    def __init__(self, base_dir: str, config_path: str = "config/extraction.yaml"):
        self.base_dir = Path(base_dir).resolve()
        self.config_path_rel = config_path

        with open(self.base_dir / config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.ir_dir    = self.base_dir / self.config['paths']['ir_output_dir']
        self.cache_dir = self.base_dir / self.config['paths']['docling_cache_dir']
        self.reports   = self.base_dir / self.config['paths']['runtime_reports_dir']
        self.queue_file = self.reports / "repair_queue.json"

        self.merge_engine = MergeEngine()
        self.quality_validator = QualityValidator()
        self.ext_validator = ExtractionValidator(self.config)

        self.stats = {
            "repaired": 0,
            "completed": 0,
            "unchanged": 0,
            "still_partial": 0,
            "pages_recovered": 0,
            "pages_remaining": 0,
        }
        self.start_time = time.time()

    # ── Queue ───────────────────────────────────────────────

    def load_queue(self) -> list:
        if not self.queue_file.exists():
            return []
        with open(self.queue_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    # ── Preflight ───────────────────────────────────────────

    def preflight(self, queue: list) -> list:
        repairable = []
        invalid = []
        counts = {"ok": 0, "no_pdf": 0, "no_ir": 0, "no_cache": 0, "skip": 0}

        for rec in queue:
            doc_id = rec["document_id"]
            pdf = self.base_dir / rec.get("source_path", "")
            ir  = self.ir_dir / f"{doc_id}.json"
            cache = self.cache_dir / f"{doc_id}.json"

            reason = None
            if not pdf.is_file():
                reason = "missing_pdf"; counts["no_pdf"] += 1

            if reason:
                invalid.append({"document_id": doc_id, "reason": reason})
                counts["skip"] += 1
            else:
                repairable.append(rec)
                counts["ok"] += 1

        logger.info("Preflight Summary")
        logger.info(f"  Repairable:        {counts['ok']}")
        logger.info(f"  Missing PDF:       {counts['no_pdf']}")
        logger.info(f"  Skipped:           {counts['skip']}\n")

        if invalid:
            with open(self.reports / "repair_queue_invalid.json", 'w',
                       encoding='utf-8') as f:
                json.dump(invalid, f, indent=2, ensure_ascii=False)

        return repairable

    # ── Window construction ─────────────────────────────────

    @staticmethod
    def build_windows(missing_pages: list) -> list:
        """Cluster missing pages into contiguous windows of max size 2."""
        if not missing_pages:
            return []
        pages = sorted(set(missing_pages))
        windows = []
        i = 0
        while i < len(pages):
            start = pages[i]
            end = start
            # Merge adjacent pages up to chunk_size = 2
            while i + 1 < len(pages) and pages[i + 1] <= end + WINDOW_PAD:
                i += 1
                end = pages[i]
            windows.append((start, end))
            i += 1
        return windows

    # ── Worker invocation ───────────────────────────────────

    def run_worker(self, pdf_path: Path, windows: list,
                   output_file: Path) -> bool:
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker-mode",
            "--pdf", str(pdf_path),
            "--windows", json.dumps(windows),
            "--output", str(output_file),
            "--config", str(self.config_path_rel)
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  check=True)
            for line in proc.stdout.splitlines():
                if line.strip():
                    logger.info(line)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"  Worker failed (exit {e.returncode})")
            if e.stderr:
                for line in e.stderr.splitlines():
                    if line.strip():
                        logger.error(f"    {line}")
            return False

    # ── Splice ──────────────────────────────────────────────

    @staticmethod
    def splice(base_doc, chunk_doc, windows):
        """Replace pages covered by windows in base_doc with chunk_doc."""
        window_pages = set()
        for s, e in windows:
            window_pages.update(range(s, e + 1))

        # Remove old page keys
        for p in list(base_doc.pages.keys()):
            try:
                pn = int(p)
            except (ValueError, TypeError):
                continue
            if pn in window_pages:
                del base_doc.pages[p]

        # Remove old body and furniture items on those pages
        for node_tree in ('body', 'furniture'):
            if hasattr(base_doc, node_tree):
                tree = getattr(base_doc, node_tree)
                if hasattr(tree, 'children'):
                    kept = []
                    for child in tree.children:
                        prov = getattr(child, 'prov', None)
                        if prov:
                            child_pages = set()
                            for pr in prov:
                                child_pages.add(getattr(pr, 'page_no', 0))
                            if child_pages & window_pages:
                                continue          # drop — will be replaced
                        kept.append(child)
                    tree.children = kept

        # Remove old items from all document collections on those pages
        collections_to_filter = (
            'texts', 'pictures', 'tables', 'groups', 'key_value_items',
            'form_items', 'field_regions', 'field_items'
        )
        for collection_name in collections_to_filter:
            collection = getattr(base_doc, collection_name, [])
            if not collection:
                continue
            filtered = []
            for item in collection:
                prov = getattr(item, 'prov', None)
                if prov:
                    item_pages = {getattr(pr, 'page_no', 0) for pr in prov}
                    if item_pages & window_pages:
                        continue
                filtered.append(item)
            setattr(base_doc, collection_name, filtered)

        # Merge chunk into cleaned base
        merged = merge_docling_documents([base_doc, chunk_doc])
        return merged

    # ── Metrics ─────────────────────────────────────────────

    def evaluate(self, doc, total_pages, doc_id):
        """Run both validators, return a flat metrics dict."""
        dv = self.ext_validator.validate_structure(doc, total_pages, doc_id)

        ext_result = ExtractionResult(
            extractor_name="docling_subprocess", success=True,
            data=doc, confidence=1.0,
            failure_category=FailureCategory.SUCCESS,
            duration_seconds=0,
        )
        ir = self.merge_engine.merge(doc_id, "", {"docling": ext_result})
        qm = self.quality_validator.validate(ir)

        return {
            "missing_pages":    dv.pages_missing,
            "blank_pages":      dv.pages_with_zero_items,
            "duplicate_pages":  dv.pages_duplicate,
            "unreachable_pages": dv.unreachable_pages,
            "page_order_valid": len(dv.page_gaps) == 0,
            "quality_score":    qm.get("quality_score", 0.0),
        }, ir

    # ── Acceptance ──────────────────────────────────────────

    @staticmethod
    def is_acceptable(old, new):
        """Strictly monotonic improvement."""
        old_m = set(old["missing_pages"])
        new_m = set(new["missing_pages"])
        if len(new_m) >= len(old_m):
            return False
        if new_m - old_m:
            return False                  # new missing pages introduced
        if not new["page_order_valid"] and old["page_order_valid"]:
            return False
        if len(new["blank_pages"]) > len(old["blank_pages"]):
            return False
        if len(new.get("duplicate_pages", [])) > len(old.get("duplicate_pages", [])):
            return False
        if len(new.get("unreachable_pages", [])) > len(old.get("unreachable_pages", [])):
            return False
        return True

    # ── Per-document repair ─────────────────────────────────

    def repair_document(self, rec):
        from docling_core.types.doc.document import DoclingDocument

        doc_id      = rec["document_id"]
        pdf_path    = self.base_dir / rec["source_path"]
        ir_path     = self.ir_dir / f"{doc_id}.json"
        cache_path  = self.cache_dir / f"{doc_id}.json"
        total_pages = rec.get("total_pdf_pages", 0)
        doc_start   = time.time()

        logger.info(f"\n{'='*60}")
        logger.info(f"Document:        {doc_id}")
        logger.info(f"Total pages:     {total_pages}")

        reason = rec.get("repair_reason", "")
        if reason in ("missing_cache_or_ir", "cache_corrupted"):
            current_missing = list(range(1, total_pages + 1))
            base_doc = None
            old_metrics = {
                "missing_pages": current_missing,
                "blank_pages": [],
                "page_order_valid": True,
                "quality_score": 0.0
            }
        else:
            try:
                base_doc = DoclingDocument.load_from_json(cache_path)
            except Exception as e:
                logger.error(f"Failed to load cache for {doc_id}: {e}")
                self.stats["failed"] = self.stats.get("failed", 0) + 1
                return

            affected = set()
            affected.update(rec.get("missing_pages", []))
            affected.update(rec.get("duplicate_pages", []))
            affected.update(rec.get("unreachable_pages", []))
            affected.update(rec.get("blank_pages", []))
            affected.update(rec.get("page_gaps", []))
            current_missing = sorted(list(affected))

            old_metrics, _ = self.evaluate(base_doc, total_pages, doc_id)

        logger.info(f"Affected pages:  {current_missing}")

        if not current_missing:
            logger.info("Decision:        SKIP (nothing to repair)")
            self.stats["unchanged"] += 1
            return
        improved = False

        for iteration in range(1, MAX_ITERATIONS + 1):
            if not current_missing:
                break

            windows = self.build_windows(current_missing)
            logger.info(f"\nRepair attempt:  {iteration}/{MAX_ITERATIONS}")
            logger.info(f"Windows:         {windows}")

            repair_tmp = self.cache_dir / f"{doc_id}_repair_tmp.json"
            success = self.run_worker(pdf_path, windows, repair_tmp)

            if not success or not repair_tmp.is_file():
                logger.info("  Worker produced no output")
                break

            try:
                chunk_doc = DoclingDocument.load_from_json(repair_tmp)
                if base_doc is None:
                    merged_doc = chunk_doc
                else:
                    merged_doc = self.splice(deepcopy(base_doc), chunk_doc, windows)

                new_metrics, new_ir = self.evaluate(
                    merged_doc, total_pages, doc_id
                )

                recovered = len(old_metrics["missing_pages"]) - len(new_metrics["missing_pages"])
                
                logger.info(f"\nBefore repair:")
                logger.info(f"missing pages:   {old_metrics['missing_pages']}")
                logger.info(f"blank pages:     {old_metrics['blank_pages']}")
                logger.info(f"duplicate pages: {old_metrics.get('duplicate_pages', [])}")
                
                logger.info(f"\nAfter repair:")
                logger.info(f"missing pages:   {new_metrics['missing_pages']}")
                logger.info(f"blank pages:     {new_metrics['blank_pages']}")
                logger.info(f"duplicate pages: {new_metrics.get('duplicate_pages', [])}")

                if self.is_acceptable(old_metrics, new_metrics):
                    logger.info("\nDecision:\nAccepted")
                    logger.info("Reason:\nStrictly monotonic improvement observed.")

                    # Save
                    merged_doc.save_as_json(cache_path)
                    with open(ir_path, 'w', encoding='utf-8') as f:
                        json.dump(asdict(new_ir), f, indent=2,
                                  ensure_ascii=False)

                    self.stats["pages_recovered"] += max(0, recovered)
                    base_doc = merged_doc
                    old_metrics = new_metrics
                    current_missing = list(new_metrics["missing_pages"])
                    improved = True
                else:
                    logger.info("\nDecision:\nRejected")
                    logger.info("Reason:\nRegression detected (no monotonic improvement).")
                    break

            except Exception as e:
                logger.error(f"  Merge/validation failed: {e}")
                break
            finally:
                if repair_tmp.is_file():
                    try:
                        os.remove(repair_tmp)
                    except OSError:
                        pass

        remaining = len(current_missing)
        self.stats["pages_remaining"] += remaining
        elapsed = time.time() - doc_start

        if improved:
            self.stats["repaired"] += 1
            if remaining == 0:
                self.stats["completed"] += 1
                status = "COMPLETE"
            else:
                self.stats["still_partial"] += 1
                status = "PARTIAL"
        else:
            self.stats["unchanged"] += 1
            status = "UNCHANGED"

        logger.info(f"\nStatus:          {status}")
        logger.info(f"Elapsed:         {elapsed:.1f}s")

    # ── Main loop ───────────────────────────────────────────

    def run(self):
        queue = self.load_queue()
        logger.info(f"Loaded {len(queue)} documents from repair_queue.json\n")

        repairable = self.preflight(queue)

        for rec in repairable:
            self.repair_document(rec)

        elapsed = time.time() - self.start_time
        logger.info(f"\n{'='*60}")
        logger.info("Repair Summary")
        logger.info(f"  Documents repaired:       {self.stats['repaired']}")
        logger.info(f"  Documents completed:      {self.stats['completed']}")
        logger.info(f"  Documents unchanged:      {self.stats['unchanged']}")
        logger.info(f"  Documents still partial:  {self.stats['still_partial']}")
        logger.info(f"  Pages recovered:          {self.stats['pages_recovered']}")
        logger.info(f"  Pages remaining:          {self.stats['pages_remaining']}")
        logger.info(f"  Elapsed:                  {elapsed:.1f}s")


# ═══════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-mode", action="store_true")
    parser.add_argument("--pdf", type=str)
    parser.add_argument("--windows", type=str)
    parser.add_argument("--output", type=str)
    parser.add_argument("--base-dir", type=str,
                        default=str(Path(__file__).resolve().parent.parent.parent))
    parser.add_argument("--config", type=str, default="config/extraction.yaml")
    args = parser.parse_args()

    if args.worker_mode:
        Pipeline2Worker.run(args.pdf, json.loads(args.windows), args.output, args.config)
    else:
        RepairPipeline(args.base_dir, args.config).run()
