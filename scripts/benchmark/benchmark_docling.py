#!/usr/bin/env python3
"""
QuantumLM Benchmark Framework for Docling 2.102.1
Saves results to benchmark_results.csv/json, generates a markdown report,
and plots quality vs performance charts using matplotlib.
"""

import os
import sys
import time
import json
import csv
import argparse
import logging
import statistics
import threading
from pathlib import Path
from typing import Dict, List, Any, Tuple

# Optional hardware/process monitoring packages
try:
    import psutil
except ImportError:
    psutil = None

try:
    import torch
except ImportError:
    torch = None

try:
    import matplotlib
    matplotlib.use('Agg')  # Headless plotting
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# Docling Imports
try:
    from docling.document_converter import DocumentConverter
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.datamodel.base_models import InputFormat
    docling_available = True
except ImportError:
    docling_available = False


class MemoryTracker:
    """Periodically tracks peak RAM and VRAM usage of the process."""
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.peak_ram = 0.0
        self.peak_vram = 0.0
        self.vram_samples = []
        self._running = False
        self._thread = None
        self.process = psutil.Process(os.getpid()) if psutil else None

    def start(self):
        self.peak_ram = 0.0
        self.peak_vram = 0.0
        self.vram_samples = []
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join()

    def _run(self):
        while self._running:
            # Track RAM
            if self.process:
                try:
                    ram = self.process.memory_info().rss / (1024 * 1024)  # MB
                    if ram > self.peak_ram:
                        self.peak_ram = ram
                except Exception:
                    pass

            # Track VRAM
            if torch and torch.cuda.is_available():
                try:
                    vram = torch.cuda.memory_allocated() / (1024 * 1024)  # MB
                    self.vram_samples.append(vram)
                    if vram > self.peak_vram:
                        self.peak_vram = vram
                except Exception:
                    pass
            time.sleep(self.interval)

    def get_avg_vram(self) -> float:
        if not self.vram_samples:
            return 0.0
        return statistics.mean(self.vram_samples)


def configure_pipeline(config: Dict[str, Any]) -> PdfPipelineOptions:
    """Configures PdfPipelineOptions dynamically based on benchmark settings."""
    options = PdfPipelineOptions()
    
    # Try mapping common options dynamically to support shifting API surfaces
    for key, value in config.items():
        if key in ["do_ocr", "do_table_structure", "images_scale", "generate_pictures", "do_formula_enrichment"]:
            if hasattr(options, key):
                setattr(options, key, value)
            # Handle potential sub-option classes depending on Docling version
            elif key == "do_ocr" and hasattr(options, "ocr_options"):
                options.ocr_options.enabled = value
            elif key == "do_table_structure" and hasattr(options, "table_structure_options"):
                options.table_structure_options.enabled = value
                
    # Accelerator setting if supported
    if "accelerator" in config and hasattr(options, "accelerator"):
        setattr(options, "accelerator", config["accelerator"])
        
    return options


def evaluate_quality(doc) -> Dict[str, Any]:
    """Computes proxy structural and quality metrics from the parsed DoclingDocument."""
    metrics = {
        "sections": 0,
        "paragraphs": 0,
        "equations": 0,
        "tables": 0,
        "figures": 0,
        "furniture": 0,
        "metadata_detected": False,
        "bbox_availability": 0.0,
        "hierarchy_validity": 1.0,
        "reading_order_validity": 1.0
    }
    
    # Check Metadata
    if hasattr(doc, "origin") and doc.origin:
        metrics["metadata_detected"] = True
        
    # Count elements and evaluate properties
    items = []
    if hasattr(doc, "iterate_items"):
        try:
            items = list(doc.iterate_items())
        except Exception:
            pass

    total_with_bbox = 0
    total_elements = len(items)
    
    previous_level = 0
    hierarchy_violations = 0
    
    for item, level in items:
        label = getattr(item, "label", "")
        
        # Bounding box availability checking
        prov = getattr(item, "prov", [])
        if prov and getattr(prov[0], "bbox", None):
            total_with_bbox += 1

        # Count categorizations
        if label in ["SectionHeader", "Title"]:
            metrics["sections"] += 1
            # Check for logical jumps in heading levels (e.g. Level 1 -> Level 3 directly)
            if level > previous_level + 1:
                hierarchy_violations += 1
            previous_level = level
        elif label == "Equation":
            metrics["equations"] += 1
        elif label == "Table":
            metrics["tables"] += 1
        elif label in ["Picture", "Figure"]:
            metrics["figures"] += 1
        elif label in ["PageHeader", "PageFooter", "PageNumber"]:
            metrics["furniture"] += 1
        else:
            metrics["paragraphs"] += 1

    if total_elements > 0:
        metrics["bbox_availability"] = total_with_bbox / total_elements
        
    if metrics["sections"] > 0:
        metrics["hierarchy_validity"] = max(0.0, 1.0 - (hierarchy_violations / metrics["sections"]))
        
    return metrics


class DoclingBenchmark:
    def __init__(self, pdf_paths: List[Path], out_dir: Path):
        self.pdf_paths = pdf_paths
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger("DoclingBenchmark")
        self.mem_tracker = MemoryTracker()
        
    def generate_configs(self) -> List[Dict[str, Any]]:
        """Generates a matrix of benchmark configurations to evaluate."""
        configs = []
        # Basic matrix matching common user scenarios
        for ocr in [False, True]:
            for table in [False, True]:
                for formula in [False, True]:
                    configs.append({
                        "name": f"OCR_{ocr}_Table_{table}_Formula_{formula}",
                        "do_ocr": ocr,
                        "do_table_structure": table,
                        "do_formula_enrichment": formula,
                        "images_scale": 2.0,
                        "generate_pictures": False,
                        "accelerator": "auto"
                    })
        return configs

    def run(self) -> List[Dict[str, Any]]:
        if not docling_available:
            self.logger.error("Docling is not installed in the current environment.")
            return []
            
        configs = self.generate_configs()
        results = []
        
        self.logger.info(f"Starting benchmarks on {len(self.pdf_paths)} documents across {len(configs)} configurations.")
        
        for config in configs:
            self.logger.info(f"Evaluating config: {config['name']}")
            
            # Setup dynamic options
            pipeline_opts = configure_pipeline(config)
            
            try:
                converter = DocumentConverter(format_options={InputFormat.PDF: pipeline_opts})
            except Exception as e:
                self.logger.error(f"Failed to initialize converter for {config['name']}: {e}")
                continue
                
            config_results = []
            
            for pdf_path in self.pdf_paths:
                self.logger.info(f"Processing document: {pdf_path.name}")
                
                # Start tracking
                self.mem_tracker.start()
                start_time = time.time()
                
                success = False
                quality_data = {}
                error_msg = ""
                
                try:
                    res = converter.convert(str(pdf_path))
                    doc = res.document
                    quality_data = evaluate_quality(doc)
                    success = True
                except Exception as e:
                    error_msg = str(e)
                    self.logger.error(f"Extraction failed: {e}")
                
                duration = time.time() - start_time
                self.mem_tracker.stop()
                
                doc_stats = {
                    "document": pdf_path.name,
                    "success": success,
                    "duration_sec": duration,
                    "peak_ram_mb": self.mem_tracker.peak_ram,
                    "peak_vram_mb": self.mem_tracker.peak_vram,
                    "avg_vram_mb": self.mem_tracker.get_avg_vram(),
                    "error": error_msg,
                    **quality_data
                }
                config_results.append(doc_stats)
                
            # Aggregate results for this config
            agg = self._aggregate_results(config, config_results)
            results.append(agg)
            
        # Compute scores and rank configs
        ranked_results = self._rank_configurations(results)
        
        # Save output artifacts
        self._save_results(ranked_results)
        if plt:
            self._generate_charts(ranked_results)
            
        return ranked_results

    def _aggregate_results(self, config: Dict[str, Any], doc_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        successful = [r for r in doc_results if r["success"]]
        total_docs = len(doc_results)
        success_rate = len(successful) / total_docs if total_docs > 0 else 0.0
        
        avg_time = statistics.mean([r["duration_sec"] for r in doc_results]) if doc_results else 0.0
        peak_ram = max([r["peak_ram_mb"] for r in doc_results]) if doc_results else 0.0
        peak_vram = max([r["peak_vram_mb"] for r in doc_results]) if doc_results else 0.0
        
        # Calculate preservation averages
        avg_sections = statistics.mean([r.get("sections", 0) for r in successful]) if successful else 0.0
        avg_equations = statistics.mean([r.get("equations", 0) for r in successful]) if successful else 0.0
        avg_tables = statistics.mean([r.get("tables", 0) for r in successful]) if successful else 0.0
        avg_figures = statistics.mean([r.get("figures", 0) for r in successful]) if successful else 0.0
        bbox_availability = statistics.mean([r.get("bbox_availability", 0.0) for r in successful]) if successful else 0.0
        hierarchy_validity = statistics.mean([r.get("hierarchy_validity", 0.0) for r in successful]) if successful else 0.0
        
        return {
            "config_name": config["name"],
            "config_params": config,
            "success_rate": success_rate,
            "avg_time_sec": avg_time,
            "peak_ram_mb": peak_ram,
            "peak_vram_mb": peak_vram,
            "avg_sections": avg_sections,
            "avg_equations": avg_equations,
            "avg_tables": avg_tables,
            "avg_figures": avg_figures,
            "bbox_availability": bbox_availability,
            "hierarchy_validity": hierarchy_validity
        }

    def _rank_configurations(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Calculates a unified performance score and ranks configurations."""
        if not results:
            return []
            
        # Get bounds for normalization
        max_time = max(r["avg_time_sec"] for r in results) or 1.0
        max_ram = max(r["peak_ram_mb"] for r in results) or 1.0
        max_vram = max(r["peak_vram_mb"] for r in results) or 1.0
        
        for r in results:
            # Score Components (higher is better, range 0.0 - 1.0)
            
            # 1. Quality (Weighted components: hierarchy, bbox, structure counts)
            quality_score = (
                r["hierarchy_validity"] * 0.4 +
                r["bbox_availability"] * 0.4 +
                (0.2 if r["avg_sections"] > 0 or r["avg_tables"] > 0 else 0.0)
            )
            
            # 2. Speed Score (Inverse of time)
            speed_score = 1.0 - (r["avg_time_sec"] / max_time)
            
            # 3. Memory Score (Inverse of peak RAM/VRAM)
            ram_score = 1.0 - (r["peak_ram_mb"] / max_ram)
            vram_score = 1.0 - (r["peak_vram_mb"] / max_vram) if max_vram > 0 else 1.0
            memory_score = (ram_score * 0.5) + (vram_score * 0.5)
            
            # 4. Reliability Score
            reliability_score = r["success_rate"]
            
            # Weighted Overall Score: Quality (50%), Memory (20%), Speed (15%), Reliability (15%)
            overall_score = (
                quality_score * 0.50 +
                memory_score * 0.20 +
                speed_score * 0.15 +
                reliability_score * 0.15
            )
            
            r["quality_score"] = round(quality_score, 3)
            r["speed_score"] = round(speed_score, 3)
            r["memory_score"] = round(memory_score, 3)
            r["overall_score"] = round(overall_score, 3)
            
        # Sort best to worst
        results.sort(key=lambda x: x["overall_score"], reverse=True)
        return results

    def _save_results(self, results: List[Dict[str, Any]]):
        # 1. JSON
        json_file = self.out_dir / "benchmark_results.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            
        # 2. CSV
        csv_file = self.out_dir / "benchmark_results.csv"
        if results:
            keys = [k for k in results[0].keys() if k != "config_params"]
            with open(csv_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                for r in results:
                    row = {k: v for k, v in r.items() if k in keys}
                    writer.writerow(row)
                    
        # 3. Markdown Report
        md_file = self.out_dir / "benchmark_report.md"
        with open(md_file, "w", encoding="utf-8") as f:
            f.write("# Docling Parameter Benchmark Report\n\n")
            f.write("This report ranks configurations to find the optimal balance of quality and resource efficiency.\n\n")
            f.write("## Ranked Configurations\n\n")
            f.write("| Rank | Configuration Name | Overall Score | Quality Score | Avg Time (s) | Peak RAM (MB) | Peak VRAM (MB) |\n")
            f.write("|------|--------------------|---------------|---------------|--------------|---------------|----------------|\n")
            for idx, r in enumerate(results):
                f.write(f"| {idx+1} | {r['config_name']} | {r['overall_score']} | {r['quality_score']} | {r['avg_time_sec']:.2f} | {r['peak_ram_mb']:.1f} | {r['peak_vram_mb']:.1f} |\n")
            
            f.write("\n## Metric Details\n\n")
            for r in results:
                f.write(f"### {r['config_name']}\n")
                f.write(f"- **Success Rate**: {r['success_rate']*100:.1f}%\n")
                f.write(f"- **Preserved Sections**: {r['avg_sections']:.1f}\n")
                f.write(f"- **Preserved Equations**: {r['avg_equations']:.1f}\n")
                f.write(f"- **Preserved Tables**: {r['avg_tables']:.1f}\n")
                f.write(f"- **Preserved Figures**: {r['avg_figures']:.1f}\n")
                f.write(f"- **Bounding Box Coverage**: {r['bbox_availability']*100:.1f}%\n")
                f.write(f"- **Hierarchy Validity**: {r['hierarchy_validity']*100:.1f}%\n\n")

    def _generate_charts(self, results: List[Dict[str, Any]]):
        names = [r["config_name"] for r in results]
        quality = [r["quality_score"] for r in results]
        memory = [r["peak_ram_mb"] for r in results]
        speed = [r["avg_time_sec"] for r in results]
        
        # Chart 1: Memory vs Quality
        plt.figure(figsize=(10, 6))
        plt.scatter(memory, quality, color='blue', s=100)
        for i, txt in enumerate(names):
            plt.annotate(txt, (memory[i], quality[i]), fontsize=8, alpha=0.7)
        plt.title("Memory Usage vs Extraction Quality")
        plt.xlabel("Peak RAM Usage (MB)")
        plt.ylabel("Quality Score")
        plt.grid(True)
        plt.savefig(self.out_dir / "memory_vs_quality.png", dpi=150)
        plt.close()

        # Chart 2: Speed vs Quality
        plt.figure(figsize=(10, 6))
        plt.scatter(speed, quality, color='green', s=100)
        for i, txt in enumerate(names):
            plt.annotate(txt, (speed[i], quality[i]), fontsize=8, alpha=0.7)
        plt.title("Processing Speed vs Extraction Quality")
        plt.xlabel("Average Time (Seconds) - Lower is Faster")
        plt.ylabel("Quality Score")
        plt.grid(True)
        plt.savefig(self.out_dir / "speed_vs_quality.png", dpi=150)
        plt.close()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger("BenchmarkMain")
    
    parser = argparse.ArgumentParser(description="Docling Performance and Quality Benchmarking Framework")
    parser.add_argument("--paper", type=str, help="Path to a single research paper PDF")
    parser.add_argument("--textbook", type=str, help="Path to a single textbook PDF")
    parser.add_argument("--test-file", type=str, help="Alias for --paper, path to a test PDF file")
    parser.add_argument("--multi-papers", type=str, help="Comma-separated paths to multiple paper PDFs")
    parser.add_argument("--out-dir", type=str, default="quantum_corpus/processed/benchmark", help="Output directory for results")
    
    args = parser.parse_args()
    
    pdf_paths = []
    if args.paper:
        pdf_paths.append(Path(args.paper))
    if args.test_file:
        pdf_paths.append(Path(args.test_file))
    if args.textbook:
        pdf_paths.append(Path(args.textbook))
    if args.multi_papers:
        for p in args.multi_papers.split(","):
            pdf_paths.append(Path(p.strip()))
            
    # Default to first discovered PDFs in raw directory if none specified
    if not pdf_paths:
        raw_dir = Path("quantum_corpus/papers/raw")
        if raw_dir.exists():
            pdfs = list(raw_dir.rglob("*.pdf"))
            if pdfs:
                pdf_paths = pdfs[:2]  # select up to 2 for basic test run
                logger.info(f"No documents specified. Auto-selected: {[p.name for p in pdf_paths]}")
                
    if not pdf_paths:
        logger.error("No valid PDF files located for benchmarking. Run with --paper <path>.")
        sys.exit(1)
        
    benchmark = DoclingBenchmark(pdf_paths, Path(args.out_dir))
    benchmark.run()


if __name__ == "__main__":
    main()
