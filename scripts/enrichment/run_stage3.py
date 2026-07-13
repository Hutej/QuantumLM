import os
import sys
import glob
import time
import json
import shutil
import argparse

# Ensure the project root is in the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.enrichment.core.config import EnrichmentConfig, FailureMode
from scripts.enrichment.core.orchestrator import PipelineOrchestrator
from scripts.enrichment.enrichers.reference import ReferenceEnricher
from scripts.enrichment.enrichers.equation import EquationEnricher
from scripts.enrichment.enrichers.caption import CaptionEnricher
from scripts.enrichment.enrichers.table import TableEnricher
from scripts.enrichment.enrichers.concept import ConceptEnricher
from scripts.enrichment.enrichers.image import ImageEnricher
from scripts.enrichment.enrichers.section import SectionEnricher

def print_document_summary(i: int, total_docs: int, doc_name: str, result: dict, elapsed: float):
    print("\n---")
    print(f"[{i} / {total_docs}]")
    print(f"Document:\n{doc_name}\n")
    
    for enricher_name, status in result.get("enricher_statuses", {}).items():
        print(f"{enricher_name:<25} {status}")
        
    print()
    if result.get("success", False):
        print("Saved Successfully")
    else:
        print("Completed with Partial Failures")
        for fail in result.get("failures", []):
            print(f"  -> Error in {fail['failing_enricher']}: {fail['exception_type']} - {fail['exception_message']}")
            
    print(f"\nElapsed:\n{elapsed:.2f} sec")
    print("---")

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Stage 3 Execution Engine")
    parser.add_argument("--ir_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\ir", help="Path to canonical IR directory")
    parser.add_argument("--out_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\enriched_ir", help="Output directory")
    parser.add_argument("--resume", action="store_true", help="Skip existing processed files")
    parser.add_argument("--clean", action="store_true", help="Empty the output directory before starting")
    parser.add_argument("--dry-run", action="store_true", help="Validate IR and DAG dependencies without writing")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N documents")
    parser.add_argument("--strict", action="store_true", help="Stop execution on first enricher failure (FailureMode.STRICT)")
    args = parser.parse_args()

    if args.clean and os.path.exists(args.out_dir):
        print(f"Cleaning output directory: {args.out_dir}")
        shutil.rmtree(args.out_dir)
        
    os.makedirs(args.out_dir, exist_ok=True)
    logs_dir = os.path.join(os.path.dirname(args.out_dir), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    failure_log_path = os.path.join(logs_dir, "stage3_failures.json")
    
    # Initialize failure log
    all_failures = []
    if args.resume and os.path.exists(failure_log_path):
        try:
            with open(failure_log_path, 'r', encoding='utf-8') as f:
                all_failures = json.load(f)
        except json.JSONDecodeError:
            pass

    files = glob.glob(os.path.join(args.ir_dir, "*.json"))
    files.sort() # Deterministic ordering
    
    if args.limit:
        files = files[:args.limit]
        
    total_docs = len(files)
    
    print(f"==================================================")
    print(f" QuantumLM Stage 3: Corpus Enrichment Pipeline")
    print(f" Mode: {'DRY RUN' if args.dry_run else 'EXECUTION'}")
    print(f" Target IR Dir: {args.ir_dir}")
    print(f" Target Out Dir: {args.out_dir}")
    print(f" Documents Queued: {total_docs}")
    print(f"==================================================")
    
    config = EnrichmentConfig()
    if args.strict:
        config.failure_mode = FailureMode.STRICT
    else:
        config.failure_mode = FailureMode.TOLERANT
        
    orchestrator = PipelineOrchestrator(config)
    
    orchestrator.register_enricher(CaptionEnricher)
    orchestrator.register_enricher(SectionEnricher)
    orchestrator.register_enricher(EquationEnricher)
    orchestrator.register_enricher(TableEnricher)
    orchestrator.register_enricher(ImageEnricher)
    orchestrator.register_enricher(ReferenceEnricher)
    orchestrator.register_enricher(ConceptEnricher)
    
    start_time = time.time()
    success_count = 0
    fail_count = 0
    
    stats = {
        "equations": 0, "tables": 0, "images": 0,
        "captions": 0, "references": 0, "concepts": 0, "sections": 0
    }
    
    try:
        for i, file_path in enumerate(files):
            doc_name = os.path.basename(file_path)
            
            # Check Resume Condition
            if args.resume and not args.dry_run:
                # We assume the document ID is the filename without .json, but it might differ.
                # A robust check checks if any file like *doc_name*_enriched.json exists
                expected_out = os.path.join(args.out_dir, doc_name.replace(".json", "_enriched.json"))
                if os.path.exists(expected_out):
                    print(f"[{i+1}/{total_docs}] Skipping {doc_name} (already processed)")
                    # We might want to aggregate stats from skipped documents, but for simplicity we skip.
                    success_count += 1
                    continue
                    
            t0 = time.time()
            try:
                result = orchestrator.process_document(file_path, args.out_dir, dry_run=args.dry_run)
                elapsed = time.time() - t0
                
                print_document_summary(i+1, total_docs, doc_name, result, elapsed)
                
                if result.get("success", False):
                    success_count += 1
                else:
                    fail_count += 1
                    
                if result.get("failures"):
                    all_failures.extend(result["failures"])
                    # Incrementally write failures
                    with open(failure_log_path, 'w', encoding='utf-8') as f:
                        json.dump(all_failures, f, indent=2)
                        
                metrics = result.get("metrics", {})
                stats["equations"] += metrics.get("equation_enricher", {}).get("items_enriched", 0)
                stats["tables"] += metrics.get("table_enricher", {}).get("items_enriched", 0)
                stats["images"] += metrics.get("image_enricher", {}).get("items_enriched", 0)
                stats["captions"] += metrics.get("caption_enricher", {}).get("items_enriched", 0)
                stats["concepts"] += metrics.get("concept_enricher", {}).get("items_enriched", 0)
                stats["references"] += metrics.get("reference_enricher", {}).get("items_enriched", 0)
                stats["sections"] += metrics.get("section_enricher", {}).get("items_enriched", 0)
                
            except KeyboardInterrupt:
                print("\n[!] Execution interrupted by user.")
                break
            except Exception as e:
                elapsed = time.time() - t0
                fail_count += 1
                print(f"\n---")
                print(f"[{i+1} / {total_docs}]")
                print(f"Document:\n{doc_name}\n")
                print(f"FATAL ERROR: {type(e).__name__} - {str(e)}")
                print(f"\nElapsed:\n{elapsed:.2f} sec")
                print("---")
                
    except KeyboardInterrupt:
        print("\n[!] Pipeline interrupted by user.")
        
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / (success_count + fail_count) if (success_count + fail_count) > 0 else 0
    success_rate = (success_count / (success_count + fail_count) * 100) if (success_count + fail_count) > 0 else 0
    
    # Format time
    mins, secs = divmod(int(total_time), 60)
    time_str = f"{mins}m {secs}s"
    
    print("\n==================================================")
    print(" Stage 3 Complete")
    print(f" Documents Found:    {total_docs}")
    print(f" Successful:         {success_count}")
    print(f" Failed:             {fail_count}")
    print(f" Success Rate:       {success_rate:.2f}%")
    print(f" Execution Time:     {time_str}")
    print(f" Avg Time / Doc:     {avg_time:.2f} sec")
    print("==================================================")
    print(" Registry Statistics")
    print(f" Equations:          {stats['equations']}")
    print(f" Tables:             {stats['tables']}")
    print(f" Images:             {stats['images']}")
    print(f" Captions:           {stats['captions']}")
    print(f" References:         {stats['references']}")
    print(f" Concepts:           {stats['concepts']}")
    print(f" Sections:           {stats['sections']}")
    print("==================================================")
    print(f" Output Directory:   {args.out_dir}")
    print(f" Failure Log:        {failure_log_path}")
    print("==================================================")

if __name__ == "__main__":
    main()
