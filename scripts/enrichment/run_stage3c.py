import os
import sys
import glob
import time
import argparse
import traceback
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.enrichment.core.config import EnrichmentConfig
from scripts.enrichment.core.orchestrator import PipelineOrchestrator
from scripts.enrichment.core.context import EnrichmentContext
from scripts.enrichment.enrichers.math_semantics import MathSemanticsEnricher
from scripts.enrichment.enrichers.table_semantics import TableSemanticsEnricher
from scripts.enrichment.enrichers.formula_recovery import FormulaRecoveryEnricher
from scripts.enrichment.enrichers.figure_understanding_v2 import FigureUnderstandingV2Enricher
from scripts.enrichment.enrichers.cross_artifact_linking import CrossArtifactLinkingEnricher

class Stage3COrchestrator(PipelineOrchestrator):
    def process_document(self, semantic_path: str, output_dir: str, dry_run: bool = False):
        try:
            doc_id = os.path.basename(semantic_path).replace("_semantic_refined.json", "").replace("_semantic.json", "")
            ir_path = os.path.join(os.path.dirname(os.path.dirname(semantic_path)), "ir", f"{doc_id}.json")
            en_path = os.path.join(os.path.dirname(os.path.dirname(semantic_path)), "enriched_ir", f"{doc_id}_enriched.json")
            
            with open(ir_path, 'r', encoding='utf-8') as f:
                ir_data = json.load(f)
            ir_doc = self._parse_ir_document(ir_data)
            
            doc_index = self.index_builder.build(ir_doc)
            context = EnrichmentContext(ir_doc, doc_index)
            
            # Reconstruct registry manager manually since it needs doc_id
            from scripts.enrichment.core.registry import RegistryManager
            # Mock hash and uri for now since we just need the manager to hold data
            context.registry_manager = RegistryManager(doc_id, "", ir_path)
            
            # Load Stage 3A
            if os.path.exists(en_path):
                with open(en_path, 'r', encoding='utf-8') as f:
                    en_data = json.load(f)
                for ns_name, ns_data in en_data.get("registries", {}).items():
                    ns = context.registry_manager.get_namespace(ns_name)
                    ns.load_dict(ns_data)
                    
            # Load Stage 3B (Original Semantic IR)
            sem_ir_path = os.path.join(os.path.dirname(os.path.dirname(semantic_path)), "semantic_ir", f"{doc_id}_semantic.json")
            if os.path.exists(sem_ir_path):
                with open(sem_ir_path, 'r', encoding='utf-8') as f:
                    sem_ir_data = json.load(f)
                for ns_name, ns_data in sem_ir_data.get("registries", {}).items():
                    # explicitly block the unrefined concept_normalization from leaking into the pipeline
                    # Stage 3C and 3D MUST consume concept_normalization_refined from Stage 3B.5
                    if ns_name == "concept_normalization":
                        continue
                    ns = context.registry_manager.get_namespace(ns_name)
                    ns.load_dict(ns_data)
            else:
                print(f" [WARNING] No original semantic_ir found for {doc_id}. Pipeline may lack entity/claim/abbreviation context.")
                
            # Load Stage 3B.5 (Semantic Refined - the authoritative source for concepts)
            if os.path.exists(semantic_path):
                with open(semantic_path, 'r', encoding='utf-8') as f:
                    sem_data = json.load(f)
                for ns_name, ns_data in sem_data.get("registries", {}).items():
                    ns = context.registry_manager.get_namespace(ns_name)
                    ns.load_dict(ns_data)
            else:
                # Explicit fallback logging as requested in Problem 8
                print(f" [WARNING] Stage 3B.5 semantic_refined missing for {doc_id}. Falling back to raw Stage 3B concept_normalization. This indicates a pipeline gap.")
                # Fallback to load raw concepts if refined doesn't exist
                if os.path.exists(sem_ir_path):
                    if "concept_normalization" in sem_ir_data.get("registries", {}):
                        print(f"   -> Fallback: Loading unrefined concept_normalization")
                        ns = context.registry_manager.get_namespace("concept_normalization_refined") # alias it so downstream code works
                        ns.load_dict(sem_ir_data["registries"]["concept_normalization"])
                
            metrics = {}
            for name, enricher_cls in self._enricher_classes.items():
                conf = self.config.enricher_configs.get(name, {})
                enricher = enricher_cls(conf)
                namespace = context.registry_manager.get_namespace(enricher.name)
                
                start = time.time()
                enricher.execute(context, namespace)
                metrics[enricher.name] = {
                    "execution_time_sec": round(time.time() - start, 3),
                    "items_enriched": sum(len(items) for items in namespace.to_dict().values())
                }
                
            if not dry_run:
                os.makedirs(output_dir, exist_ok=True)
                out_path = os.path.join(output_dir, f"{doc_id}_artifact.json")
                context.registry_manager.save(out_path, {"pipeline_version": "3C-1.0.0"})
                
            return {
                "success": True,
                "document_id": doc_id,
                "enricher_statuses": metrics
            }
        except Exception as e:
            traceback.print_exc()
            return {
                "success": False,
                "document_id": getattr(context, "doc_id", "unknown") if 'context' in locals() else "unknown",
                "failures": [{"exception_type": type(e).__name__, "exception_message": str(e)}]
            }

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Stage 3C Artifact Understanding Runner")
    parser.add_argument("--semantic_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\semantic_refined", help="Path to Semantic Refined directory")
    parser.add_argument("--output_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\artifact_ir", help="Path to Artifact IR directory")
    parser.add_argument("--limit", type=int, default=None, help="Process only N documents")
    parser.add_argument("--dry_run", action="store_true", help="Run without saving")
    args = parser.parse_args()
    
    files = glob.glob(os.path.join(args.semantic_dir, "*.json"))
    files.sort()
    if args.limit:
        files = files[:args.limit]
        
    print("==================================================")
    print(" QuantumLM Stage 3C Scientific Artifact Understanding Pipeline")
    print(f" Target Dir: {args.semantic_dir}")
    print(f" Output Dir: {args.output_dir}")
    print(f" Documents:  {len(files)}")
    print("==================================================")
    
    config = EnrichmentConfig()
    orchestrator = Stage3COrchestrator(config)
    orchestrator.register_enricher(MathSemanticsEnricher)
    orchestrator.register_enricher(TableSemanticsEnricher)
    orchestrator.register_enricher(FormulaRecoveryEnricher)
    orchestrator.register_enricher(FigureUnderstandingV2Enricher)
    orchestrator.register_enricher(CrossArtifactLinkingEnricher)
    
    start_time = time.time()
    success_count = 0
    fail_count = 0
    
    stats = {"math_semantics": 0, "table_semantics": 0, "formula_recovery": 0, "figure_semantics": 0, "cross_artifact_links": 0}
    
    try:
        for i, file_path in enumerate(files):
            doc_id = os.path.basename(file_path).replace("_semantic.json", "")
            print(f"[{i+1}/{len(files)}] Processing {doc_id}...", end="", flush=True)
            
            result = orchestrator.process_document(file_path, args.output_dir, args.dry_run)
            
            if result.get("success"):
                print(" OK")
                success_count += 1
                metrics = result.get("enricher_statuses", {})
                stats["math_semantics"] += metrics.get("math_semantics", {}).get("items_enriched", 0)
                stats["table_semantics"] += metrics.get("table_semantics", {}).get("items_enriched", 0)
                stats["formula_recovery"] += metrics.get("formula_recovery", {}).get("items_enriched", 0)
                stats["figure_semantics"] += metrics.get("figure_semantics", {}).get("items_enriched", 0)
                stats["cross_artifact_links"] += metrics.get("cross_artifact_links", {}).get("items_enriched", 0)
            else:
                print(" FAILED")
                print(result.get("failures"))
                fail_count += 1
                
    except KeyboardInterrupt:
        print("\nPipeline interrupted by user.")
        
    print("==================================================")
    print(f" Completed in {time.time() - start_time:.2f}s")
    print(f" Success: {success_count} | Failed: {fail_count}")
    print("--------------------------------------------------")
    print(" Global Artifact Metrics:")
    print(f" Math Semantics:     {stats['math_semantics']}")
    print(f" Table Semantics:    {stats['table_semantics']}")
    print(f" Formula Recovery:   {stats['formula_recovery']}")
    print(f" Figure Semantics:   {stats['figure_semantics']}")
    print(f" Cross Art. Links:   {stats['cross_artifact_links']}")
    print("==================================================")

if __name__ == "__main__":
    main()
