import os
import sys
import glob
import time
import json
import shutil
import argparse
from datetime import datetime, timezone

# Ensure the project root is in the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.enrichment.core.config import EnrichmentConfig, FailureMode
from scripts.enrichment.core.orchestrator import PipelineOrchestrator
from scripts.enrichment.core.context import EnrichmentContext
from scripts.enrichment.core.registry import RegistryManager
from scripts.enrichment.core.logging import ObservabilityAgent
from scripts.enrichment.enrichers.abbreviation import AbbreviationResolutionEnricher
from scripts.enrichment.enrichers.concept_normalization import ConceptNormalizationEnricher
from scripts.enrichment.enrichers.entity_linking import EntityLinkingEnricher
from scripts.enrichment.enrichers.definition_extraction import DefinitionExtractionEnricher
from scripts.enrichment.enrichers.scientific_claim import ScientificClaimEnricher
from scripts.enrichment.enrichers.citation_context import CitationContextEnricher
from scripts.enrichment.enrichers.figure_understanding import FigureUnderstandingEnricher

class Stage3BOrchestrator(PipelineOrchestrator):
    def process_document(self, enriched_ir_path: str, output_dir: str, dry_run: bool = False):
        self.observability = ObservabilityAgent()
        doc_failures = []
        enricher_statuses = {}
        
        # 1. Load Enriched IR (Stage 3A Output)
        with open(enriched_ir_path, 'r', encoding='utf-8') as f:
            enriched_ir = json.load(f)
            
        doc_id = enriched_ir.get("document_id", "unknown")
        source_ir_uri = enriched_ir.get("source_ir_uri")
        source_ir_hash = enriched_ir.get("source_ir_hash", "")
        
        if not source_ir_uri or not os.path.exists(source_ir_uri):
            doc_failures.append({
                "document_id": doc_id,
                "failing_enricher": "Init",
                "exception_type": "FileNotFoundError",
                "exception_message": f"Source IR not found: {source_ir_uri}",
                "timestamp": datetime.now(timezone.utc).isoformat()
            })
            return {"success": False, "failures": doc_failures}

        # 2. Load Original IR (Immutable Base)
        with open(source_ir_uri, 'r', encoding='utf-8') as f:
            ir_doc_raw = json.load(f)
        ir_doc = self._parse_ir_document(ir_doc_raw)
        
        # 3. Build Document Index and Context
        doc_index = self.index_builder.build(ir_doc)
        context = EnrichmentContext(ir_doc, doc_index)
        
        # 4. Initialize RegistryManager and load Stage 3A registries
        registry_manager = RegistryManager(doc_id, source_ir_hash, source_ir_uri)
        for ns_name, ns_data in enriched_ir.get("registries", {}).items():
            ns = registry_manager.get_namespace(ns_name)
            ns.load_dict(ns_data)
            
        context.registry_manager = registry_manager
        
        # 5. Execute Pipeline (Stage 3B only)
        enrichers = []
        for name, cls in self._enricher_classes.items():
            conf = self.config.enricher_configs.get(name, {})
            enrichers.append(cls(conf))
            
        enrichers = self._sort_enrichers(enrichers)
        config_hash_overall = "stage3b_config_hash"
        
        if dry_run:
            return {"success": True, "enricher_statuses": {e.name: "Dry Run ✔" for e in enrichers}, "failures": []}
            
        for enricher in enrichers:
            self.observability.start_timer(enricher.name)
            try:
                namespace = registry_manager.get_namespace(enricher.name)
                enricher.initialize()
                enricher.execute(context, namespace)
                enricher.finalize()
                
                items_enriched = sum(len(items) for items in namespace.to_dict().values())
                self.observability.record_metric(enricher.name, items_enriched=items_enriched, nodes_processed=len(context.index.node_by_id))
                enricher_statuses[enricher.name] = "✔"
                self.observability.stop_timer(enricher.name)
            except Exception as e:
                import traceback
                enricher_statuses[enricher.name] = f"✘ ({type(e).__name__})"
                doc_failures.append({
                    "document_id": doc_id,
                    "failing_enricher": enricher.name,
                    "exception_type": type(e).__name__,
                    "exception_message": str(e),
                    "traceback": traceback.format_exc(),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                })
                if self.config.failure_mode == FailureMode.STRICT:
                    raise e
                    
        # 6. Save Stage 3B Semantic IR Output
        pipeline_metadata = {
            "pipeline_version": "3B-" + str(self.config.pipeline_version),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics": self.observability.get_summary()
        }
        
        # Save only the newly enriched semantic registries (3B), or all registries
        # For an independent layer, we save everything to ensure downstream consumers have full context,
        # or we just save 3B registries. The easiest is to save the registry_manager state which contains 3A + 3B.
        output_path = os.path.join(output_dir, f"{doc_id}_semantic.json")
        registry_manager.save(output_path, pipeline_metadata)
        
        return {
            "document_id": doc_id,
            "success": len(doc_failures) == 0,
            "enricher_statuses": enricher_statuses,
            "metrics": pipeline_metadata["metrics"],
            "failures": doc_failures
        }

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Stage 3B Semantic Execution Engine")
    parser.add_argument("--enriched_ir_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\enriched_ir", help="Path to Stage 3A Enriched IR")
    parser.add_argument("--out_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\semantic_ir", help="Output directory for Semantic IR")
    parser.add_argument("--clean", action="store_true", help="Empty the output directory before starting")
    parser.add_argument("--dry-run", action="store_true", help="Validate DAG dependencies without writing")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N documents")
    parser.add_argument("--strict", action="store_true", help="Stop execution on first enricher failure")
    args = parser.parse_args()

    if args.clean and os.path.exists(args.out_dir):
        print(f"Cleaning output directory: {args.out_dir}")
        shutil.rmtree(args.out_dir)
        
    os.makedirs(args.out_dir, exist_ok=True)
    logs_dir = os.path.join(os.path.dirname(args.out_dir), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    failure_log_path = os.path.join(logs_dir, "stage3b_failures.json")
    
    files = glob.glob(os.path.join(args.enriched_ir_dir, "*.json"))
    files.sort()
    
    if args.limit:
        files = files[:args.limit]
        
    total_docs = len(files)
    
    print("==================================================")
    print(" QuantumLM Stage 3B: Semantic Enrichment Pipeline")
    print(f" Mode: {'DRY RUN' if args.dry_run else 'EXECUTION'}")
    print(f" Target Enriched IR Dir: {args.enriched_ir_dir}")
    print(f" Target Semantic Out Dir: {args.out_dir}")
    print(f" Documents Queued: {total_docs}")
    print("==================================================")
    
    config = EnrichmentConfig()
    config.failure_mode = FailureMode.STRICT if args.strict else FailureMode.TOLERANT
        
    orchestrator = Stage3BOrchestrator(config)
    orchestrator.register_enricher(AbbreviationResolutionEnricher)
    orchestrator.register_enricher(ConceptNormalizationEnricher)
    orchestrator.register_enricher(EntityLinkingEnricher)
    orchestrator.register_enricher(DefinitionExtractionEnricher)
    orchestrator.register_enricher(ScientificClaimEnricher)
    orchestrator.register_enricher(CitationContextEnricher)
    orchestrator.register_enricher(FigureUnderstandingEnricher)
    
    start_time = time.time()
    success_count = 0
    fail_count = 0
    
    stats = {
        "abbreviations": 0, "normalized_concepts": 0, "entities": 0,
        "definitions": 0, "claims": 0, "citation_contexts": 0, "figure_understanding": 0
    }
    
    try:
        for i, file_path in enumerate(files):
            doc_name = os.path.basename(file_path)
            t0 = time.time()
            try:
                result = orchestrator.process_document(file_path, args.out_dir, dry_run=args.dry_run)
                elapsed = time.time() - t0
                
                print(f"[{i+1}/{total_docs}] {doc_name} -> {'Success' if result.get('success') else 'Failed'} ({elapsed:.2f}s)")
                
                if result.get("success"):
                    success_count += 1
                else:
                    fail_count += 1
                    
                metrics = result.get("metrics", {})
                stats["abbreviations"] += metrics.get("abbreviation_resolution", {}).get("items_enriched", 0)
                stats["normalized_concepts"] += metrics.get("concept_normalization", {}).get("items_enriched", 0)
                stats["entities"] += metrics.get("entity_linking", {}).get("items_enriched", 0)
                stats["definitions"] += metrics.get("definition_extraction", {}).get("items_enriched", 0)
                stats["claims"] += metrics.get("scientific_claims", {}).get("items_enriched", 0)
                stats["citation_contexts"] += metrics.get("citation_context", {}).get("items_enriched", 0)
                stats["figure_understanding"] += metrics.get("figure_understanding", {}).get("items_enriched", 0)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                fail_count += 1
                print(f"[!] FATAL ERROR on {doc_name}: {e}")
                
    except KeyboardInterrupt:
        print("\n[!] Pipeline interrupted by user.")
        
    print("\n==================================================")
    print(" Stage 3B Complete")
    print(f" Successful:         {success_count}")
    print(f" Failed:             {fail_count}")
    print("==================================================")
    print(" Semantic Registry Statistics")
    print(f" Abbreviations:      {stats['abbreviations']}")
    print(f" Norm. Concepts:     {stats['normalized_concepts']}")
    print(f" Entities:           {stats['entities']}")
    print(f" Definitions:        {stats['definitions']}")
    print(f" Claims:             {stats['claims']}")
    print(f" Citations Ctx:      {stats['citation_contexts']}")
    print(f" Figures Semantics:  {stats['figure_understanding']}")
    print("==================================================")

if __name__ == "__main__":
    main()
