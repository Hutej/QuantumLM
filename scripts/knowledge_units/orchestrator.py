import os
import json
import time
from typing import Dict, Any, List

from scripts.enrichment.core.orchestrator import PipelineOrchestrator
from scripts.enrichment.core.context import EnrichmentContext
from .builder import KnowledgeUnitAssembler

class Stage3DOrchestrator(PipelineOrchestrator):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.assembler = KnowledgeUnitAssembler()

    def process_document(self, ir_path: str, output_dir: str, dry_run: bool = False):
        try:
            doc_id = os.path.basename(ir_path).replace("_semantic.json", "").replace("_artifact.json", "").replace(".json", "")
            
            # 1. Parse Document IR (We need context for provenance)
            # Actually, Stage 3D doesn't need to parse the full IR tree.
            # But the context relies on it. So we pass the IR path.
            # However, `ir_path` might just be the base processed/ir path.
            # In QuantumLM, we pass ir_path to PipelineOrchestrator._parse_ir_document.
            with open(ir_path, 'r', encoding='utf-8') as f:
                ir_data = json.load(f)
            ir_doc = self._parse_ir_document(ir_data)
            
            from scripts.enrichment.core.indexer import DocumentIndexBuilder
            doc_index = DocumentIndexBuilder().build(ir_doc)
            
            context = EnrichmentContext(ir_doc, doc_index)
            
            # 2. Load all Stage 3A, 3B, 3C registries
            from scripts.enrichment.core.registry import RegistryManager
            context.registry_manager = RegistryManager(doc_id, "", ir_path)
            
            registries = {}
            for st in ["enriched_ir", "semantic_refined", "semantic_ir", "artifact_ir"]:
                base_dir = os.path.abspath(os.path.join(os.path.dirname(ir_path), f"../{st}"))
                if not os.path.exists(base_dir): continue
                for reg_file in os.listdir(base_dir):
                    if reg_file.startswith(doc_id):
                        with open(os.path.join(base_dir, reg_file), 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            for k, v in data.get("registries", {}).items():
                                registries[k] = v
                                
            # Explicit fallback log for Stage 3B.5 leakage
            if "concept_normalization_refined" not in registries:
                print(f" [WARNING] Stage 3B.5 concept_normalization_refined missing for {doc_id}. Falling back to raw concept_normalization.")
                if "concept_normalization" in registries:
                    registries["concept_normalization_refined"] = registries["concept_normalization"]
            else:
                # To prevent leakage, ensure the unrefined concept_normalization is not used by anchors if refined exists
                if "concept_normalization" in registries:
                    del registries["concept_normalization"]
                                
            if "cross_artifact_links" not in registries:
                return {"status": "skipped", "reason": "No cross_artifact_links found for document."}
                
            # 3. Find unique anchors (Concepts)
            from scripts.knowledge_units.strategies.anchor import HeuristicAnchorStrategy
            anchor_strategy = HeuristicAnchorStrategy()
            anchors = anchor_strategy.resolve(registries)
            
            if not anchors:
                return {"status": "skipped", "reason": "No anchors found."}
                
            # 4. Assemble Knowledge Units
            knowledge_units = []
            seen_ku_ids = set()
            
            for anchor_name, anchor_type, anchor_registry in anchors:
                ku = self.assembler.assemble(anchor_name, anchor_type, anchor_registry, context, registries)
                
                # Merge if duplicate canonical name arises from different anchors
                if ku.ku_id in seen_ku_ids:
                    continue
                    
                if ku.quality.artifact_count > 0:
                    knowledge_units.append(ku.to_dict())
                    seen_ku_ids.add(ku.ku_id)
                    
            if not knowledge_units:
                return {"status": "skipped", "reason": "No valid KUs assembled."}
                
            # 5. Save output
            if not dry_run:
                os.makedirs(output_dir, exist_ok=True)
                out_path = os.path.join(output_dir, f"{doc_id}_knowledge_units.json")
                
                # We save it as a dictionary mapping ku_id -> ku
                out_data = {ku["ku_id"]: ku for ku in knowledge_units}
                
                with open(out_path, 'w', encoding='utf-8') as f:
                    json.dump(out_data, f, indent=2, ensure_ascii=False)
                    
            return {
                "status": "success",
                "metrics": {
                    "anchors_processed": len(anchors),
                    "kus_generated": len(knowledge_units)
                }
            }
            
        except Exception as e:
            import traceback
            return {
                "status": "error",
                "failures": [{"exception_type": type(e).__name__, "exception_message": str(e), "traceback": traceback.format_exc()}]
            }
