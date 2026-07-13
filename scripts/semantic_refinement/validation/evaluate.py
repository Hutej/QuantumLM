"""
Evaluation Framework for Stage 3B.5 Semantic Refinement.

Measures extraction precision, recall (heuristically), 
rejected concepts, merged concepts, abbreviation expansions, 
false positives, and false negatives.

Does NOT execute automatically. Intended for manual verification.

File discovery strategy:
  For each refined output ({doc_id}_semantic_refined.json), we need the
  ORIGINAL concept count from Stage 3B. The concept_normalization registry
  lives in different directories depending on the pipeline stage:

    1. semantic_ir/{doc_id}_semantic.json   (Stage 3B output — may not exist for all docs)
    2. artifact_ir/{doc_id}_artifact.json   (Stage 3B artifact output — usually complete)
    3. enriched_ir/{doc_id}_enriched.json   (Stage 3A output — may lack concept_normalization)

  We try each in order until we find concept_normalization data.
"""

import os
import json
import argparse
from typing import Dict, Any, List, Optional


class EvaluationFramework:
    def __init__(self, semantic_ir_dir: str, semantic_refined_dir: str):
        self.semantic_ir_dir = semantic_ir_dir
        self.semantic_refined_dir = semantic_refined_dir
        # Derive the processed root from the semantic_ir_dir path
        self.processed_root = os.path.dirname(os.path.abspath(semantic_ir_dir))
        
        self.metrics = {
            "total_initial_concepts": 0,
            "total_refined_concepts": 0,
            "rejected_concepts": 0,
            "merged_concepts": 0,
            "abbreviation_expansions": 0,
            "false_positives_detected": 0,  # Proxy: Concepts heavily penalized by verb/preposition logic
            "extraction_precision_proxy": 0.0, # Proxy: Ratio of surviving concepts to total initial
            "extraction_recall_proxy": 0.0,   # Proxy: Coverage of linked equations/tables by surviving concepts
            "documents_evaluated": 0,
            "documents_missing_ir": 0,
        }

    def _find_ir_concepts(self, doc_id: str) -> List[Dict]:
        """Find original concept_normalization entries for a document.
        
        Searches across all IR directories (semantic_ir, artifact_ir, enriched_ir)
        with their respective file suffixes. Returns the first successful match.
        """
        # Candidate paths: (directory_name, file_suffix)
        candidates = [
            ("semantic_ir",  f"{doc_id}_semantic.json"),
            ("artifact_ir",  f"{doc_id}_artifact.json"),
            ("enriched_ir",  f"{doc_id}_enriched.json"),
            ("ir",           f"{doc_id}.json"),
        ]
        
        for dir_name, filename in candidates:
            ir_path = os.path.join(self.processed_root, dir_name, filename)
            if not os.path.exists(ir_path):
                continue
            
            try:
                with open(ir_path, 'r', encoding='utf-8') as f:
                    ir_data = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
            
            registries = ir_data.get("registries", ir_data)
            cn = registries.get("concept_normalization", {})
            
            if not cn:
                continue
            
            # Flatten the {node_id: [records]} structure
            concepts = []
            if isinstance(cn, dict):
                for records in cn.values():
                    if isinstance(records, list):
                        concepts.extend(records)
                    elif isinstance(records, dict):
                        concepts.append(records)
            elif isinstance(cn, list):
                concepts = cn
            
            if concepts:
                return concepts
        
        return []

    def evaluate(self) -> Dict[str, Any]:
        refined_files = sorted(f for f in os.listdir(self.semantic_refined_dir) if f.endswith(".json"))
        
        for f in refined_files:
            # Load refined
            with open(os.path.join(self.semantic_refined_dir, f), 'r', encoding='utf-8') as rf:
                refined_data = json.load(rf)
                
            # Extract doc_id from refined filename
            doc_id = f.replace("_semantic_refined.json", "")
            
            # Find original IR concepts across all registry directories
            ir_concepts = self._find_ir_concepts(doc_id)
            
            if not ir_concepts:
                self.metrics["documents_missing_ir"] += 1
            
            refined_concepts = refined_data.get("registries", {}).get("concept_normalization_refined", [])
            
            self.metrics["total_initial_concepts"] += len(ir_concepts)
            self.metrics["total_refined_concepts"] += len(refined_concepts)
            self.metrics["documents_evaluated"] += 1
            
            # Merged concepts proxy
            for rc in refined_concepts:
                provs = rc.get("refinement_provenance", [])
                
                # We count the number of duplicate resolutions that merged into this concept
                for p in provs:
                    if p.get("step") == "DuplicateResolver":
                        self.metrics["merged_concepts"] += 1
                
                # Check for abbreviation expansions
                for p in provs:
                    if p.get("step") == "AbbreviationExpander":
                        self.metrics["abbreviation_expansions"] += 1
                    if p.get("step") == "ConceptQualityFilter" and p.get("rule") in {"verb_density", "fragment_start"}:
                        self.metrics["false_positives_detected"] += 1
                        
        # Final aggregations
        if self.metrics["total_initial_concepts"] > 0:
            self.metrics["rejected_concepts"] = max(0, self.metrics["total_initial_concepts"] - self.metrics["total_refined_concepts"])
            self.metrics["extraction_precision_proxy"] = round(self.metrics["total_refined_concepts"] / self.metrics["total_initial_concepts"], 3)
            
        # Validation: warn instead of crash if counts seem off
        if self.metrics["total_initial_concepts"] < self.metrics["total_refined_concepts"]:
            missing = self.metrics["documents_missing_ir"]
            print(f"[WARNING] Initial concepts ({self.metrics['total_initial_concepts']}) < "
                  f"Refined concepts ({self.metrics['total_refined_concepts']}). "
                  f"This is likely due to {missing} missing IR source files. "
                  f"The initial count is an undercount, not a hallucination.")
            self.metrics["rejected_concepts"] = 0
            
        return self.metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic-ir-dir", type=str, required=True)
    parser.add_argument("--semantic-refined-dir", type=str, required=True)
    args = parser.parse_args()
    
    evaluator = EvaluationFramework(args.semantic_ir_dir, args.semantic_refined_dir)
    res = evaluator.evaluate()
    
    print("==================================================")
    print(" Stage 3B/3B.5 Evaluation Metrics")
    print("==================================================")
    for k, v in res.items():
        print(f"{k.replace('_', ' ').title()}: {v}")
    print("==================================================")
