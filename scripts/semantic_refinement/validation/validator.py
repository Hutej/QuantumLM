"""
Stage 3B.5 Semantic Refinement Validator.

Validates that all architectural constraints of Stage 3B.5 have been met:
1. Concept boundary correctness
2. Abbreviation expansion correctness
3. Concept type correctness
4. Confidence explanation completeness
5. Quality score distribution
6. Provenance completeness
"""

import json
import os
import glob
from typing import Dict, Any, List

class SemanticRefinementValidator:
    
    def __init__(self, semantic_refined_dir: str):
        self.semantic_refined_dir = semantic_refined_dir
        self.stats = {
            "total_concepts": 0,
            "boundary_violations": 0,
            "abbreviation_violations": 0,
            "missing_concept_type": 0,
            "invalid_concept_type": 0,
            "missing_explanation": 0,
            "missing_provenance": 0,
            "provenance_schema_violations": 0,
            "score_distribution": {"0.0-0.25": 0, "0.25-0.50": 0, "0.50-0.70": 0, "0.70-1.0": 0},
            "average_score": 0.0
        }
        
        self.valid_types = {
            "Algorithm", "Model", "Method", "Theory", "Physical Law", "Physical Quantity", 
            "Quantum Gate", "Quantum Circuit", "Quantum Device", "Material", "Dataset", 
            "Benchmark", "Metric", "Loss Function", "Optimization Algorithm", "Hardware", 
            "Programming Framework", "Library", "Organization", "Institution", "Person", 
            "Research Field", "Task", "Mathematical Object", "Chemical", "Biological Entity", 
            "Unknown"
        }
        
    def validate(self) -> Dict[str, Any]:
        files = glob.glob(os.path.join(self.semantic_refined_dir, "*_semantic_refined.json"))
        total_score = 0.0
        
        for f in files:
            with open(f, 'r', encoding='utf-8') as file:
                data = json.load(file)
            
            concepts = data.get("registries", {}).get("concept_normalization_refined", [])
            self.stats["total_concepts"] += len(concepts)
            
            for c in concepts:
                name = c.get("canonical_name", "")
                
                # 1. Concept boundary correctness
                # Strict architectural invariants
                words = name.split()
                words_lower = [w.lower() for w in words]
                
                # Exceeds 8 words
                if len(words) > 8:
                    self.stats["boundary_violations"] += 1
                    print(f"  [FATAL] Exceeds 8 words: '{name}'")
                    
                # Contains finite verb
                finite_verbs = {
                    "is", "are", "was", "were", "be", "been", "being",
                    "have", "has", "had", "having",
                    "do", "does", "did", "will", "would", "shall", "should", "can", "could",
                    "may", "might", "must", "show", "shows", "showed", "demonstrate", "demonstrates",
                    "characterize", "characterizes", "convert", "converting", "converts",
                    "use", "uses", "using", "govern", "governed", "governs"
                }
                if any(w in finite_verbs for w in words_lower):
                    self.stats["boundary_violations"] += 1
                    print(f"  [FATAL] Contains finite verb: '{name}'")
                    
                # Starts with forbidden words
                invalid_starts = {"abstract", "see", "in", "we"}
                if words_lower and words_lower[0] in invalid_starts:
                    self.stats["boundary_violations"] += 1
                    print(f"  [FATAL] Starts with forbidden word '{words_lower[0]}': '{name}'")
                    
                # Contains period or comma
                if "." in name or "," in name:
                    self.stats["boundary_violations"] += 1
                    print(f"  [FATAL] Contains period or comma: '{name}'")
                    
                # 2. Abbreviation expansion correctness
                # Canonical name should not be an abbreviation IF it has been expanded.
                # If it's short and uppercase, we can't tell if it failed expansion or just has no expansion,
                # but if it contains a full sentence, it's a violation.
                if len(name.split()) > 10 and c.get("canonical_name") != c.get("original_mention"):
                    self.stats["abbreviation_violations"] += 1
                    
                # 3. Concept type correctness
                ctype = c.get("concept_type")
                if not ctype:
                    self.stats["missing_concept_type"] += 1
                elif ctype not in self.valid_types:
                    self.stats["invalid_concept_type"] += 1
                    
                # 4. Confidence explanation completeness
                explanation = c.get("confidence_explanation")
                if not explanation or not isinstance(explanation, list) or len(explanation) == 0:
                    self.stats["missing_explanation"] += 1
                    
                # 5. Quality score distribution
                metrics = c.get("quality_metrics", {})
                score = metrics.get("Overall Quality", 0.0)
                total_score += score
                
                if score < 0.25: self.stats["score_distribution"]["0.0-0.25"] += 1
                elif score < 0.50: self.stats["score_distribution"]["0.25-0.50"] += 1
                elif score < 0.70: self.stats["score_distribution"]["0.50-0.70"] += 1
                else: self.stats["score_distribution"]["0.70-1.0"] += 1
                
                # 6. Provenance completeness
                provs = c.get("refinement_provenance", [])
                if not provs:
                    self.stats["missing_provenance"] += 1
                else:
                    for p in provs:
                        if not all(k in p for k in ["step", "algorithm", "original", "transformation", "reason", "timestamp"]):
                            self.stats["provenance_schema_violations"] += 1
                            break # Count once per concept
                            
        if self.stats["total_concepts"] > 0:
            self.stats["average_score"] = round(total_score / self.stats["total_concepts"], 3)
            
        return self.stats

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic-refined-dir", type=str, required=True)
    args = parser.parse_args()
    
    validator = SemanticRefinementValidator(args.semantic_refined_dir)
    stats = validator.validate()
    
    print("==================================================")
    print(" Stage 3B.5 Validation Report")
    print("==================================================")
    for k, v in stats.items():
        if isinstance(v, dict):
            print(f"{k}:")
            for sub_k, sub_v in v.items():
                print(f"  - {sub_k}: {sub_v}")
        else:
            print(f"{k}: {v}")
            
    # Success conditions (Hard Architectural Invariants)
    passed = True
    if stats["boundary_violations"] > 0: passed = False
    if stats["missing_concept_type"] > 0 or stats["invalid_concept_type"] > 0: passed = False
    if stats["missing_explanation"] > 0: passed = False
    if stats["missing_provenance"] > 0 or stats["provenance_schema_violations"] > 0: passed = False
    
    print("==================================================")
    print(f" VALIDATION: {'PASSED' if passed else 'FAILED'}")
    print("==================================================")
