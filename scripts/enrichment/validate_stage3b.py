import os
import sys
import glob
import json
import random
import argparse
from typing import Dict, Any, List

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def validate_semantic_document(semantic_ir_path: str) -> Dict[str, Any]:
    findings = []
    
    def log_finding(severity: str, category: str, message: str):
        findings.append({"severity": severity, "category": category, "message": message})
        
    try:
        with open(semantic_ir_path, 'r', encoding='utf-8') as f:
            semantic_doc = json.load(f)
    except Exception as e:
        log_finding("CRITICAL", "Execution", f"Failed to load semantic document: {e}")
        return {"document_id": "unknown", "valid": False, "findings": findings}
        
    doc_id = semantic_doc.get("document_id")
    if not doc_id:
        log_finding("ERROR", "IR Integrity", "Missing document_id in Semantic IR")
        
    registries = semantic_doc.get("registries", {})
    abbr_ns = registries.get("abbreviation_resolution", {})
    cnorm_ns = registries.get("concept_normalization", {})
    ent_ns = registries.get("entity_linking", {})
    def_ns = registries.get("definition_extraction", {})
    claim_ns = registries.get("scientific_claims", {})
    cit_ns = registries.get("citation_context", {})
    fig_ns = registries.get("figure_understanding", {})
    
    # Concept Normalization Validator
    for node_id, records in cnorm_ns.items():
        for rec in records:
            if not rec.get("canonical_name"):
                log_finding("ERROR", "Concept Normalization", f"Concept in {node_id} missing canonical_name")
            if not rec.get("original_mention"):
                log_finding("ERROR", "Concept Normalization", f"Concept in {node_id} missing original_mention")
                
    # Abbreviation Validator
    abbr_seen = set()
    for node_id, records in abbr_ns.items():
        for rec in records:
            abbr = rec.get("abbreviation")
            if not abbr:
                log_finding("ERROR", "Abbreviation", f"Missing abbreviation field in {node_id}")
            if abbr in abbr_seen:
                log_finding("ERROR", "Abbreviation", f"Duplicate abbreviation defined: {abbr}")
            abbr_seen.add(abbr)
            
    # Entity Linking Validator
    ent_seen = set()
    for node_id, records in ent_ns.items():
        for rec in records:
            e_id = rec.get("entity_id")
            if not e_id:
                log_finding("ERROR", "Entity Linking", f"Entity missing ID in {node_id}")
            if e_id in ent_seen:
                log_finding("ERROR", "Entity Linking", f"Duplicate entity ID defined: {e_id}")
            ent_seen.add(e_id)
            if not rec.get("referenced_nodes"):
                log_finding("WARNING", "Entity Linking", f"Entity {e_id} has no referenced nodes")
                
    # Definition Extraction Validator
    def_seen = set()
    for node_id, records in def_ns.items():
        for rec in records:
            d_id = rec.get("definition_id")
            if not d_id:
                log_finding("ERROR", "Definition", f"Definition missing ID in {node_id}")
            if d_id in def_seen:
                log_finding("ERROR", "Definition", f"Duplicate definition ID defined: {d_id}")
            def_seen.add(d_id)
            if not rec.get("concept"):
                log_finding("ERROR", "Definition", f"Definition {d_id} missing concept")
            if not rec.get("definition_text"):
                log_finding("ERROR", "Definition", f"Definition {d_id} missing text")
                
    # Scientific Claims Validator
    claim_seen = set()
    for node_id, records in claim_ns.items():
        for rec in records:
            c_id = rec.get("claim_id")
            if not c_id:
                log_finding("ERROR", "Claim", f"Claim missing ID in {node_id}")
            if c_id in claim_seen:
                log_finding("ERROR", "Claim", f"Duplicate claim ID defined: {c_id}")
            claim_seen.add(c_id)
            if not rec.get("claim_text"):
                log_finding("ERROR", "Claim", f"Claim {c_id} missing text")
            if not rec.get("claim_type"):
                log_finding("ERROR", "Claim", f"Claim {c_id} missing type")
                
    # Citation Context Validator
    cit_seen = set()
    for node_id, records in cit_ns.items():
        for rec in records:
            c_id = rec.get("citation_id")
            if not c_id:
                log_finding("ERROR", "Citation", f"Citation missing ID in {node_id}")
            if c_id in cit_seen:
                log_finding("ERROR", "Citation", f"Duplicate citation ID defined: {c_id}")
            cit_seen.add(c_id)
            if not rec.get("citation_text"):
                log_finding("ERROR", "Citation", f"Citation {c_id} missing text")
            c_type = rec.get("citation_type")
            if not c_type:
                log_finding("ERROR", "Citation", f"Citation {c_id} missing type")
            if c_type not in ["Background", "Related Work", "Method Adoption", "Comparison", "Extension", "Validation", "Performance Comparison", "Limitation", "Contradiction", "Future Work", "Unknown"]:
                log_finding("WARNING", "Citation", f"Citation {c_id} has unrecognized type: {c_type}")
                
    # Figure Understanding Validator
    fig_seen = set()
    for node_id, records in fig_ns.items():
        for rec in records:
            f_id = rec.get("figure_id")
            if not f_id:
                log_finding("ERROR", "Figure", f"Figure semantic record missing ID in {node_id}")
            if f_id in fig_seen:
                log_finding("ERROR", "Figure", f"Duplicate figure semantic ID defined: {f_id}")
            fig_seen.add(f_id)
            f_type = rec.get("figure_type")
            if not f_type:
                log_finding("ERROR", "Figure", f"Figure {f_id} missing type")
            if f_type not in ["Architecture Diagram", "Flowchart", "Experimental Setup", "Quantum Circuit", "Circuit Diagram", "Result Plot", "Performance Graph", "Heatmap", "Molecule", "Algorithm Pipeline", "Timeline", "Unknown"]:
                log_finding("WARNING", "Figure", f"Figure {f_id} has unrecognized type: {f_type}")
                
    has_errors = any(f["severity"] in ("ERROR", "CRITICAL") for f in findings)
    
    return {
        "document_id": doc_id,
        "valid": not has_errors,
        "findings": findings
    }

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Stage 3B Semantic Validator")
    parser.add_argument("--semantic_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\semantic_ir", help="Path to Semantic IR directory")
    parser.add_argument("--sample", type=int, default=None, help="Randomly sample N documents")
    args = parser.parse_args()
    
    files = glob.glob(os.path.join(args.semantic_dir, "*.json"))
    
    if args.sample and args.sample < len(files):
        files = random.sample(files, args.sample)
    else:
        files.sort()
        
    print("==================================================")
    print(" Stage 3B Validation")
    print(f" Target Dir: {args.semantic_dir}")
    print("==================================================")
    
    total_docs = len(files)
    passed = 0
    failed = 0
    severity_counts = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0, "INFO": 0}
    category_counts = {}
    
    for i, file_path in enumerate(files):
        result = validate_semantic_document(file_path)
        if result["valid"]:
            passed += 1
        else:
            failed += 1
            
        for finding in result["findings"]:
            sev = finding["severity"]
            cat = finding["category"]
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
            if cat not in category_counts:
                category_counts[cat] = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0, "INFO": 0}
            category_counts[cat][sev] += 1
            
    print(f" Documents Checked:  {total_docs}")
    print(f" Passed:             {passed}")
    print(f" Failed:             {failed}")
    print("--------------------------------------------------")
    print(" Severity Summary")
    for sev, count in severity_counts.items():
        print(f" {sev+':':<17} {count}")
    print("==================================================")

if __name__ == "__main__":
    main()
