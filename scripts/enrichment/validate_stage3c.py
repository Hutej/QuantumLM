import os
import sys
import glob
import json
import random
import argparse
from typing import Dict, Any, List

def log_finding(findings: List[Dict[str, Any]], severity: str, category: str, message: str):
    findings.append({"severity": severity, "category": category, "message": message})

def validate_document(data: Dict[str, Any]) -> Dict[str, Any]:
    findings = []
    registries = data.get("registries", {})
    
    math_ns = registries.get("math_semantics", {})
    
    for node_id, records in math_ns.items():
        for rec in records:
            if not rec.get("schema_version"):
                log_finding(findings, "ERROR", "Math Semantics", f"Missing schema_version for {node_id}")
            if not rec.get("source_node_id"):
                log_finding(findings, "CRITICAL", "Math Semantics", f"Missing source_node_id for {node_id}")
            if not rec.get("equation_type"):
                log_finding(findings, "ERROR", "Math Semantics", f"Missing equation_type for {node_id}")
                
            status = rec.get("parser_status")
            if not status:
                log_finding(findings, "ERROR", "Math Semantics", f"Missing parser_status for {node_id}")
            elif status == "ERROR":
                log_finding(findings, "WARNING", "Math Semantics", f"Parser failure on {node_id}")
                
            syms = rec.get("symbols", [])
            if len(syms) != len(set(syms)):
                log_finding(findings, "ERROR", "Math Semantics", f"Duplicate symbols defined in {node_id}")
                
            if "equation_number" not in rec:
                log_finding(findings, "INFO", "Math Semantics", f"Missing equation_number for {node_id}")
                
            if "variable_metadata" not in rec:
                log_finding(findings, "ERROR", "Math Semantics", f"Missing variable_metadata for {node_id}")
                
            if "ast_available" not in rec:
                log_finding(findings, "ERROR", "Math Semantics", f"Missing ast_available for {node_id}")
                
            if "canonical_expression" not in rec:
                log_finding(findings, "ERROR", "Math Semantics", f"Missing canonical_expression for {node_id}")
                
            if "dependency_ids" not in rec:
                log_finding(findings, "ERROR", "Math Semantics", f"Missing dependency_ids for {node_id}")
                
            if rec.get("confidence") is None:
                log_finding(findings, "ERROR", "Math Semantics", f"Missing confidence for {node_id}")
                
    # Validate Table Semantics
    table_ns = registries.get("table_semantics", {})
    for node_id, records in table_ns.items():
        for rec in records:
            if "schema_version" not in rec:
                log_finding(findings, "ERROR", "Table Semantics", f"Missing schema_version for {node_id}")
                
            if "table_type" not in rec:
                log_finding(findings, "ERROR", "Table Semantics", f"Missing table_type for {node_id}")
                
            if "semantic_role" not in rec:
                log_finding(findings, "ERROR", "Table Semantics", f"Missing semantic_role for {node_id}")
                
            if "detected_parameters" not in rec or not isinstance(rec["detected_parameters"], list):
                log_finding(findings, "ERROR", "Table Semantics", f"Missing or invalid detected_parameters for {node_id}")
                
            if "detected_metrics" not in rec or not isinstance(rec["detected_metrics"], list):
                log_finding(findings, "ERROR", "Table Semantics", f"Missing or invalid detected_metrics for {node_id}")
                
            if "detected_units" not in rec or not isinstance(rec["detected_units"], list):
                log_finding(findings, "ERROR", "Table Semantics", f"Missing or invalid detected_units for {node_id}")
                
            if "confidence" not in rec:
                log_finding(findings, "ERROR", "Table Semantics", f"Missing confidence for {node_id}")
            elif not (0.0 <= rec["confidence"] <= 1.0):
                log_finding(findings, "WARNING", "Table Semantics", f"Confidence out of bounds for {node_id}")
                
    # Validate Formula Recovery
    form_ns = registries.get("formula_recovery", {})
    for node_id, records in form_ns.items():
        if node_id not in registries.get("math_semantics", {}) and node_id not in registries.get("equation_enricher", {}):
            log_finding(findings, "WARNING", "Formula Recovery", f"Recovered formula {node_id} has no upstream math reference")
            
        for rec in records:
            if "schema_version" not in rec:
                log_finding(findings, "ERROR", "Formula Recovery", f"Missing schema_version for {node_id}")
                
            if "original_expression" not in rec:
                log_finding(findings, "ERROR", "Formula Recovery", f"Missing original_expression for {node_id}")
                
            if "recovered_expression" not in rec:
                log_finding(findings, "ERROR", "Formula Recovery", f"Missing recovered_expression for {node_id}")
                
            if "recovery_actions" not in rec or not isinstance(rec["recovery_actions"], list):
                log_finding(findings, "ERROR", "Formula Recovery", f"Missing or invalid recovery_actions for {node_id}")
                
            if "recovery_strategy" not in rec:
                log_finding(findings, "ERROR", "Formula Recovery", f"Missing recovery_strategy for {node_id}")
                
            if "confidence" not in rec:
                log_finding(findings, "ERROR", "Formula Recovery", f"Missing confidence for {node_id}")
            elif not (0.0 <= rec["confidence"] <= 1.0):
                log_finding(findings, "WARNING", "Formula Recovery", f"Confidence out of bounds for {node_id}")
                
    # Validate Figure Semantics
    fig_ns = registries.get("figure_semantics", {})
    for node_id, records in fig_ns.items():
        for rec in records:
            if "schema_version" not in rec:
                log_finding(findings, "ERROR", "Figure Semantics", f"Missing schema_version for {node_id}")
                
            if "figure_type" not in rec:
                log_finding(findings, "ERROR", "Figure Semantics", f"Missing figure_type for {node_id}")
                
            if "scientific_role" not in rec:
                log_finding(findings, "ERROR", "Figure Semantics", f"Missing scientific_role for {node_id}")
                
            if "confidence" not in rec:
                log_finding(findings, "ERROR", "Figure Semantics", f"Missing confidence for {node_id}")
            elif not (0.0 <= rec["confidence"] <= 1.0):
                log_finding(findings, "WARNING", "Figure Semantics", f"Confidence out of bounds for {node_id}")
                
            if "linked_concepts" not in rec or not isinstance(rec["linked_concepts"], list):
                log_finding(findings, "ERROR", "Figure Semantics", f"Missing or invalid linked_concepts for {node_id}")
                
            if "linked_equations" not in rec or not isinstance(rec["linked_equations"], list):
                log_finding(findings, "ERROR", "Figure Semantics", f"Missing or invalid linked_equations for {node_id}")
                
    # Validate Cross Artifact Links
    link_ns = registries.get("cross_artifact_links", {})
    for doc_id, records in link_ns.items():
        for rec in records:
            if "edges" not in rec or not isinstance(rec["edges"], list):
                log_finding(findings, "ERROR", "Cross Artifact Links", f"Missing edges for {doc_id}")
                continue
                
            for edge in rec["edges"]:
                if "link_id" not in edge:
                    log_finding(findings, "ERROR", "Cross Artifact Links", f"Missing link_id in edge")
                if "source_node_id" not in edge:
                    log_finding(findings, "ERROR", "Cross Artifact Links", f"Missing source_node_id in edge")
                if "target_node_id" not in edge:
                    log_finding(findings, "ERROR", "Cross Artifact Links", f"Missing target_node_id in edge")
                if "relationship_type" not in edge:
                    log_finding(findings, "ERROR", "Cross Artifact Links", f"Missing relationship_type in edge")
                if "evidence" not in edge:
                    log_finding(findings, "ERROR", "Cross Artifact Links", f"Missing evidence in edge")
                if "reasoning" not in edge:
                    log_finding(findings, "ERROR", "Cross Artifact Links", f"Missing reasoning in edge")
                if "confidence" not in edge:
                    log_finding(findings, "ERROR", "Cross Artifact Links", f"Missing confidence in edge")
                elif not (0.0 <= edge["confidence"] <= 1.0):
                    log_finding(findings, "WARNING", "Cross Artifact Links", f"Confidence out of bounds in edge")
                
    has_errors = any(f["severity"] in ("ERROR", "CRITICAL") for f in findings)
    
    return {
        "success": not has_errors,
        "findings": findings
    }

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Stage 3C Artifact Validator")
    parser.add_argument("--artifact_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\artifact_ir", help="Path to Artifact IR directory")
    parser.add_argument("--sample", type=int, default=None, help="Randomly sample N documents")
    args = parser.parse_args()
    
    files = glob.glob(os.path.join(args.artifact_dir, "*.json"))
    
    if args.sample and args.sample < len(files):
        files = random.sample(files, args.sample)
    else:
        files.sort()
        
    print("==================================================")
    print(" Stage 3C Artifact Validation")
    print(f" Target Dir: {args.artifact_dir}")
    print("==================================================")
    
    total_docs = len(files)
    passed_docs = 0
    failed_docs = 0
    
    severity_counts = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0, "INFO": 0}
    all_findings = []
    
    for file_path in files:
        doc_id = os.path.basename(file_path).replace("_artifact.json", "")
        
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        result = validate_document(data)
        
        for finding in result["findings"]:
            severity_counts[finding["severity"]] += 1
            finding["doc_id"] = doc_id
            all_findings.append(finding)
            
        if result["success"]:
            passed_docs += 1
        else:
            failed_docs += 1
            
    print(f" Documents Checked:  {total_docs}")
    print(f" Passed:             {passed_docs}")
    print(f" Failed:             {failed_docs}")
    print("--------------------------------------------------")
    print(" Severity Summary")
    for sev in ["CRITICAL", "ERROR", "WARNING", "INFO"]:
        print(f" {sev:<17} {severity_counts[sev]}")
    print("==================================================")

if __name__ == "__main__":
    main()
