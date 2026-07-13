import os
import json
import argparse
import random

def log_finding(findings, severity, category, message, doc_id=""):
    findings.append({"severity": severity, "category": category, "message": message, "doc_id": doc_id})

def validate_concept(c, findings, doc_id):
    name = c.get("canonical_name", "")
    
    if not name:
        log_finding(findings, "ERROR", "Format", "Missing canonical_name", doc_id)
        
    if name.isupper() and len(name) <= 4:
        log_finding(findings, "WARNING", "Naming", f"Abbreviation preserved without expansion: {name}", doc_id)
        
    if "quality_metrics" not in c:
        log_finding(findings, "ERROR", "Quality", f"Missing quality_metrics for '{name}'", doc_id)
    else:
        q = c["quality_metrics"]
        if not (0 <= q.get("Overall Quality", 0) <= 1.0):
            log_finding(findings, "ERROR", "Quality", f"Overall Quality out of bounds for '{name}'", doc_id)
            
    if "refinement_provenance" not in c:
        log_finding(findings, "ERROR", "Provenance", f"Missing refinement_provenance for '{name}'", doc_id)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=str, default="quantum_corpus")
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    
    ref_dir = os.path.join(args.corpus_dir, "processed", "semantic_refined")
    
    if not os.path.exists(ref_dir):
        print(f"Error: Directory {ref_dir} does not exist.")
        return
        
    files = sorted(f for f in os.listdir(ref_dir) if f.endswith(".json"))
    if args.sample > 0 and len(files) > args.sample:
        files = random.sample(files, args.sample)
        
    findings = []
    processed = 0
    concept_count = 0
    failed_docs = set()
    
    for f_name in files:
        file_path = os.path.join(ref_dir, f_name)
        doc_id = f_name.replace("_semantic_refined.json", "")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            processed += 1
            concepts = data.get("registries", {}).get("concept_normalization_refined", [])
            concept_count += len(concepts)
            
            doc_findings_before = len(findings)
            
            seen = set()
            for c in concepts:
                name = c.get("canonical_name")
                if name in seen:
                    log_finding(findings, "ERROR", "Identity", f"Duplicate concept not merged: {name}", doc_id)
                seen.add(name)
                validate_concept(c, findings, doc_id)
            
            # Check if this document had any ERROR or CRITICAL findings
            doc_errors = [f for f in findings[doc_findings_before:] if f["severity"] in ("ERROR", "CRITICAL")]
            if doc_errors:
                failed_docs.add(doc_id)
                
        except Exception as e:
            log_finding(findings, "CRITICAL", "Runtime", f"Error loading {f_name}: {str(e)}", doc_id)
            failed_docs.add(doc_id)

    num_failed = len(failed_docs)
    
    print("==================================================")
    print(" Stage 3B.5 Validation")
    print("==================================================")
    print(f" Documents Checked:  {processed}")
    print(f" Concepts Validated: {concept_count}")
    print(f" Passed:             {processed - num_failed}")
    print(f" Failed:             {num_failed}")
    print("--------------------------------------------------")
    
    sev_counts = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0, "INFO": 0}
    for f in findings: sev_counts[f["severity"]] += 1
        
    for sev, count in sev_counts.items():
        print(f" {sev.ljust(17)} {count}")

    # Always print ERROR and CRITICAL findings first, with document IDs
    error_findings = [f for f in findings if f["severity"] in ("ERROR", "CRITICAL")]
    if error_findings:
        print("==================================================")
        print(f" Errors & Criticals ({len(error_findings)}):")
        for f in error_findings:
            print(f" [{f['severity']}] [{f['doc_id']}] {f['category']}: {f['message']}")

    # Print failed document summary
    if failed_docs:
        print("==================================================")
        print(f" Failed Documents ({num_failed}):")
        for doc_id in sorted(failed_docs):
            doc_errors = [f for f in findings if f["doc_id"] == doc_id and f["severity"] in ("ERROR", "CRITICAL")]
            print(f"   {doc_id} ({len(doc_errors)} errors)")
            for e in doc_errors[:5]:
                print(f"     -> {e['category']}: {e['message']}")

    # Then print top warnings
    warning_findings = [f for f in findings if f["severity"] == "WARNING"]
    if warning_findings:
        print("==================================================")
        print(f" Top Warnings (showing 20 of {len(warning_findings)}):")
        for f in warning_findings[:20]:
            print(f" [{f['severity']}] {f['category']}: {f['message']}")
            
if __name__ == "__main__":
    main()
