import os
import json
import argparse
import random

def log_finding(findings, severity, category, message):
    findings.append({"severity": severity, "category": category, "message": message})

def validate_ku(ku_id, ku, findings):
    # Schema validation
    if "schema_version" not in ku:
        log_finding(findings, "ERROR", "Schema", f"Missing schema_version for {ku_id}")
    if "canonical_name" not in ku:
        log_finding(findings, "ERROR", "Schema", f"Missing canonical_name for {ku_id}")
    if "ku_type" not in ku:
        log_finding(findings, "ERROR", "Schema", f"Missing ku_type for {ku_id}")
        
    # Provenance Validation
    for field in ["definitions", "claims", "equations", "tables", "figures"]:
        items = ku.get(field, [])
        for i, item in enumerate(items):
            if "source" not in item:
                log_finding(findings, "ERROR", "Provenance", f"Missing source in {field}[{i}] for {ku_id}")
            else:
                source = item["source"]
                if "document_id" not in source or "node_id" not in source or "registry" not in source:
                    log_finding(findings, "ERROR", "Provenance", f"Dangling provenance pointer in {field}[{i}] for {ku_id}")
                    
    # Quality/Confidence Validation
    if "confidence" not in ku or not (0.0 <= ku["confidence"] <= 1.0):
        log_finding(findings, "ERROR", "Quality", f"Invalid confidence score for {ku_id}")
        
    if "quality" not in ku:
        log_finding(findings, "ERROR", "Quality", f"Missing quality block for {ku_id}")
        
    # Extended validations
    # Abbreviation Selected as canonical when expansion exists
    if len(ku.get("canonical_name", "")) <= 4 and ku.get("canonical_name", "").isupper():
        log_finding(findings, "WARNING", "Naming", f"Abbreviation used as canonical name for {ku_id} ({ku['canonical_name']})")
        
    if not ku.get("definitions"):
        log_finding(findings, "WARNING", "Completeness", f"Missing definitions for {ku_id}")
        
    if ku.get("equations") and not (ku.get("definitions") or ku.get("claims")):
        log_finding(findings, "WARNING", "Completeness", f"Orphan equations without claims/definitions for {ku_id}")
        
    if not ku.get("aliases"):
        log_finding(findings, "WARNING", "Completeness", f"Empty aliases for {ku_id}")
        
    if not ku.get("summary"):
        log_finding(findings, "WARNING", "Completeness", f"Empty summary for {ku_id}")
        
    art_count = len(ku.get("equations", [])) + len(ku.get("figures", [])) + len(ku.get("tables", []))
    if art_count == 0:
        log_finding(findings, "WARNING", "Completeness", f"Missing supporting evidence for {ku_id}")

def main():
    parser = argparse.ArgumentParser(description="Stage 3D Knowledge Unit Validator")
    parser.add_argument("--corpus-dir", type=str, default="quantum_corpus", help="Path to corpus directory")
    parser.add_argument("--sample", type=int, default=0, help="Number of files to sample (0 for all)")
    args = parser.parse_args()

    ku_dir = os.path.join(args.corpus_dir, "processed", "knowledge_units")
    
    if not os.path.exists(ku_dir):
        print(f"Error: KU directory {ku_dir} does not exist.")
        return
        
    print("==================================================")
    print(" Stage 3D Knowledge Unit Validation")
    print(f" Target Dir: {ku_dir}")
    print("==================================================")
    
    files = [f for f in os.listdir(ku_dir) if f.endswith("_knowledge_units.json")]
    
    if args.sample > 0 and len(files) > args.sample:
        files = random.sample(files, args.sample)
        print(f" Sampling {args.sample} random files...")
        
    findings = []
    processed = 0
    ku_count = 0
    seen_kus = set()
    
    for f_name in files:
        file_path = os.path.join(ku_dir, f_name)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            processed += 1
            ku_count += len(data)
            seen_kus = set()
            
            for ku_id, ku in data.items():
                if ku_id in seen_kus:
                    log_finding(findings, "ERROR", "Identity", f"Duplicate KU ID within document {f_name}: {ku_id}")
                seen_kus.add(ku_id)
                validate_ku(ku_id, ku, findings)
                
        except json.JSONDecodeError:
            log_finding(findings, "CRITICAL", "File Format", f"Invalid JSON in {f_name}")
        except Exception as e:
            log_finding(findings, "CRITICAL", "Runtime", f"Error processing {f_name}: {str(e)}")

    has_errors = any(f["severity"] in ("ERROR", "CRITICAL") for f in findings)
    
    print(f" Documents Checked:  {processed}")
    print(f" KUs Validated:      {ku_count}")
    print(f" Passed:             {processed if not has_errors else processed - 1}")
    print(f" Failed:             {1 if has_errors else 0}")
    print("-" * 50)
    print(" Severity Summary")
    
    sev_counts = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0, "INFO": 0}
    for f in findings: sev_counts[f["severity"]] += 1
        
    for sev, count in sev_counts.items():
        print(f" {sev.ljust(17)} {count}")
        
    if findings:
        print("==================================================")
        print(" Top Findings:")
        for f in findings[:20]:
            print(f" [{f['severity']}] {f['category']}: {f['message']}")
        if len(findings) > 20:
            print(f" ... and {len(findings) - 20} more issues.")
    print("==================================================")
    
if __name__ == "__main__":
    main()
