import os
import sys
import glob
import json
import random
import argparse
from typing import Dict, Any, List, Set, Tuple

# Ensure the project root is in the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

def get_node_ids(node: Dict[str, Any], id_set: Set[str], dups: List[str]):
    nid = node.get("id")
    if nid:
        if nid in id_set:
            dups.append(nid)
        id_set.add(nid)
    for child in node.get("children", []):
        get_node_ids(child, id_set, dups)

def extract_node_map(node: Dict[str, Any], node_map: Dict[str, Dict[str, Any]]):
    nid = node.get("id")
    if nid:
        node_map[nid] = node
    for child in node.get("children", []):
        extract_node_map(child, node_map)

def validate_document(ir_path: str, enriched_path: str) -> Dict[str, Any]:
    findings = []
    
    def log_finding(severity: str, category: str, message: str):
        findings.append({"severity": severity, "category": category, "message": message})
        
    inspection = {
        "concepts": [],
        "equations": [],
        "images": [],
        "tables": [],
        "references": []
    }
    
    with open(ir_path, 'r', encoding='utf-8') as f:
        ir_data = json.load(f)
    
    with open(enriched_path, 'r', encoding='utf-8') as f:
        en_data = json.load(f)
        
    doc_id = ir_data.get("document_id")
    en_doc_id = en_data.get("document_id")
    
    # 1. IR Integrity
    if doc_id != en_doc_id:
        log_finding("ERROR", "IR Integrity", f"Document ID mismatch: IR({doc_id}) != Enriched({en_doc_id})")
        
    # Check unique nodes
    node_ids = set()
    dup_nodes = []
    
    root_node = ir_data.get("root_node")
    if root_node:
        get_node_ids(root_node, node_ids, dup_nodes)
    for furn in ir_data.get("furniture", []):
        get_node_ids(furn, node_ids, dup_nodes)
        
    if dup_nodes:
        log_finding("ERROR", "IR Integrity", f"Duplicate node IDs found: {len(dup_nodes)}")
        
    # Build fast lookup
    node_map = {}
    if root_node:
        extract_node_map(root_node, node_map)
    for furn in ir_data.get("furniture", []):
        extract_node_map(furn, node_map)
        
    registries = en_data.get("registries", {})
    sec_ns = registries.get("section_enricher", {})
    cap_ns = registries.get("caption_enricher", {})
    eq_ns = registries.get("equation_enricher", {})
    tab_ns = registries.get("table_enricher", {})
    img_ns = registries.get("image_enricher", {})
    ref_ns = registries.get("reference_enricher", {})
    con_ns = registries.get("concept_enricher", {})
    
    # 2. Registry Integrity
    def check_node(nid, source_reg):
        if nid and nid not in node_ids:
            log_finding("ERROR", "Registry Integrity", f"{source_reg} references invalid node ID: {nid}")
            return False
        return True
        
    for k in sec_ns: check_node(k, "section_enricher")
    for k in cap_ns: check_node(k, "caption_enricher")
    for k in eq_ns: check_node(k, "equation_enricher")
    for k in tab_ns: check_node(k, "table_enricher")
    for k in img_ns: check_node(k, "image_enricher")
    for k in ref_ns: check_node(k, "reference_enricher")
    for k in con_ns: check_node(k, "concept_enricher")
    
    # Duplicate Record Detection (per namespace)
    # Usually a node should only have one aggregated record block
    if len(con_ns) < sum(len(v) for v in con_ns.values()) / 2: # heuristic if there are vastly more records than nodes
        pass # Expected for concepts since multiple concepts can be found per paragraph
        
    # 3. Cross Registry Consistency & Inspections
    # Equations
    for eq_id, records in eq_ns.items():
        for rec in records:
            p_sec = rec.get("parent_section")
            if p_sec and p_sec not in sec_ns:
                log_finding("ERROR", "Equation", f"Equation {eq_id} references invalid parent_section: {p_sec}")
            if not rec.get("latex"):
                log_finding("INFO", "Equation", f"Equation {eq_id} missing optional 'latex' field (OCR failure expected)")
                
            inspection["equations"].append({
                "equation_id": eq_id,
                "latex": (rec.get("latex") or "")[:150] + "...",
                "variables": rec.get("extracted_variables", []),
                "section": rec.get("section_path", [])
            })
            
    # Images
    for img_id, records in img_ns.items():
        for rec in records:
            p_sec = rec.get("parent_section")
            if p_sec and p_sec not in sec_ns:
                log_finding("ERROR", "Image", f"Image {img_id} references invalid parent_section: {p_sec}")
            cap_id = rec.get("caption_id")
            if cap_id and cap_id not in cap_ns:
                log_finding("ERROR", "Image", f"Image {img_id} references invalid caption: {cap_id}")
            if not rec.get("caption_text"):
                log_finding("WARNING", "Image", f"Image {img_id} missing caption text")
                
            inspection["images"].append({
                "image_id": img_id,
                "caption": rec.get("caption_text", ""),
                "page": rec.get("page_number"),
                "section": rec.get("section_path", []),
                "linked_references": rec.get("linked_reference_ids", [])
            })
            
    # Tables
    for tab_id, records in tab_ns.items():
        for rec in records:
            p_sec = rec.get("parent_section")
            if p_sec and p_sec not in sec_ns:
                log_finding("ERROR", "Table", f"Table {tab_id} references invalid parent_section: {p_sec}")
                
            inspection["tables"].append({
                "table_id": tab_id,
                "caption": rec.get("caption_text", ""),
                "rows": rec.get("row_count"),
                "columns": rec.get("col_count"),
                "section": rec.get("section_path", [])
            })
            
    # Captions
    for cap_id, records in cap_ns.items():
        for rec in records:
            link_id = rec.get("linked_object_id")
            if link_id and link_id not in node_ids:
                log_finding("ERROR", "Caption", f"Caption {cap_id} links to invalid object: {link_id}")
                
    # References
    for ref_id, records in ref_ns.items():
        for rec in records:
            for ref in rec.get("references", []):
                t_id = ref.get("target_node_id")
                if t_id and t_id not in node_ids:
                    log_finding("ERROR", "Reference", f"Reference in {ref_id} targets invalid node: {t_id}")
                
                if ref.get("resolved") and not t_id:
                    log_finding("ERROR", "Reference", f"Reference in {ref_id} is marked resolved but missing target")
                    
                node_data = node_map.get(ref_id, {})
                ref_text = node_data.get("text") or node_data.get("orig_text") or ""
                inspection["references"].append({
                    "source_id": ref_id,
                    "reference_text": ref_text[:150] + "...",
                    "resolved_target": t_id,
                    "resolved": ref.get("resolved", False)
                })

    # Concepts
    for con_id, records in con_ns.items():
        node_data = node_map.get(con_id, {})
        text = node_data.get("text") or node_data.get("orig_text") or ""
        
        concepts_extracted = []
        for rec in records:
            loc = rec.get("location", {})
            p_sec = loc.get("section_id")
            if p_sec and p_sec not in sec_ns:
                log_finding("ERROR", "Concept", f"Concept in {con_id} references invalid section: {p_sec}")
            if not p_sec:
                log_finding("INFO", "Concept", f"Concept in {con_id} missing section (likely preamble or loose text)")
                
            concepts_extracted.append({
                "name": rec.get("canonical_name"),
                "confidence": rec.get("confidence")
            })
            
        if concepts_extracted:
            inspection["concepts"].append({
                "paragraph_id": con_id,
                "paragraph_text": text[:250] + "...",
                "section": records[0].get("location", {}).get("section_id"),
                "extracted_concepts": concepts_extracted
            })
            
    # A document is only "invalid" if it has ERRORS or CRITICALS
    has_errors = any(f["severity"] in ("ERROR", "CRITICAL") for f in findings)
    
    return {
        "document_id": doc_id,
        "valid": not has_errors,
        "findings": findings,
        "inspection": inspection
    }

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Stage 3 Validator")
    parser.add_argument("--ir_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\ir", help="Path to canonical IR directory")
    parser.add_argument("--en_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\enriched_ir", help="Path to enriched IR directory")
    parser.add_argument("--out_dir", type=str, default=r"d:\QuantumLM\quantum_corpus\processed\validation", help="Output directory")
    parser.add_argument("--sample", type=int, default=None, help="Randomly sample N documents")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    
    en_files = glob.glob(os.path.join(args.en_dir, "*_enriched.json"))
    
    if args.sample and args.sample < len(en_files):
        en_files = random.sample(en_files, args.sample)
    else:
        en_files.sort()
        
    total_docs = len(en_files)
    
    print(f"==================================================")
    print(f" QuantumLM Stage 3 Validation")
    print(f" Documents queued: {total_docs}")
    print(f"==================================================")
    
    passed = 0
    failed = 0
    
    all_findings = []
    
    validation_report = []
    full_inspection = {
        "concepts": [],
        "equations": [],
        "images": [],
        "tables": [],
        "references": []
    }
    
    for i, en_file in enumerate(en_files):
        basename = os.path.basename(en_file)
        doc_id = basename.replace("_enriched.json", "")
        ir_file = os.path.join(args.ir_dir, f"{doc_id}.json")
        
        print(f"[{i+1}/{total_docs}] Validating {doc_id}...", end="", flush=True)
        
        if not os.path.exists(ir_file):
            print(" MISSING IR")
            failed += 1
            all_findings.append({"severity": "CRITICAL", "category": "IR Integrity", "message": "Missing source IR file"})
            validation_report.append({"document_id": doc_id, "findings": [{"severity": "CRITICAL", "category": "IR Integrity", "message": "Missing source IR file"}]})
            continue
            
        try:
            res = validate_document(ir_file, en_file)
            all_findings.extend(res["findings"])
            
            error_count = sum(1 for f in res["findings"] if f["severity"] in ("CRITICAL", "ERROR"))
            
            if res["valid"]:
                print(" OK")
                passed += 1
            else:
                print(f" {error_count} ERRORS")
                failed += 1
                
            if res["findings"]:
                validation_report.append({
                    "document_id": doc_id,
                    "findings": res["findings"]
                })
                
            # Accumulate inspections
            full_inspection["concepts"].extend(res["inspection"]["concepts"])
            full_inspection["equations"].extend(res["inspection"]["equations"])
            full_inspection["images"].extend(res["inspection"]["images"])
            full_inspection["tables"].extend(res["inspection"]["tables"])
            full_inspection["references"].extend(res["inspection"]["references"])
            
        except Exception as e:
            print(f" CRASH ({type(e).__name__})")
            failed += 1
            all_findings.append({"severity": "CRITICAL", "category": "Execution", "message": f"Crash during validation: {str(e)}"})
            validation_report.append({
                "document_id": doc_id,
                "findings": [{"severity": "CRITICAL", "category": "Execution", "message": f"Crash during validation: {str(e)}"}]
            })
            
    # Aggregate stats
    severity_counts = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0, "INFO": 0}
    category_counts = {}
    
    for f in all_findings:
        sev = f["severity"]
        cat = f["category"]
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        
        if cat not in category_counts:
            category_counts[cat] = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0, "INFO": 0, "TOTAL": 0}
        category_counts[cat][sev] += 1
        category_counts[cat]["TOTAL"] += 1

    print("\n==================================================")
    print(" Validation Complete")
    print("==================================================")
    print(f" Documents Checked:  {total_docs}")
    print(f" Passed:             {passed}")
    print(f" Failed:             {failed}")
    print("--------------------------------------------------")
    print(" Severity Summary")
    print(f" CRITICAL:           {severity_counts['CRITICAL']}")
    print(f" ERROR:              {severity_counts['ERROR']}")
    print(f" WARNING:            {severity_counts['WARNING']}")
    print(f" INFO:               {severity_counts['INFO']}")
    print("==================================================")
    print(" Category Summary")
    for cat, counts in sorted(category_counts.items(), key=lambda x: x[1]["TOTAL"], reverse=True):
        print(f" {cat:<18} (Total: {counts['TOTAL']})")
        if counts['CRITICAL'] > 0: print(f"   - CRITICAL: {counts['CRITICAL']}")
        if counts['ERROR'] > 0:    print(f"   - ERROR:    {counts['ERROR']}")
        if counts['WARNING'] > 0:  print(f"   - WARNING:  {counts['WARNING']}")
        if counts['INFO'] > 0:     print(f"   - INFO:     {counts['INFO']}")
    print("==================================================")
    print(f" Concept Samples:    {len(full_inspection['concepts'])}")
    print(f" Equation Samples:   {len(full_inspection['equations'])}")
    print(f" Image Samples:      {len(full_inspection['images'])}")
    print(f" Table Samples:      {len(full_inspection['tables'])}")
    print(f" Reference Samples:  {len(full_inspection['references'])}")
    print("==================================================")
    
    summary = {
        "documents_checked": total_docs,
        "passed": passed,
        "failed": failed,
        "severity_counts": severity_counts,
        "category_counts": category_counts,
        "samples": {k: len(v) for k, v in full_inspection.items()}
    }
    
    with open(os.path.join(args.out_dir, "summary.json"), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
        
    with open(os.path.join(args.out_dir, "validation_report.json"), 'w', encoding='utf-8') as f:
        json.dump(validation_report, f, indent=2)
        
    with open(os.path.join(args.out_dir, "inspection_report.json"), 'w', encoding='utf-8') as f:
        json.dump(full_inspection, f, indent=2)
        
    print(f" Reports written to: {args.out_dir}")

if __name__ == "__main__":
    main()
