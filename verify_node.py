import sys
import json
import os

def load_json(path):
    if not os.path.exists(path): return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    if len(sys.argv) < 3:
        print("Usage: python verify_node.py <doc_id> <node_id>")
        return

    doc_id = sys.argv[1]
    node_id = sys.argv[2]

    refined_path = f"quantum_corpus/processed/semantic_refined/{doc_id}_semantic_refined.json"
    artifact_path = f"quantum_corpus/processed/artifact_ir/{doc_id}_artifact.json"

    refined_data = load_json(refined_path)
    artifact_data = load_json(artifact_path)

    print("=" * 60)
    print(f" Node Verification: {node_id}")
    print(f" Document: {doc_id}")
    print("=" * 60)

    # 1. Concept Data from semantic_refined
    print("\n[Concept Data from semantic_refined]")
    found_concept = False
    if refined_data:
        regs = refined_data.get("registries", {})
        concepts = regs.get("concept_normalization_refined", [])
        for c in concepts:
            # Check mentions
            mentions = c.get("mentions", [])
            matches_node = False
            for m in mentions:
                loc = m.get("location", {})
                if node_id in loc.get("node_ids", []) or loc.get("paragraph_id") == node_id:
                    matches_node = True
                    break
            
            if matches_node:
                found_concept = True
                print(f"  Canonical Name: {c.get('canonical_name')}")
                print(f"  Aliases:        {c.get('aliases', [])}")
                print(f"  Quality Score:  {c.get('p_valid', 'N/A')} (p_valid)")
                print(f"  Doc Frequency:  {c.get('doc_frequency', 0)}")
                print("-" * 40)
                
    if not found_concept:
        print("  No concept linked to this node_id in semantic_refined.")

    # 2. Artifact Data from artifact_ir
    print("\n[Artifact Data from artifact_ir]")
    if artifact_data:
        regs = artifact_data.get("registries", artifact_data)
        
        # Math Semantics
        math_recs = regs.get("math_semantics", {}).get(node_id, [])
        if math_recs:
            for rec in math_recs:
                print(f"  [Math] Equation Type: {rec.get('equation_type')}")
                print(f"  [Math] Symbols:       {rec.get('symbols')}")
                print(f"  [Math] Expression:    {rec.get('canonical_expression')}")
                
        # Formula Recovery
        form_recs = regs.get("formula_recovery", {}).get(node_id, [])
        if form_recs:
            for rec in form_recs:
                print(f"  [Formula] Recovered LaTeX: {rec.get('recovered_expression')}")
                print(f"  [Formula] Actions:         {rec.get('recovery_actions')}")

        # Table Semantics
        tbl_recs = regs.get("table_semantics", {}).get(node_id, [])
        if tbl_recs:
            for rec in tbl_recs:
                print(f"  [Table] Type:       {rec.get('table_type')}")
                print(f"  [Table] Parameters: {rec.get('detected_parameters')}")
                print(f"  [Table] Metrics:    {rec.get('detected_metrics')}")

        # Figure Semantics
        fig_recs = regs.get("figure_semantics", {}).get(node_id, [])
        if fig_recs:
            for rec in fig_recs:
                print(f"  [Figure] Type: {rec.get('figure_type')}")
                print(f"  [Figure] Role: {rec.get('scientific_role')}")
                print(f"  [Figure] Caption snippet: {str(rec.get('caption'))[:80]}")
                
        # Definitions
        def_ns = regs.get("definition_extraction", {})
        for block, recs in def_ns.items():
            for rec in recs:
                if rec.get("definition_id") == node_id or block == node_id:
                    print(f"  [Definition] Term: {rec.get('term')}")
                    print(f"  [Definition] Text: {rec.get('definition_text')}")
                    
        # Claims
        claim_ns = regs.get("scientific_claims", {})
        for block, recs in claim_ns.items():
            for rec in recs:
                if rec.get("claim_id") == node_id or block == node_id:
                    print(f"  [Claim] Text: {rec.get('claim_text')}")
                    
        # If no artifacts printed
        if not (math_recs or form_recs or tbl_recs or fig_recs):
            # Might be just text, check if definition/claim found
            # (We didn't explicitly track boolean for them, so we just let it be)
            pass

    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
