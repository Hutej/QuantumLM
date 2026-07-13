import os
import json
import glob

# --- CONFIGURATION ---
# Update this path to where your Stage 3B output JSONs are actually stored
STAGE_3B_DIR = "quantum_corpus/processed/semantic_ir" 
SEARCH_TERMS = ["hamiltonian", "quantum key distribution", "bell state"]

def find_concepts(data, terms):
    """Recursively search JSON for concepts matching our terms."""
    if isinstance(data, dict):
        # Check if this dict looks like a concept/registry item
        name = data.get("canonical_name") or data.get("surface_form") or data.get("name") or data.get("text", "")
        if name and any(term in name.lower() for term in terms):
            return data
        
        # Recurse into values
        for v in data.values():
            result = find_concepts(v, terms)
            if result:
                return result
                
    elif isinstance(data, list):
        for item in data:
            result = find_concepts(item, terms)
            if result:
                return result
    return None

def run_diagnosis():
    print("--- QuantumLM Stage 3B Diagnostic ---")
    
    if not os.path.exists(STAGE_3B_DIR):
        print(f"ERROR: Directory not found: {STAGE_3B_DIR}")
        print("Please update the STAGE_3B_DIR variable in this script.")
        return

    files = glob.glob(os.path.join(STAGE_3B_DIR, "*.json"))[:5] # Check first 5 files
    if not files:
        print("No JSON files found in the directory.")
        return

    for file_path in files:
        print(f"\nInspecting: {os.path.basename(file_path)}")
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except Exception as e:
                print(f"  [ERROR] Could not parse JSON: {e}")
                continue

        # 1. Print top-level keys to understand the schema
        if isinstance(data, dict):
            print(f"  Top-level keys: {list(data.keys())}")
            if "registries" in data:
                print(f"  Registry keys: {list(data['registries'].keys())}")

        # 2. Search for our missing science terms
        for term in SEARCH_TERMS:
            found_concept = find_concepts(data, [term])
            if found_concept:
                print(f"\n  [FOUND] '{term}' in this file:")
                print(f"  Data Structure: {json.dumps(found_concept, indent=2)[:500]}")
            else:
                print(f"\n  [MISSING] '{term}' was NOT found in this file's JSON.")

if __name__ == "__main__":
    run_diagnosis()