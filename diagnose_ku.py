import os
import glob
import json

def load_kus():
    ku_dir = os.path.join("quantum_corpus", "processed", "knowledge_units")
    if not os.path.exists(ku_dir):
        print(f"Directory not found: {ku_dir}")
        return []

    all_kus = []
    for file_path in glob.glob(os.path.join(ku_dir, "*.json")):
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                # the file format is a dictionary mapping ku_id -> ku_dict
                for ku_id, ku_data in data.items():
                    all_kus.append(ku_data)
            except Exception as e:
                pass
    return all_kus

def print_ku(ku):
    print("=" * 60)
    print(f" KNOWLEDGE UNIT DIAGNOSTIC")
    print("=" * 60)
    print(f"  Canonical Name: {ku.get('canonical_name', 'N/A')}")
    print(f"  KU ID:          {ku.get('ku_id', 'N/A')}")
    print(f"  Aliases:        {ku.get('aliases', [])}")
    print(f"  Dependencies:   {ku.get('dependencies', [])}")
    print("-" * 60)
    
    defs = ku.get("definitions", [])
    print(f"  [Definitions] ({len(defs)} total)")
    for d in defs[:2]:
        print(f"    - {d.get('text_content')}")
        
    eqs = ku.get("equations", [])
    print(f"\n  [Equations] ({len(eqs)} total)")
    for eq in eqs[:2]:
        print(f"    - {eq.get('text_content')}")
        
    figs = ku.get("figures", [])
    print(f"\n  [Figures] ({len(figs)} total)")
    for fig in figs[:2]:
        role = fig.get('additional_metadata', {}).get('scientific_role', 'Unknown')
        print(f"    - [{role}] {str(fig.get('text_content'))[:100]}...")

    print("=" * 60)

def main():
    kus = load_kus()
    print(f"Loaded {len(kus)} Knowledge Units across all documents.")
    
    # Search for QKD or Hamiltonian
    target_names = ["quantum key distribution", "hamiltonian", "qkd"]
    
    found_ku = None
    # Sort by richness to get the best one if multiple exist
    valid_kus = []
    for ku in kus:
        name = str(ku.get("canonical_name", "")).lower()
        aliases = [str(a).lower() for a in ku.get("aliases", [])]
        
        if any(t in name for t in target_names) or any(t in a for a in aliases for t in target_names):
            valid_kus.append(ku)
            
    if valid_kus:
        # Prioritize QKD if available
        qkd_kus = [ku for ku in valid_kus if "quantum key distribution" in str(ku.get("canonical_name", "")).lower() or "qkd" in [str(a).lower() for a in ku.get("aliases", [])]]
        if qkd_kus:
            qkd_kus.sort(key=lambda x: len(x.get("equations", [])) + len(x.get("definitions", [])) + len(x.get("figures", [])) + len(x.get("dependencies", [])) + len(x.get("aliases", [])), reverse=True)
            found_ku = qkd_kus[0]
        else:
            # Sort by total artifacts (equations + definitions + figures + dependencies)
            valid_kus.sort(key=lambda x: len(x.get("equations", [])) + len(x.get("definitions", [])) + len(x.get("figures", [])) + len(x.get("dependencies", [])) + len(x.get("aliases", [])), reverse=True)
            found_ku = valid_kus[0]
    if found_ku:
        print_ku(found_ku)
    else:
        print("Could not find a KU for 'Quantum Key Distribution' or 'Hamiltonian'.")
        # Just print the first one with definitions and equations
        for ku in kus:
            if ku.get("definitions") and ku.get("equations"):
                print("Printing a random rich KU instead:")
                print_ku(ku)
                break

if __name__ == "__main__":
    main()
