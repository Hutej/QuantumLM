import os
import json
import argparse
import random
import statistics

class RefinementExplorer:
    def __init__(self, corpus_dir: str):
        self.ref_dir = os.path.join(corpus_dir, "processed", "semantic_refined")
        self.index = {}
        self._build_index()

    def _build_index(self):
        self.total_initial = 0
        self.total_refined = 0
        self.merged_concepts = []
        self.expanded_abbrevs = []
        self.unresolved_abbrevs = []
        
        if not os.path.exists(self.ref_dir): return
        for f in os.listdir(self.ref_dir):
            if f.endswith(".json"):
                p = os.path.join(self.ref_dir, f)
                try:
                    with open(p, 'r', encoding='utf-8') as fin:
                        data = json.load(fin)
                        for c in data.get("registries", {}).get("concept_normalization_refined", []):
                            name = c.get("canonical_name")
                            if name:
                                self.index[name] = {"concept": c, "file": p}
                except Exception:
                    pass
        
        # We can extract statistics dynamically from index
        for item in self.index.values():
            c = item["concept"]
            provs = c.get("refinement_provenance", [])
            for p in provs:
                if p.get("step") == "DuplicateResolver":
                    self.merged_concepts.append(c)
                elif p.get("step") == "AbbreviationExpander":
                    self.expanded_abbrevs.append(p)
                    
            name = c.get("canonical_name", "")
            if len(name) <= 4 and name.isupper():
                self.unresolved_abbrevs.append(name)
                    
    def show_concept(self, name: str):
        if name not in self.index:
            print(f"Concept '{name}' not found.")
            return
            
        c = self.index[name]["concept"]
        print("\n==================================================")
        print(f" Concept: {name}")
        print("==================================================")
        
        q = c.get("quality_metrics", {})
        print("\n[Quality Metrics]")
        for k, v in q.items():
            print(f" {k.ljust(25)} {v}")
            
        print("\n[Aliases]")
        for a in c.get("aliases", []):
            print(f" - {a}")
            
        print("\n[Refinement Provenance Trace]")
        for p in c.get("refinement_provenance", []):
            print(f" -> [{p.get('step')}] {p.get('original')} => {p.get('transformation')}")
            print(f"    Reason: {p.get('reason')}")
            
    def random_sample(self):
        if not self.index:
            print("No concepts found.")
            return
        name = random.choice(list(self.index.keys()))
        self.show_concept(name)
        
    def search(self, text: str):
        text = text.lower()
        matches = []
        for name, item in self.index.items():
            c = item["concept"]
            if text in name.lower() or any(text in a.lower() for a in c.get("aliases", [])):
                matches.append(item)
        
        print(f"Found {len(matches)} matches for '{text}':")
        for m in matches:
            c = m["concept"]
            print(f"\n- Document ID: {os.path.basename(m['file']).replace('_semantic_refined.json', '')}")
            print(f"  Canonical: {c.get('canonical_name')}")
            print(f"  Aliases:   {', '.join(c.get('aliases', []))}")
            print(f"  Quality:   {c.get('quality_metrics', {}).get('Overall Quality')}")
            
    def show_stats(self):
        print("\n==================================================")
        print(" Refinement Statistics")
        print("==================================================")
        
        scores = [item["concept"].get("quality_metrics", {}).get("Overall Quality", 0) for item in self.index.values()]
        avg_q = statistics.mean(scores) if scores else 0
        
        print(f" Total Refined Concepts: {len(self.index)}")
        print(f" Merged Concepts:        {len(self.merged_concepts)}")
        print(f" Abbreviation Expands:   {len(self.expanded_abbrevs)}")
        print(f" Average Quality Score:  {round(avg_q, 3)}")
        print(f" Unresolved Abbrevs:     {len(self.unresolved_abbrevs)}")
        
        print("\n[Quality Distribution]")
        bins = { "0.0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0 }
        for s in scores:
            if s <= 0.2: bins["0.0-0.2"] += 1
            elif s <= 0.4: bins["0.2-0.4"] += 1
            elif s <= 0.6: bins["0.4-0.6"] += 1
            elif s <= 0.8: bins["0.6-0.8"] += 1
            else: bins["0.8-1.0"] += 1
            
        for k, v in bins.items():
            print(f" {k}: {'*' * min(50, int(v/(max(len(scores), 1))*100))} ({v})")
            
    def show_quality(self, threshold: float):
        matches = [m for m in self.index.values() if m["concept"].get("quality_metrics", {}).get("Overall Quality", 1.0) < threshold]
        print(f"Found {len(matches)} concepts below quality threshold {threshold}:")
        for m in matches:
            c = m["concept"]
            print(f" - {c.get('canonical_name')} (Score: {c.get('quality_metrics', {}).get('Overall Quality')})")
            
    def show_duplicates(self):
        print(f"Showing {len(self.merged_concepts)} merged concepts:")
        for c in self.merged_concepts:
            provs = [p for p in c.get("refinement_provenance", []) if p.get("step") == "DuplicateResolver"]
            print(f"\n Canonical: {c.get('canonical_name')}")
            for p in provs:
                print(f"  Merged: {p.get('original')}")
                
    def show_abbreviations(self):
        print(f"Expanded Abbreviations:")
        for p in self.expanded_abbrevs:
            print(f" {p.get('original')} -> {p.get('transformation')}")
            
        print(f"\nUnresolved Abbreviations:")
        for u in self.unresolved_abbrevs:
            print(f" {u}")
        
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=str, default="quantum_corpus")
    parser.add_argument("--concept", type=str)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--search", type=str)
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--quality", type=float)
    parser.add_argument("--duplicates", action="store_true")
    parser.add_argument("--abbreviations", action="store_true")
    args = parser.parse_args()
    
    explorer = RefinementExplorer(args.corpus_dir)
    
    if args.random: explorer.random_sample()
    elif args.search: explorer.search(args.search)
    elif args.stats: explorer.show_stats()
    elif args.quality is not None: explorer.show_quality(args.quality)
    elif args.duplicates: explorer.show_duplicates()
    elif args.abbreviations: explorer.show_abbreviations()
    elif args.concept: explorer.show_concept(args.concept)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
