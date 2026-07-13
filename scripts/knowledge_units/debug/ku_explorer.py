import os
import json
import argparse
import random

class KnowledgeUnitExplorer:
    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir
        self.ku_dir = os.path.join(corpus_dir, "processed", "knowledge_units")
        self.ku_index = {} # ku_id -> file_path
        self._build_index()

    def _build_index(self):
        if not os.path.exists(self.ku_dir):
            return
        for f in os.listdir(self.ku_dir):
            if f.endswith("_knowledge_units.json"):
                p = os.path.join(self.ku_dir, f)
                try:
                    with open(p, 'r', encoding='utf-8') as f_in:
                        data = json.load(f_in)
                        for ku_id in data.keys():
                            self.ku_index[ku_id] = p
                except:
                    pass

    def _get_ku(self, ku_id: str) -> dict:
        if ku_id not in self.ku_index:
            return None
        with open(self.ku_index[ku_id], 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get(ku_id)
            
    def _print_header(self, text: str):
        print("\n" + "="*50)
        print(f" {text}")
        print("-" * 50 + "\n")
        
    def _print_sub(self, text: str):
        print(f"\n[{text}]")

    def show_ku(self, ku_id: str):
        ku = self._get_ku(ku_id)
        if not ku:
            print(f"Knowledge Unit {ku_id} not found.")
            return
            
        self._print_header(f"Knowledge Unit: {ku.get('canonical_name')}")
        print(f" ID:         {ku_id}")
        print(f" Type:       {ku.get('ku_type')}")
        print(f" Confidence: {ku.get('confidence')}")
        print(f" Aliases:    {', '.join(ku.get('aliases', []))}")
        
        self._print_sub("Summary")
        print(f" {ku.get('summary')}")
        
        self._print_sub("Definitions")
        for item in ku.get("definitions", []):
            print(f" - {item['text_content']}")
            print(f"   (Source: {item['source']['document_id']} -> {item['source']['node_id']})")
            
        self._print_sub("Key Claims")
        for item in ku.get("claims", []):
            print(f" - {item['text_content']}")
            
        self._print_sub("Equations")
        for item in ku.get("equations", []):
            print(f" - {item['text_content']}")
            
        self._print_sub("Tables & Figures")
        print(f" Tables:  {len(ku.get('tables', []))}")
        print(f" Figures: {len(ku.get('figures', []))}")
        
    def show_quality(self, ku_id: str):
        ku = self._get_ku(ku_id)
        if not ku:
            print(f"Knowledge Unit {ku_id} not found.")
            return
            
        self._print_header(f"Quality Metrics: {ku.get('canonical_name')}")
        q = ku.get("quality", {})
        for k, v in q.items():
            print(f" {k.ljust(20)}: {v}")
            
    def show_dependencies(self, ku_id: str):
        ku = self._get_ku(ku_id)
        if not ku:
            print(f"Knowledge Unit {ku_id} not found.")
            return
            
        self._print_header(f"Dependencies: {ku.get('canonical_name')}")
        deps = ku.get("dependencies", [])
        if not deps:
            print(" No explicit dependencies found.")
        else:
            for d in deps:
                target = self._get_ku(d)
                name = target.get("canonical_name") if target else "Unknown KU"
                print(f" -> {name} ({d})")
                
    def show_artifacts(self, ku_id: str):
        ku = self._get_ku(ku_id)
        if not ku:
            print(f"Knowledge Unit {ku_id} not found.")
            return
            
        self._print_header(f"Artifact Grouping: {ku.get('canonical_name')}")
        for field in ["definitions", "claims", "equations", "tables", "figures"]:
            self._print_sub(field.capitalize())
            for i, item in enumerate(ku.get(field, [])):
                print(f" [{i+1}] {item.get('text_content')}")
                
    def show_provenance(self, ku_id: str):
        ku = self._get_ku(ku_id)
        if not ku:
            print(f"Knowledge Unit {ku_id} not found.")
            return
            
        self._print_header(f"Provenance Trace: {ku.get('canonical_name')}")
        for field in ["definitions", "claims", "equations", "tables", "figures"]:
            for item in ku.get(field, []):
                src = item.get("source", {})
                print(f"\n {item.get('item_type')}: {item.get('text_content')[:50]}...")
                print("   ↓ Stage 3D (Knowledge Unit)")
                print(f"   ↓ Stage 3C (Artifact Graph / {src.get('registry')})")
                print(f"   ↓ Stage 3B (Semantic / {src.get('registry')})")
                print(f"   ↓ Stage 3A (Structural)")
                print(f"   ↓ Stage 2  (Doc: {src.get('document_id')} | Node: {src.get('node_id')})")
                
    def show_anchors(self, ku_id: str):
        ku = self._get_ku(ku_id)
        if not ku:
            print(f"Knowledge Unit {ku_id} not found.")
            return
            
        self._print_header(f"Anchor Context: {ku.get('canonical_name')}")
        print(f" Anchor Name:   {ku.get('canonical_name')}")
        print(f" Anchor Type:   {ku.get('ku_type')}")
        print(f" Anchor Source: {ku.get('metadata', {}).get('anchor_source', 'Unknown')}")
        print("\n Reason: This KU exists because the Heuristic Anchor Strategy selected this entity")
        print(" from the prioritized registry output during Step 1 of the synthesis phase.")
        
    def show_coverage(self, ku_id: str):
        ku = self._get_ku(ku_id)
        if not ku:
            print(f"Knowledge Unit {ku_id} not found.")
            return
            
        self._print_header(f"Artifact Coverage: {ku.get('canonical_name')}")
        q = ku.get("quality", {})
        print(f" Definitions: {q.get('definition_coverage', 0) * 100}%")
        print(f" Equations:   {q.get('equation_coverage', 0) * 100}%")
        print(f" Figures:     {q.get('figure_coverage', 0) * 100}%")
        print(f" Tables:      {q.get('table_coverage', 0) * 100}%")
        print(f" Claims:      {q.get('claim_coverage', 0) * 100}%")
        print(f" Citations:   {q.get('citation_coverage', 0) * 100}%")
        
    def show_relationships(self, ku_id: str):
        self.show_dependencies(ku_id)

    def random_sample(self):
        if not self.ku_index:
            print("No KUs available.")
            return
        random_id = random.choice(list(self.ku_index.keys()))
        self.show_ku(random_id)

def main():
    parser = argparse.ArgumentParser(description="Stage 3D Knowledge Unit Explorer")
    parser.add_argument("--corpus-dir", type=str, default="quantum_corpus")
    parser.add_argument("--ku", type=str, help="Inspect a specific KU by ID")
    parser.add_argument("--quality", action="store_true", help="Show quality metrics for the specified KU")
    parser.add_argument("--artifacts", action="store_true", help="Show grouped artifacts")
    parser.add_argument("--provenance", action="store_true", help="Trace provenance back to Stage 2")
    parser.add_argument("--relationships", action="store_true", help="Visualize connected KUs")
    parser.add_argument("--anchors", action="store_true", help="Explain KU anchor source")
    parser.add_argument("--coverage", action="store_true", help="Print artifact coverage percentages")
    parser.add_argument("--dependencies", action="store_true", help="Show dependencies for the specified KU")
    parser.add_argument("--random", action="store_true", help="Show a random KU")
    
    args = parser.parse_args()
    explorer = KnowledgeUnitExplorer(args.corpus_dir)
    
    if args.random:
        explorer.random_sample()
    elif args.ku:
        if args.quality:
            explorer.show_quality(args.ku)
        elif args.artifacts:
            explorer.show_artifacts(args.ku)
        elif args.provenance:
            explorer.show_provenance(args.ku)
        elif args.relationships or args.dependencies:
            explorer.show_relationships(args.ku)
        elif args.anchors:
            explorer.show_anchors(args.ku)
        elif args.coverage:
            explorer.show_coverage(args.ku)
        else:
            explorer.show_ku(args.ku)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
