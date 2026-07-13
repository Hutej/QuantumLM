import os
import sys
import json
import argparse
from typing import Dict, Any, List 

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

class CorpusExplorer:
    def __init__(self, doc_id: str, corpus_dir: str = r"d:\QuantumLM\quantum_corpus"):
        self.doc_id = doc_id
        
        # Paths
        self.ir_path = os.path.join(corpus_dir, "processed", "ir", f"{doc_id}.json")
        self.en_path = os.path.join(corpus_dir, "processed", "enriched_ir", f"{doc_id}_enriched.json")
        self.sem_path = os.path.join(corpus_dir, "processed", "semantic_ir", f"{doc_id}_semantic.json")
        self.art_path = os.path.join(corpus_dir, "processed", "artifact_ir", f"{doc_id}_artifact.json")
        
        # Load Data
        self.ir_data = self._load_json(self.ir_path)
        self.en_data = self._load_json(self.en_path)
        self.sem_data = self._load_json(self.sem_path)
        self.art_data = self._load_json(self.art_path)
        
        if not self.ir_data:
            print(f"Error: Could not load IR for document {doc_id}.")
            sys.exit(1)
            
        self.en_reg = self.en_data.get("registries", {}) if self.en_data else {}
        self.sem_reg = self.sem_data.get("registries", {}) if self.sem_data else {}
        self.art_reg = self.art_data.get("registries", {}) if self.art_data else {}
        
        self.node_map = {}
        if "root_node" in self.ir_data and self.ir_data["root_node"]:
            self._build_node_index(self.ir_data["root_node"])
        for furn in self.ir_data.get("furniture", []):
            self._build_node_index(furn)

    def _load_json(self, path: str) -> Dict[str, Any]:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}
        
    def _build_node_index(self, node: Dict[str, Any]):
        nid = node.get("id")
        if nid:
            self.node_map[nid] = node
        for child in node.get("children", []):
            self._build_node_index(child)
            
    def get_text(self, node_id: str) -> str:
        node = self.node_map.get(node_id, {})
        return node.get("text") or node.get("orig_text") or ""
        
    def show_summary(self):
        print("==================================================")
        print(" DOCUMENT PIPELINE SUMMARY")
        print("==================================================")
        print(f" Document ID:  {self.doc_id}")
        
        # Stage 2 Stats
        pages = set()
        for node in self.node_map.values():
            if "page_number" in node:
                pages.add(node["page_number"])
        print(f" Pages:        {len(pages)}")
        print(f" Total Nodes:  {len(self.node_map)}")
        
        print("\n--- Pipeline Evolution ---")
        print(" [Stage 2] Raw Extraction")
        print("   -> Extracted textual hierarchy & structural elements")
        
        print("\n [Stage 3A] Structural Registries")
        if not self.en_data:
            print("   (Not processed in Stage 3A)")
        else:
            for reg_name, reg_data in sorted(self.en_reg.items()):
                # Count total records across all nodes
                record_count = sum(len(records) for records in reg_data.values())
                print(f"   -> {reg_name}: {record_count}")
            
        print("\n [Stage 3B] Semantic Registries")
        if not self.sem_data:
            print("   (Not processed in Stage 3B)")
        else:
            stage_3b_regs = set(self.sem_reg.keys()) - set(self.en_reg.keys())
            if not stage_3b_regs:
                print("   (No new semantic registries found)")
            for reg_name in sorted(stage_3b_regs):
                reg_data = self.sem_reg[reg_name]
                record_count = sum(len(records) for records in reg_data.values())
                print(f"   -> {reg_name}: {record_count}")
                
        print("\n [Stage 3C] Scientific Artifact Registries")
        if not self.art_data:
            print("   (Not processed in Stage 3C)")
        else:
            stage_3c_regs = set(self.art_reg.keys()) - set(self.sem_reg.keys()) - set(self.en_reg.keys())
            if not stage_3c_regs:
                print("   (No new artifact registries found)")
            for reg_name in sorted(stage_3c_regs):
                reg_data = self.art_reg[reg_name]
                record_count = sum(len(records) for records in reg_data.values())
                print(f"   -> {reg_name}: {record_count}")
        print("==================================================\n")

    def search_concept(self, query: str):
        print(f"--- Search Concept: {query} ---")
        q = query.lower()
        
        found = False
        # Search Entity Linking first to group
        ent_ns = self.sem_reg.get("entity_linking", {})
        for node_id, records in ent_ns.items():
            for rec in records:
                if q in rec.get("canonical_name", "").lower() or any(q in m.lower() for m in rec.get("mentions", [])):
                    found = True
                    print(f"\n Entity ID: {rec.get('entity_id')}")
                    print(f" Canonical Name: {rec.get('canonical_name')}")
                    print(f" Known Mentions: {', '.join(rec.get('mentions', []))}")
                    print(f" Total Mentions in text: {len(rec.get('referenced_nodes', []))}")
                    
                    # Show first 3 mentions
                    nodes = rec.get("referenced_nodes", [])
                    for n in nodes[:3]:
                        print(f"   -> [Node {n[:8]}...] {self.get_text(n)[:80]}...")
                    if len(nodes) > 3:
                        print(f"   -> (... and {len(nodes)-3} more)")
        
        if not found:
            print(" Concept not found in Entity Linking registry.")

    def search_entity(self, entity_id: str):
        print(f"--- Search Entity ID: {entity_id} ---")
        ent_ns = self.sem_reg.get("entity_linking", {})
        for node_id, records in ent_ns.items():
            for rec in records:
                if entity_id in rec.get("entity_id", ""):
                    print(json.dumps(rec, indent=2))
                    return
        print(" Entity not found.")

    def show_equation(self, number_or_id: str):
        print(f"--- Search Equation: {number_or_id} ---")
        eq_ns = self.en_reg.get("equation_enricher", {})
        math_ns = self.art_reg.get("math_semantics", {})
        
        for node_id, records in eq_ns.items():
            for rec in records:
                if number_or_id in node_id or number_or_id in rec.get("latex", ""):
                    print("\n[Original IR equation]")
                    print(f" Node ID: {node_id}")
                    print(f" Parent Section: {rec.get('parent_section')}")
                    print(f" Raw Text/LaTeX: {rec.get('latex', 'No LaTeX extracted')}")
                    
                    print("\n[Stage 3A metadata]")
                    print(f" Extracted Variables: {rec.get('variables', [])}")
                    print(f" Equation Number: {rec.get('equation_number')}")
                    
                    print("\n[Stage 3B semantic context]")
                    # Find claims or citations linked to this equation
                    linked_claims = []
                    for c_records in self.sem_reg.get("scientific_claims", {}).values():
                        for crec in c_records:
                            if node_id in crec.get("linked_equations", []):
                                linked_claims.append(crec.get("claim_id"))
                    print(f" Linked Claims: {linked_claims}")
                    
                    if node_id in math_ns:
                        for mrec in math_ns[node_id]:
                            print("\n[Stage 3C mathematical understanding]")
                            print(f" Equation Type: {mrec.get('equation_type')} (Confidence: {mrec.get('confidence')})")
                            
                            print("\n[Parser status]")
                            print(f" Status: {mrec.get('parser_status')} (Confidence: {mrec.get('parser_confidence')})")
                            print(f" AST Available: {mrec.get('ast_available')}")
                            
                            print("\n[Canonical expression]")
                            print(f" {mrec.get('canonical_expression')}")
                            
                            print("\n[Extracted symbols]")
                            print(f" {mrec.get('symbols')}")
                            if mrec.get('variable_metadata'):
                                print(f" Metadata: {mrec.get('variable_metadata')}")
                                
                            print("\n[Dependencies]")
                            print(f" {mrec.get('dependency_ids')}")
                    else:
                        print("\n (No Stage 3C data found)")
                        
                    print("\n" + "=" * 50)

    def show_figure(self, number_or_id: str):
        print(f"--- Search Figure: {number_or_id} ---")
        img_ns = self.en_reg.get("image_enricher", {})
        for node_id, records in img_ns.items():
            for rec in records:
                if number_or_id in node_id or number_or_id in rec.get("caption_text", ""):
                    print(f" Node ID: {node_id}")
                    print(f" Page: {rec.get('page_number')}")
                    print(f" Caption: {rec.get('caption_text')}")
                    print(f" Linked References: {len(rec.get('linked_reference_ids', []))}")
                    print("-" * 30)
                    
    def show_table(self, number_or_id: str):
        print(f"--- Search Table: {number_or_id} ---")
        tab_ns = self.en_reg.get("table_enricher", {})
        for node_id, records in tab_ns.items():
            for rec in records:
                if number_or_id in node_id or number_or_id in rec.get("caption_text", ""):
                    print(f" Node ID: {node_id}")
                    print(f" Dimensions: {rec.get('row_count')}x{rec.get('col_count')}")
                    print(f" Caption: {rec.get('caption_text')}")
                    print("-" * 30)

    def show_section(self, title: str):
        print(f"--- Search Section: {title} ---")
        sec_ns = self.en_reg.get("section_enricher", {})
        title_lower = title.lower()
        for node_id, records in sec_ns.items():
            for rec in records:
                if title_lower in rec.get("title", "").lower():
                    print(f" Section ID: {rec.get('section_id')}")
                    print(f" Title: {rec.get('title')}")
                    print(f" Level: {rec.get('section_level')}")
                    print(f" Child Sections: {len(rec.get('child_sections', []))}")
                    print(f" Equations: {len(rec.get('contained_equations', []))}")
                    print(f" Tables: {len(rec.get('contained_tables', []))}")
                    print(f" Figures: {len(rec.get('contained_figures', []))}")
                    print(f" References: {len(rec.get('contained_references', []))}")
                    print("-" * 30)
                    
    def show_node(self, node_id: str):
        print(f"--- Search Node: {node_id} ---")
        if node_id in self.node_map:
            n = self.node_map[node_id]
            print(f" Type: {n.get('node_type')}")
            print(f" Text: {n.get('text')}")
            # Cross-reference registries
            found_in = []
            for r_name, r_data in self.en_reg.items():
                if node_id in r_data: found_in.append(f"Stage 3A: {r_name}")
            for r_name, r_data in self.sem_reg.items():
                if r_name not in self.en_reg and node_id in r_data: found_in.append(f"Stage 3B: {r_name}")
            for r_name, r_data in self.art_reg.items():
                if r_name not in self.sem_reg and r_name not in self.en_reg and node_id in r_data: found_in.append(f"Stage 3C: {r_name}")
            if found_in:
                print("\n Enriched In:")
                for f in found_in:
                    print(f"  - {f}")
        else:
            print(" Node not found in IR.")

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Developer Corpus Explorer")
    parser.add_argument("--document", type=str, required=True, help="Document ID to inspect")
    parser.add_argument("--summary", action="store_true", help="Show document pipeline summary")
    parser.add_argument("--concept", type=str, help="Search for a concept")
    parser.add_argument("--entity", type=str, help="Search by entity ID")
    parser.add_argument("--equation", type=str, help="Search for an equation (ID or substring)")
    parser.add_argument("--figure", type=str, help="Search for a figure (ID or substring)")
    parser.add_argument("--table", type=str, help="Search for a table (ID or substring)")
    parser.add_argument("--section", type=str, help="Search for a section by title")
    parser.add_argument("--node", type=str, help="Search for raw IR node by ID")
    
    args = parser.parse_args()
    explorer = CorpusExplorer(args.document)
    
    if args.summary:
        explorer.show_summary()
    if args.concept:
        explorer.search_concept(args.concept)
    if args.entity:
        explorer.search_entity(args.entity)
    if args.equation:
        explorer.show_equation(args.equation)
    if args.figure:
        explorer.show_figure(args.figure)
    if args.table:
        explorer.show_table(args.table)
    if args.section:
        explorer.show_section(args.section)
    if args.node:
        explorer.show_node(args.node)

if __name__ == "__main__":
    main()
