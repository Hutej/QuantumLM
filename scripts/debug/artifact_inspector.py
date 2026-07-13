import os
import sys
import glob
import json
import random
import argparse
from typing import Dict, Any, List, Set, Optional
from collections import Counter

class ArtifactInspector:
    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir
        self.ir_dir = os.path.join(corpus_dir, "processed", "ir")
        self.en_dir = os.path.join(corpus_dir, "processed", "enriched_ir")
        self.sem_dir = os.path.join(corpus_dir, "processed", "semantic_ir")
        self.art_dir = os.path.join(corpus_dir, "processed", "artifact_ir")
        
        self.doc_id = None
        self.ir_data = None
        self.en_data = None
        self.sem_data = None
        self.art_data = None
        
        self.en_reg = {}
        self.sem_reg = {}
        self.art_reg = {}
        self.nodes = {}
        self.prev_map = {}
        self.next_map = {}
        
        self.s3a_keys = {"caption_enricher", "concept_enricher", "equation_enricher", "image_enricher", "reference_enricher", "section_enricher", "table_enricher"}

    def _load_json(self, path: str) -> Optional[Dict[str, Any]]:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def _build_node_map(self, node: dict):
        if not node:
            return
        node_id = node.get("id")
        if node_id:
            self.nodes[node_id] = node
        children = node.get("children", [])
        for i, child in enumerate(children):
            c_id = child.get("id")
            if c_id:
                self.prev_map[c_id] = children[i-1].get("id") if i > 0 else None
                self.next_map[c_id] = children[i+1].get("id") if i < len(children)-1 else None
            self._build_node_map(child)

    def load_document(self, doc_id: str):
        self.doc_id = doc_id
        self.ir_data = self._load_json(os.path.join(self.ir_dir, f"{doc_id}.json"))
        self.en_data = self._load_json(os.path.join(self.en_dir, f"{doc_id}_enriched.json"))
        self.sem_data = self._load_json(os.path.join(self.sem_dir, f"{doc_id}_semantic.json"))
        self.art_data = self._load_json(os.path.join(self.art_dir, f"{doc_id}_artifact.json"))
        
        if not self.ir_data:
            print(f"Error: Could not load IR for document {doc_id}.")
            sys.exit(1)
            
        self.en_reg = self.en_data.get("registries", {}) if self.en_data else {}
        self.sem_reg = self.sem_data.get("registries", {}) if self.sem_data else {}
        self.art_reg = self.art_data.get("registries", {}) if self.art_data else {}
        
        self.nodes = {}
        self.prev_map = {}
        self.next_map = {}
        
        if "root_node" in self.ir_data:
            self._build_node_map(self.ir_data["root_node"])
        for f in self.ir_data.get("furniture", []):
            self._build_node_map(f)

    def _print_header(self, title: str):
        print(f"\n==================================================")
        print(f" {title}")
        print(f"--------------------------------------------------")

    def _print_sub(self, title: str):
        print(f"\n[{title}]")

    def _get_node_text(self, node_id: str) -> str:
        if not node_id: return ""
        n = self.nodes.get(node_id, {})
        return n.get("text") or n.get("orig_text") or n.get("latex") or ""

    def _print_context(self, node_id: str):
        prev_id = self.prev_map.get(node_id)
        next_id = self.next_map.get(node_id)
        
        prev_text = self._get_node_text(prev_id).strip()[:100] + ("..." if len(self._get_node_text(prev_id)) > 100 else "") if prev_id else ""
        curr_text = self._get_node_text(node_id).strip()[:100] + ("..." if len(self._get_node_text(node_id)) > 100 else "")
        next_text = self._get_node_text(next_id).strip()[:100] + ("..." if len(self._get_node_text(next_id)) > 100 else "") if next_id else ""
        
        self._print_sub("Context Window")
        print(f" Previous: {prev_text or '<None>'}")
        print(f" Current : {curr_text or '<None>'}")
        print(f" Next    : {next_text or '<None>'}")

    def _explain_equation_heuristic(self, mrec: dict, node_id: str):
        eq_type = mrec.get("equation_type", "Unknown")
        conf = mrec.get("confidence", 0.0)
        
        self._print_sub("Heuristic Explanation")
        print(f" Classification: {eq_type}")
        print(f" Confidence:     {conf:.2f}")
        
        print("\n Reason:")
        if eq_type == "Unknown":
            print("  - No matching keywords found in local context or LaTeX operators.")
        else:
            print(f"  - Matched keyword pattern for '{eq_type}'")
            print("  - Found in: Immediate surrounding text / Equation body")
            print("\n Supporting evidence:")
            prev_txt = self._get_node_text(self.prev_map.get(node_id)).lower()
            next_txt = self._get_node_text(self.next_map.get(node_id)).lower()
            if any(kw in prev_txt or kw in next_txt for kw in [eq_type.lower(), eq_type.lower().split()[0]]):
                print(f"  - Context match: Text mentions '{eq_type.split()[0]}'")
            else:
                print(f"  - Structural match: LaTeX contains identifying operators")
                
            print("\n Confidence calculation:")
            print(f"  - Base pattern match: +{conf:.2f}")
            print(f"  - Final: {conf:.2f}")

    def _print_parser_diagnostics(self, mrec: dict):
        self._print_sub("Parser Diagnostics")
        status = mrec.get("parser_status", "UNKNOWN")
        
        if status == "SUCCESS":
            backend = "SymPyEquationParser"
            reason = "AST fully parsed."
            fallback = "None"
        elif status == "PARTIAL":
            backend = "Regex Fallback"
            reason = "SymPy ParseError or ImportError."
            fallback = "Regex Symbol Extraction"
        else:
            backend = "Regex Fallback"
            reason = mrec.get("error_reason", "Unknown failure")
            fallback = "Failed"
            
        print(f" Parser Backend: {backend}")
        print(f" Status:         {status}")
        if status != "SUCCESS":
            print(f" Failure Reason: {reason}")
            print(f" Fallback Used:  {fallback}")
        print(f" AST Available:  {mrec.get('ast_available', False)}")

    def show_summary(self):
        self._print_header(f"Document Summary: {self.doc_id}")
        
        metadata = self.ir_data.get("metadata", {})
        print(" [Document Info]")
        print(f"  Title:   {metadata.get('title', 'Unknown')}")
        print(f"  Authors: {', '.join(metadata.get('authors', []))}")
        print(f"  Pages:   {metadata.get('num_pages', 'Unknown')}")
        print(f"  Nodes:   {len(self.nodes)}")
        
        self._print_header("Pipeline Evolution")
        
        # Stage 3A Inherited (We know the fixed list of 3A enrichers)
        print("\n[Stage 3A: Inherited Registries]")
        if not self.en_reg: print("  (Missing)")
        for r_name in sorted(self.s3a_keys):
            if r_name in self.en_reg:
                count = sum(len(records) for records in self.en_reg[r_name].values())
                print(f"  - {r_name}: {count}")
                
        # Stage 3B Semantic
        print("\n[Stage 3B: Semantic Registries]")
        if not self.sem_reg: print("  (Missing)")
        for r_name in sorted(self.sem_reg.keys()):
            if r_name not in self.s3a_keys:
                count = sum(len(records) for records in self.sem_reg[r_name].values())
                print(f"  - {r_name}: {count}")
                
        # Stage 3C Artifact
        print("\n[Stage 3C: Artifact Registries]")
        if not self.art_reg: print("  (Missing)")
        for r_name in sorted(self.art_reg.keys()):
            count = sum(len(records) for records in self.art_reg[r_name].values())
            print(f"  - {r_name}: {count}")

    def show_equation(self, query: str):
        self._print_header(f"Equation Inspection: {query}")
        
        eq_ns = self.en_reg.get("equation_enricher", {})
        math_ns = self.art_reg.get("math_semantics", {})
        
        found = False
        for node_id, records in eq_ns.items():
            for rec in records:
                node = self.nodes.get(node_id, {})
                latex = node.get("latex") or node.get("text") or node.get("orig_text") or ""
                
                if query in node_id or query in latex:
                    found = True
                    self._print_context(node_id)
                    
                    self._print_sub("Stage 2: Original IR")
                    print(f" Node ID:      {node_id}")
                    print(f" Page:         {node.get('page_number')}")
                    print(f" Bounding Box: {node.get('bbox')}")
                    print(f" Provenance:   {node.get('parser_provenance')}")
                    print(f" Raw Text:\n  {latex}")
                    
                    self._print_sub("Stage 3A: Metadata")
                    print(f" Equation Number: {rec.get('equation_number')}")
                    print(f" Variables:       {rec.get('variables', [])}")
                    
                    self._print_sub("Stage 3B: Semantic Context")
                    claims, concepts = [], []
                    for c_records in self.sem_reg.get("scientific_claims", {}).values():
                        for crec in c_records:
                            if node_id in crec.get("linked_equations", []): claims.append(crec.get("claim_id"))
                    
                    for cref_id, cref_records in self.en_reg.get("reference_enricher", {}).items():
                        for cref in cref_records:
                            if cref.get("linked_object_id") == node_id:
                                if cref_id in self.sem_reg.get("concept_normalization", {}):
                                    for norm in self.sem_reg["concept_normalization"][cref_id]:
                                        concepts.append(norm.get("canonical_name"))
                                        
                    print(f" Linked Claims:   {list(set(claims))}")
                    print(f" Linked Concepts: {list(set(concepts))}")
                    
                    if node_id in math_ns:
                        for mrec in math_ns[node_id]:
                            self._explain_equation_heuristic(mrec, node_id)
                            self._print_parser_diagnostics(mrec)
                            
                            self._print_sub("Stage 3C: Mathematical Understanding")
                            print(f" Canonical Expr: {mrec.get('canonical_expression')}")
                            print(f" Symbols:        {mrec.get('symbols')}")
                            if mrec.get('variable_metadata'):
                                print(f" Metadata:       {mrec.get('variable_metadata')}")
                            print(f" Dependencies:   {mrec.get('dependency_ids')}")
                    else:
                        print("\n (No Stage 3C data found)")
                        
                    form_ns = self.art_reg.get("formula_recovery", {})
                    if node_id in form_ns:
                        for frec in form_ns[node_id]:
                            self._print_sub("Stage 3C: Formula Recovery")
                            print(f" Original Expr:  {frec.get('original_expression')}")
                            print(f" Recovered Expr: {frec.get('recovered_expression')}")
                            print(f" Recovery Strat: {frec.get('recovery_strategy')}")
                            print(f" Confidence:     {frec.get('confidence')}")
                            print("\n  [Recovery Actions]")
                            for act in frec.get('recovery_actions', []):
                                print(f"  - {act}")
                            print(f"\n  [Unresolved Tokens]")
                            print(f"  {frec.get('unresolved_tokens')}")
                        
        if not found:
            print(" No matching equations found.")

    def show_figure(self, query: str):
        self._print_header(f"Figure Inspection: {query}")
        img_ns = self.en_reg.get("image_enricher", {})
        fig_ns = self.art_reg.get("figure_semantics", self.sem_reg.get("figure_understanding", {}))
        
        all_nodes = set(img_ns.keys()) | set(fig_ns.keys())
        found = False
        
        for node_id in all_nodes:
            if query in node_id:
                found = True
                self._print_context(node_id)
                node = self.nodes.get(node_id, {})
                
                self._print_sub("Stage 2: Original IR")
                print(f" Node ID: {node_id}")
                print(f" Page:    {node.get('page_number')}")
                
                if node_id in img_ns:
                    for rec in img_ns[node_id]:
                        self._print_sub("Stage 3A: Metadata")
                        print(f" Caption:\n  {rec.get('caption_text')}")
                        print(f" Linked References: {rec.get('linked_reference_ids')}")
                else:
                    print(" (No Stage 3A metadata found)")
                    
                if node_id in fig_ns:
                    for frec in fig_ns[node_id]:
                        # Handle either Stage 3B (legacy) or Stage 3C schema
                        self._print_sub("Heuristic Explanation")
                        print(f" Classification: {frec.get('figure_type')}")
                        print(f" Scientific Role: {frec.get('scientific_role', 'Unknown')}")
                        print(f" Confidence:     {frec.get('confidence')}")
                        print("\n Reason:")
                        for reason in frec.get('reasoning', ['Inferred from surrounding context']):
                            print(f"  - {reason}")
                        
                        self._print_sub("Stage 3B/3C: Figure Semantics")
                        print(f" Linked Concepts:   {frec.get('linked_concepts')}")
                        print(f" Linked Claims:     {frec.get('linked_claims')}")
                        
                        if 'linked_equations' in frec:
                            print(f" Linked Equations:  {frec.get('linked_equations')}")
                        if 'recovered_equations' in frec:
                            print(f" Recovered Eqs:     {frec.get('recovered_equations')}")
                        if 'surrounding_summary' in frec:
                            print(f"\n Context Summary:\n  {frec.get('surrounding_summary')}")
                else:
                    print("\n (No semantic data found)")
        if not found:
            print(" No matching figures found.")

    def show_graph(self):
        self._print_header("Cross Artifact Scientific Graph")
        links_ns = self.art_reg.get("cross_artifact_links", {})
        
        edges = []
        for records in links_ns.values():
            for rec in records:
                edges.extend(rec.get("edges", []))
                
        if not edges:
            print(" No graph edges found for this document.")
            return
            
        print(f" Total Edges: {len(edges)}\n")
        
        # Sort edges by source_type then relationship
        edges.sort(key=lambda x: (x.get('source_type', ''), x.get('relationship_type', '')))
        
        for edge in edges:
            src = edge.get('source_node_id', '')
            # Truncate long IDs for display
            if len(src) > 30: src = src[:27] + "..."
            
            tgt = edge.get('target_node_id', '')
            if len(tgt) > 30: tgt = tgt[:27] + "..."
            
            rel = edge.get('relationship_type', '')
            stype = edge.get('source_type', '')
            ttype = edge.get('target_type', '')
            conf = edge.get('confidence', 0.0)
            
            print(f" [{stype}] {src}")
            print(f"    ↓ {rel} (Conf: {conf})")
            print(f" [{ttype}] {tgt}")
            print(f"    Evidence:  {', '.join(edge.get('evidence', []))}")
            print(f"    Reasoning: {edge.get('reasoning')}")
            print("-" * 50)

    def show_table(self, query: str):
        self._print_header(f"Table Inspection: {query}")
        tbl_ns = self.en_reg.get("table_enricher", {})
        table_sem_ns = self.art_reg.get("table_semantics", {})
        
        all_nodes = set(tbl_ns.keys()) | set(table_sem_ns.keys())
        found = False
        
        for node_id in all_nodes:
            if query in node_id:
                found = True
                self._print_context(node_id)
                
                if node_id in tbl_ns:
                    for rec in tbl_ns[node_id]:
                        self._print_sub("Stage 3A: Metadata")
                        print(f" Node ID:   {node_id}")
                        print(f" Caption:   {rec.get('caption_text')}")
                        print(f" Rows/Cols: {rec.get('row_count')}x{rec.get('col_count')}")
                        print(f" Section:   {rec.get('parent_section')}")
                        print(f" References:{rec.get('linked_reference_ids')}")
                else:
                    self._print_sub("Stage 3A: Metadata")
                    print(" (No Stage 3A metadata found)")
                    
                if node_id in table_sem_ns:
                    for srec in table_sem_ns[node_id]:
                        self._print_sub("Stage 3B: Semantic Context")
                        print(f" Linked Claims:   {srec.get('linked_claims')}")
                        print(f" Linked Concepts: {srec.get('linked_concepts')}")
                        
                        self._print_sub("Stage 3C: Table Semantics")
                        print(f" Classification: {srec.get('table_type')}")
                        print(f" Semantic Role:  {srec.get('semantic_role')}")
                        print(f" Confidence:     {srec.get('confidence')}")
                        
                        print("\n Reasoning:")
                        print("  - Inferred by evaluating caption, section title, and local context against heuristic rules.")
                        
                        print("\n Extracted Metrics:")
                        print(f"  Parameters:    {srec.get('detected_parameters')}")
                        print(f"  Metrics:       {srec.get('detected_metrics')}")
                        print(f"  Units:         {srec.get('detected_units')}")
                        
                        print("\n Detected Relationships:")
                        for rel in srec.get('detected_relationships', []):
                            print(f"  - {rel.get('source')} -> {rel.get('relation')} -> {rel.get('target')}")
                else:
                    print("\n (No Stage 3C semantic data found)")
        if not found:
            print(" No matching tables found.")

    def show_concept(self, query: str):
        self._print_header(f"Concept Inspection: {query}")
        norm_ns = self.sem_reg.get("concept_normalization", {})
        
        matches = []
        c_map = {}
        for node_id, records in norm_ns.items():
            for rec in records:
                cname = rec.get("canonical_name", "").lower()
                if query.lower() in cname or query.lower() in [a.lower() for a in rec.get("aliases", [])]:
                    matches.append((node_id, rec))
                    c_map[cname] = rec
                    
        if not matches:
            print(" No matching concepts found.")
            return
            
        for cname, master_rec in c_map.items():
            self._print_sub(f"Concept: {master_rec.get('canonical_name')}")
            print(f" Aliases: {master_rec.get('aliases')}")
            
            defs = []
            for d_node, d_recs in self.sem_reg.get("definition_extraction", {}).items():
                for d in d_recs:
                    if d.get("concept_name", "").lower() == cname:
                        defs.append(d.get("definition_text"))
            if defs:
                print("\n Definitions:")
                for i, d in enumerate(defs): print(f"  {i+1}. {d}")
                
            occurrences = [m[0] for m in matches if m[1].get('canonical_name', '').lower() == cname]
            print(f"\n Occurrences (Node IDs): {len(occurrences)}")
            for occ in occurrences[:5]:
                print(f"  - {occ}")
                self._print_context(occ)
            if len(occurrences) > 5:
                print(f"  ... and {len(occurrences)-5} more.")

    def show_claim(self, query: str):
        self._print_header(f"Claim Inspection: {query}")
        claim_ns = self.sem_reg.get("scientific_claims", {})
        
        found = False
        for node_id, records in claim_ns.items():
            for rec in records:
                if query in rec.get("claim_id", "") or query.lower() in rec.get("claim_text", "").lower():
                    found = True
                    self._print_sub(f"Claim: {rec.get('claim_id')}")
                    self._print_context(node_id)
                    print(f" Text:             {rec.get('claim_text')}")
                    print(f" Linked Concepts:  {rec.get('linked_concepts')}")
                    print(f" Linked Equations: {rec.get('linked_equations')}")
                    print(f" Confidence:       {rec.get('confidence')}")
        if not found:
            print(" No matching claims found.")

    def show_definition(self, query: str):
        self._print_header(f"Definition Inspection: {query}")
        def_ns = self.sem_reg.get("definition_extraction", {})
        
        found = False
        for node_id, records in def_ns.items():
            for rec in records:
                if query in rec.get("definition_id", "") or query.lower() in rec.get("concept_name", "").lower():
                    found = True
                    self._print_sub(f"Concept: {rec.get('concept_name')}")
                    self._print_context(node_id)
                    print(f" Definition: {rec.get('definition_text')}")
                    print(f" Confidence: {rec.get('confidence')}")
        if not found:
            print(" No matching definitions found.")

    def show_node(self, node_id: str):
        self._print_header(f"Node Inspection: {node_id}")
        node = self.nodes.get(node_id)
        if not node:
            print(" Node not found in IR.")
            return
            
        self._print_context(node_id)
        
        self._print_sub("Stage 2: Raw IR")
        for k, v in node.items():
            if k == "children": continue
            print(f" {k}: {v}")
            
        found_regs = False
        for stage_name, reg in [("Stage 3A", self.en_reg), ("Stage 3B", self.sem_reg), ("Stage 3C", self.art_reg)]:
            for r_name, r_data in reg.items():
                if node_id in r_data:
                    self._print_sub(f"{stage_name}: {r_name}")
                    for i, record in enumerate(r_data[node_id]):
                        for rk, rv in record.items():
                            print(f"  {rk}: {rv}")
                    found_regs = True
                    
        if not found_regs:
            print("\n Node exists in IR but has no enrichments.")

    def show_stats(self):
        self._print_header(f"Document Statistics: {self.doc_id}")
        
        math_ns = self.art_reg.get("math_semantics", {})
        eq_types = Counter()
        parser_status = Counter()
        symbols_freq = Counter()
        confs = []
        
        for node_id, records in math_ns.items():
            for rec in records:
                eq_types[rec.get("equation_type", "Unknown")] += 1
                parser_status[rec.get("parser_status", "UNKNOWN")] += 1
                confs.append(rec.get("confidence", 0.0))
                for sym in rec.get("symbols", []):
                    symbols_freq[sym] += 1
                    
        total_eq = sum(eq_types.values())
        if total_eq > 0:
            print("\n [Equation Parser Statistics]")
            for st in ["SUCCESS", "PARTIAL", "ERROR"]:
                perc = (parser_status[st] / total_eq) * 100
                print(f"  {st:<15} {perc:.1f}% ({parser_status[st]})")
                
            print("\n [Equation Type Distribution]")
            for k, v in eq_types.most_common():
                print(f"  {k:<20} {(v/total_eq)*100:.1f}% ({v})")
                
            avg_conf = sum(confs) / len(confs)
            print(f"\n [Average Classification Confidence]: {avg_conf:.2f}")
            
            print("\n [Most Common Symbols]")
            for k, v in symbols_freq.most_common(10):
                print(f"  {k:<10} {v}")
            
        concept_ns = self.sem_reg.get("concept_normalization", {})
        c_freq = Counter()
        for records in concept_ns.values():
            for rec in records:
                c_freq[rec.get("canonical_name", "")] += 1
                
        print("\n [Top Concepts]")
        for k, v in c_freq.most_common(5):
            if k: print(f"  {k:<20} {v}")

def search_corpus(corpus_dir: str, query: str):
    print(f"\n==================================================")
    print(f" Corpus Search: '{query}'")
    print(f"--------------------------------------------------")
    
    found = 0
    for subdir, suffix in [("semantic_ir", "_semantic.json"), ("artifact_ir", "_artifact.json")]:
        files = glob.glob(os.path.join(corpus_dir, "processed", subdir, f"*{suffix}"))
        for fpath in files:
            doc_id = os.path.basename(fpath).replace(suffix, "")
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except: continue
                
            for reg_name, reg_data in data.get("registries", {}).items():
                for node_id, records in reg_data.items():
                    for rec in records:
                        rec_str = json.dumps(rec).lower()
                        if query.lower() in rec_str:
                            # Try to find exactly what field matched
                            matched_fields = []
                            for k, v in rec.items():
                                if query.lower() in str(v).lower():
                                    matched_fields.append((k, str(v)))
                                    
                            print(f"\n Document: {doc_id}")
                            print(f" Registry: {reg_name}")
                            for field, val in matched_fields:
                                print(f" Matched Field: {field}")
                                context_start = max(0, val.lower().find(query.lower()) - 30)
                                context_end = min(len(val), val.lower().find(query.lower()) + 30)
                                print(f" Context: ...{val[context_start:context_end]}...")
                            found += 1
                            if found >= 20:
                                print("\n ... (Truncated at 20 results)")
                                return
    if not found:
        print(" No matches found in the corpus.")

def sample_corpus(corpus_dir: str, target: str, n: int):
    print(f"\n==================================================")
    print(f" Random Sampling: {n} {target}")
    print(f"--------------------------------------------------")
    
    if target == "equations":
        target_dir = "artifact_ir"
        reg_name = "math_semantics"
        suffix = "_artifact.json"
    elif target == "figures":
        target_dir = "artifact_ir" # Or semantic_ir for fallback
        reg_name = "figure_semantics"
        suffix = "_artifact.json"
    elif target == "tables":
        target_dir = "artifact_ir"
        reg_name = "table_semantics"
        suffix = "_artifact.json"
    else:
        target_dir = "semantic_ir"
        reg_name = "concept_normalization"
        suffix = "_semantic.json"
        
    files = glob.glob(os.path.join(corpus_dir, "processed", target_dir, f"*{suffix}"))
    if not files:
        print(" No processed data found for this target.")
        return
        
    samples = []
    random.shuffle(files)
    
    for fpath in files:
        if len(samples) >= n: break
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except: continue
            
        reg = data.get("registries", {}).get(reg_name, {})
        for node_id, records in reg.items():
            for rec in records:
                samples.append((os.path.basename(fpath).replace(suffix, ""), node_id, rec))
                if len(samples) >= n: break
            if len(samples) >= n: break
            
    for i, (doc, node, rec) in enumerate(samples):
        print(f"\n Sample {i+1}: Document {doc}")
        if target == "equations":
            print(f" Node ID:        {node}")
            print(f" Type:           {rec.get('equation_type')} (Conf: {rec.get('confidence')})")
            print(" Reason:         Inferred via heuristic context pattern matching.")
            print(f" Parser Status:  {rec.get('parser_status')}")
            print(f" Expr:           {rec.get('canonical_expression')}")
        elif target == "figures":
            print(f" Node ID:        {node}")
            print(f" Type:           {rec.get('figure_type')} (Conf: {rec.get('confidence')})")
            print(f" Scientific Role:{rec.get('scientific_role', 'Unknown')}")
            print(f" Linked Claims:  {rec.get('linked_claims')}")
            print(f" Linked Concepts:{rec.get('linked_concepts')}")
            print(f" Linked Eqs:     {rec.get('linked_equations', [])}")
            print(f" Recovered Eqs:  {rec.get('recovered_equations', [])}")
            print(f" Ref Tables:     {rec.get('referenced_tables', [])}")
        elif target == "tables":
            print(f" Node ID:        {node}")
            print(f" Type:           {rec.get('table_type')} (Conf: {rec.get('confidence')})")
            print(f" Semantic Role:  {rec.get('semantic_role')}")
            print(f" Parameters:     {rec.get('detected_parameters')}")
            print(f" Metrics:        {rec.get('detected_metrics')}")
            print(f" Units:          {rec.get('detected_units')}")
            print(f" Relationships:  {rec.get('detected_relationships')}")
            print(f" Linked Claims:  {rec.get('linked_claims')}")
            print(f" Linked Concepts:{rec.get('linked_concepts')}")
        else:
            print(f" Concept:        {rec.get('canonical_name')}")
        print("-" * 50)

def main():
    parser = argparse.ArgumentParser(description="QuantumLM Artifact Inspector")
    parser.add_argument("--corpus_dir", type=str, default=r"d:\QuantumLM\quantum_corpus")
    parser.add_argument("--document", type=str, help="Load a specific document ID")
    parser.add_argument("--summary", action="store_true", help="Show document summary")
    parser.add_argument("--equation", type=str, help="Inspect equation by ID or substring")
    parser.add_argument("--figure", type=str, help="Inspect figure by ID")
    parser.add_argument("--table", type=str, help="Inspect table by ID")
    parser.add_argument("--concept", type=str, help="Inspect concept by name")
    parser.add_argument("--claim", type=str, help="Inspect claim by ID or substring")
    parser.add_argument("--definition", type=str, help="Inspect definition by ID or substring")
    parser.add_argument("--node", type=str, help="Inspect IR node by ID")
    parser.add_argument("--stats", action="store_true", help="Show document statistics")
    
    parser.add_argument("--search", type=str, help="Search entire corpus")
    parser.add_argument("--random-equations", type=int, metavar="N", help="Sample N random equations")
    parser.add_argument("--random-figures", type=int, metavar="N", help="Sample N random figures")
    parser.add_argument("--random-tables", type=int, metavar="N", help="Sample N random tables")
    parser.add_argument("--random-concepts", type=int, metavar="N", help="Sample N random concepts")
    parser.add_argument("--graph", action="store_true", help="Display Cross Artifact Graph")
    
    args = parser.parse_args()
    
    if args.search:
        search_corpus(args.corpus_dir, args.search)
        return
    if args.random_equations:
        sample_corpus(args.corpus_dir, "equations", args.random_equations)
        return
    if args.random_figures:
        sample_corpus(args.corpus_dir, "figures", args.random_figures)
        return
    if args.random_tables:
        sample_corpus(args.corpus_dir, "tables", args.random_tables)
        return
    if args.random_concepts:
        sample_corpus(args.corpus_dir, "concepts", args.random_concepts)
        return
        
    inspector = ArtifactInspector(args.corpus_dir)
    if args.document:
        inspector.load_document(args.document)
        if args.stats:
            inspector.show_stats()
        elif args.equation:
            inspector.show_equation(args.equation)
        elif args.figure:
            inspector.show_figure(args.figure)
        elif args.table:
            inspector.show_table(args.table)
        elif args.graph:
            inspector.show_graph()
        else:
            print("Please specify an inspection target (--equation, --figure, --table, --graph, or --stats)")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
