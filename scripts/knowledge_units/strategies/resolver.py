from typing import Dict, Any, List, Set, Tuple
from ..knowledge_unit import ProvenancePointer, ProvenanceItem

class RelationshipResolver:
    def resolve_dependencies(self, ku_id: str, edges: List[Dict[str, Any]]) -> List[str]:
        # Simple for now: linked KUs
        # In a real corpus-wide graph, this looks up target_node_id to see if it's a KU anchor
        deps = set()
        for e in edges:
            if e.get("target_type") == "Concept":
                # target is a concept, which forms another KU
                import uuid
                tgt = e.get("target_node_id", "")
                tgt_ku_id = str(uuid.uuid5(uuid.NAMESPACE_URL, tgt))
                if tgt_ku_id != ku_id:
                    deps.add(tgt_ku_id)
        return list(deps)

class ProvenanceCollector:
    def collect(self, node_id: str, node_type: str, registries: Dict[str, Any], doc_id: str, context: Any) -> ProvenanceItem:
        text = ""
        reg_name = "unknown"
        meta = {}
        conf = 1.0
        
        # We need the node's text and metadata based on its type
        if node_type == "Equation":
            m_recs = registries.get("math_semantics", {}).get(node_id, [])
            if m_recs:
                text = m_recs[0].get("canonical_expression", "")
                reg_name = "math_semantics"
            else:
                f_recs = registries.get("formula_recovery", {}).get(node_id, [])
                if f_recs:
                    text = f_recs[0].get("recovered_expression", "")
                    reg_name = "formula_recovery"
                    
        elif node_type == "Figure":
            f_recs = registries.get("figure_semantics", {}).get(node_id, [])
            if f_recs:
                text = f_recs[0].get("caption", "")
                meta["scientific_role"] = f_recs[0].get("scientific_role", "")
                reg_name = "figure_semantics"
                
        elif node_type == "Table":
            t_recs = registries.get("table_semantics", {}).get(node_id, [])
            if t_recs:
                text = f"Table ({t_recs[0].get('table_type')})"
                meta["parameters"] = t_recs[0].get("detected_parameters", [])
                reg_name = "table_semantics"
                
        elif node_type == "Claim":
            # Finding the actual claim text from scientific_claims requires searching by claim_id
            claims_ns = registries.get("scientific_claims", {})
            for c_list in claims_ns.values():
                for c in c_list:
                    if c.get("claim_id") == node_id:
                        text = c.get("claim_text", "")
                        conf = c.get("confidence", 1.0)
                        reg_name = "scientific_claims"
                        break
                        
        elif node_type == "Definition":
            def_ns = registries.get("definition_extraction", {})
            for d_list in def_ns.values():
                for d in d_list:
                    if d.get("definition_id") == node_id:
                        text = d.get("definition_text", "")
                        conf = d.get("confidence", 1.0)
                        reg_name = "definition_extraction"
                        break
                        
        return ProvenanceItem(
            text_content=text,
            item_type=node_type,
            source=ProvenancePointer(
                document_id=doc_id,
                node_id=node_id,
                registry=reg_name,
                confidence=conf
            ),
            additional_metadata=meta
        )

class AbbreviationResolver:
    def resolve_canonical_name(self, candidate: str, registries: Dict[str, Any]) -> Tuple[str, List[str]]:
        # Return canonical name, and list of aliases
        # Prioritize abbreviation_resolution
        aliases = []
        best_name = candidate
        
        abbrev_ns = registries.get("abbreviation_resolution", {})
        for doc_records in abbrev_ns.values():
            for rec in doc_records:
                if rec.get("abbreviation") == candidate:
                    aliases.append(candidate)
                    best_name = rec.get("expansion", candidate)
                    break
                elif rec.get("expansion") == candidate:
                    aliases.append(rec.get("abbreviation", ""))
                    break
        
        # Add to aliases if concept normalization provides synonyms
        norm_ns = registries.get("concept_normalization_refined", registries.get("concept_normalization", {}))
        
        if isinstance(norm_ns, dict):
            for doc_records in norm_ns.values():
                for rec in doc_records:
                    if rec.get("canonical_name") == candidate:
                        aliases.extend(rec.get("aliases", []))
                        break
        elif isinstance(norm_ns, list):
            for rec in norm_ns:
                if rec.get("canonical_name") == candidate:
                    aliases.extend(rec.get("aliases", []))
                    break
                    
        return best_name, list(set(filter(bool, aliases)))
