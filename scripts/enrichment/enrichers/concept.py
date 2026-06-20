import re
from typing import Dict, Any, List
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class ConceptEnricher(BaseEnricher):
    """
    Extracts scientific concepts from text paragraphs.
    Currently uses heuristic Title-Case matching.
    Designed so the extraction engine can be swapped with an LLM/Embedding model later.
    """
    name = "concept_enricher"
    version = "1.0.0"
    requires = [
        "data.section.hierarchy", 
        "data.equation.metadata", 
        "data.table.metadata", 
        "nlp.references"
    ]
    provides = ["nlp.concepts"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def _extract_concepts_heuristic(self, text: str) -> List[Dict[str, Any]]:
        """
        Baseline NLP heuristic for scientific concept extraction.
        Matches Title Case phrases (2+ words), optionally followed by an acronym.
        e.g., "Quantum Fourier Transform (QFT)"
        """
        concepts = []
        if not text:
            return concepts
            
        # Match 2+ capitalized words, optionally followed by an acronym in parentheses
        pattern = r'\b([A-Z][a-z0-9]+(?:\s+[A-Z][a-z0-9]+)+)\s*(?:\(([A-Z]+)\))?\b'
        
        # Also catch standalone acronyms for previously defined concepts (rough heuristic)
        acronym_pattern = r'\b([A-Z]{2,})\b'
        
        seen = set()
        
        for match in re.finditer(pattern, text):
            canonical = match.group(1).strip()
            alias = match.group(2)
            
            # Normalize to avoid duplicates
            key = canonical.lower()
            if key in seen:
                continue
            seen.add(key)
            
            aliases = [alias] if alias else []
            concepts.append({
                "canonical_name": canonical,
                "aliases": aliases,
                "confidence": 0.6
            })
            
        # Optional: scan for lone acronyms (lower confidence)
        for match in re.finditer(acronym_pattern, text):
            acronym = match.group(1)
            # Skip if it was already caught as an alias in the main pattern
            if any(acronym in c["aliases"] for c in concepts):
                continue
            
            key = acronym.lower()
            if key in seen:
                continue
            seen.add(key)
            
            concepts.append({
                "canonical_name": acronym, # We don't know the expansion
                "aliases": [acronym],
                "confidence": 0.4
            })
            
        return concepts

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        text_nodes = context.get_nodes_by_type("text")
        
        sec_ns = {}
        ref_ns = {}
        if context.registry_manager:
            sec_reg = context.registry_manager.get_namespace("section_enricher")
            ref_reg = context.registry_manager.get_namespace("reference_enricher")
            sec_ns = sec_reg.to_dict() if sec_reg else {}
            ref_ns = ref_reg.to_dict() if ref_reg else {}
            
        for text_node in text_nodes:
            node_id = text_node.id
            if not node_id:
                continue
                
            text = text_node.text or text_node.orig_text or ""
            
            # Use modular extraction engine
            concepts = self._extract_concepts_heuristic(text)
            if not concepts:
                continue
                
            # Determine contextual lineage
            parent = context.index.get_parent(node_id)
            parent_id = parent.id if parent else None
            
            section_id = None
            curr = parent
            while curr:
                if curr.node_type and "section" in curr.node_type.lower():
                    section_id = curr.id
                    break
                curr = context.index.get_parent(curr.id)
                
            # Inherit nearby elements
            nearby_eqs = []
            nearby_tabs = []
            nearby_refs = []
            
            if section_id and sec_id in sec_ns:
                # Best case: Inherit structured hierarchy from SectionEnricher
                sec_data = sec_ns.get(section_id, [{}])[0]
                nearby_eqs = sec_data.get("contained_equations", [])
                nearby_tabs = sec_data.get("contained_tables", [])
                nearby_refs = sec_data.get("contained_references", [])
            else:
                # Fallback: Structural sibling search if SectionEnricher skipped/failed
                if parent_id:
                    siblings = context.index.children_map.get(parent_id, [])
                    for sib_id in siblings:
                        if sib_id == node_id:
                            continue
                        sib_node = context.index.get_node(sib_id)
                        if not sib_node: 
                            continue
                        if sib_node.node_type == "formula":
                            nearby_eqs.append(sib_id)
                        elif sib_node.node_type == "table":
                            nearby_tabs.append(sib_id)
                        elif sib_id in ref_ns:
                            nearby_refs.append(sib_id)
                            
            # Write concept records
            for concept in concepts:
                registry.append(node_id, {
                    "canonical_name": concept["canonical_name"],
                    "aliases": concept["aliases"],
                    "confidence": concept["confidence"],
                    "location": {
                        "section_id": section_id,
                        "paragraph_id": node_id,
                        "page_number": text_node.page_number
                    },
                    "related_equations": nearby_eqs,
                    "related_tables": nearby_tabs,
                    "related_references": nearby_refs
                })
