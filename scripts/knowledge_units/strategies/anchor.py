from typing import Dict, Any, List, Set, Tuple

class BaseAnchorStrategy:
    def resolve(self, registries: Dict[str, Any]) -> List[Tuple[str, str, str]]:
        """Returns List of (anchor_name, anchor_type, registry_source)"""
        raise NotImplementedError

class HeuristicAnchorStrategy(BaseAnchorStrategy):
    """
    Priority order:
    1. Canonical Concepts
    2. Definitions
    3. Entity Linking
    4. Scientific Claims
    5. Methods / Algorithms
    6. Dataset names
    7. Section titles
    8. Equation clusters
    9. Figure semantics
    10. Table semantics
    """
    def resolve(self, registries: Dict[str, Any]) -> List[Tuple[str, str, str]]:
        anchors = []
        
        # 1. Canonical Concepts (from cross_artifact_links primarily)
        concepts = set()
        for doc_records in registries.get("cross_artifact_links", {}).values():
            for rec in doc_records:
                for edge in rec.get("edges", []):
                    if edge.get("source_type") == "Concept":
                        concepts.add(edge.get("source_node_id"))
                    if edge.get("target_type") == "Concept":
                        concepts.add(edge.get("target_node_id"))
                        
        if concepts:
            for c in concepts:
                anchors.append((c, "Concept", "cross_artifact_links"))
            return anchors
            
        # 2. Definitions
        defs = set()
        for doc_records in registries.get("definition_extraction", {}).values():
            for rec in doc_records:
                term = rec.get("term")
                if term:
                    defs.add(term)
        if defs:
            for d in defs:
                anchors.append((d, "Concept", "definition_extraction"))
            return anchors
            
        # 3. Entity Linking
        ents = set()
        for doc_records in registries.get("entity_linking", {}).values():
            for rec in doc_records:
                ent = rec.get("entity_name")
                if ent:
                    ents.add(ent)
        if ents:
            for e in ents:
                anchors.append((e, "Concept", "entity_linking"))
            return anchors
            
        # 4. Scientific Claims
        claims = set()
        for doc_records in registries.get("scientific_claims", {}).values():
            for rec in doc_records:
                # If no concepts, we might just anchor on the claim itself as a Knowledge Unit
                claims.add(rec.get("claim_id", "Unknown Claim"))
        if claims:
            for c in claims:
                anchors.append((c, "Paper Contribution", "scientific_claims"))
            return anchors
            
        # 5-10 Fallbacks (Tables/Figures/Equations)
        figs = set()
        for rec in registries.get("figure_semantics", {}).keys():
            figs.add(rec)
        if figs:
            for f in figs:
                anchors.append((f, "Unknown", "figure_semantics"))
            return anchors
            
        eqs = set()
        for rec in registries.get("math_semantics", {}).keys():
            eqs.add(rec)
        if eqs:
            for e in eqs:
                anchors.append((e, "Unknown", "math_semantics"))
            return anchors
            
        return anchors
