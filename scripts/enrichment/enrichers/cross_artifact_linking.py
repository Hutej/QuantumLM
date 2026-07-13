import uuid
from typing import Dict, Any, List, Set, Tuple
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class BaseGraphJoinStrategy:
    def join_artifacts(self, registries: Dict[str, Dict[str, Any]], context: EnrichmentContext) -> List[Dict[str, Any]]:
        raise NotImplementedError

class HeuristicGraphJoinStrategy(BaseGraphJoinStrategy):
    def join_artifacts(self, registries: Dict[str, Dict[str, Any]], context: EnrichmentContext) -> List[Dict[str, Any]]:
        links = []
        
        # We need fast lookups
        claims_ns = registries.get("scientific_claims", {})
        concept_ns = registries.get("concept_normalization", {})
        def_ns = registries.get("definition_extraction", {})
        fig_sem_ns = registries.get("figure_semantics", {})
        tab_sem_ns = registries.get("table_semantics", {})
        math_sem_ns = registries.get("math_semantics", {})
        
        def add_link(source_id, target_id, source_type, target_type, rel_type, conf, evidence, reasoning):
            link_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}-{rel_type}-{target_id}"))
            links.append({
                "link_id": link_id,
                "source_node_id": source_id,
                "target_node_id": target_id,
                "source_type": source_type,
                "target_type": target_type,
                "relationship_type": rel_type,
                "confidence": round(conf, 2),
                "evidence": evidence,
                "reasoning": reasoning,
                "schema_version": "1.0"
            })
            
        # 1. Claims processing
        for claim_node, claim_list in claims_ns.items():
            for claim in claim_list:
                claim_id = claim.get("claim_id") or claim_node
                
                # Equations
                for eq_id in claim.get("linked_equations", []):
                    add_link(claim_id, eq_id, "Claim", "Equation", "supported_by", 0.9,
                             ["Shared section", "Explicit citation"], "Claim directly references equation via dependency graph")
                    add_link(eq_id, claim_id, "Equation", "Claim", "supports", 0.9,
                             ["Shared section", "Explicit citation"], "Equation is referenced by scientific claim")
                             
                # Figures
                for fig_id in claim.get("linked_figures", []):
                    add_link(claim_id, fig_id, "Claim", "Figure", "validated_by", 0.85,
                             ["Explicit reference"], "Claim is validated by visual evidence in figure")
                    add_link(fig_id, claim_id, "Figure", "Claim", "illustrates", 0.85,
                             ["Explicit reference"], "Figure provides visual illustration for claim")
                             
                # Tables
                for tab_id in claim.get("linked_tables", []):
                    add_link(claim_id, tab_id, "Claim", "Table", "quantified_by", 0.85,
                             ["Explicit reference"], "Claim relies on metrics provided in table")
                    add_link(tab_id, claim_id, "Table", "Claim", "contains_metric_for", 0.85,
                             ["Explicit reference"], "Table provides quantification for claim")
                             
                # Concepts
                for concept in claim.get("linked_concepts", []):
                    add_link(claim_id, concept, "Claim", "Concept", "references", 0.95,
                             ["Entity matching"], "Claim text explicitly contains concept entity")

        # 2. Figure Semantics processing
        for fig_id, fig_list in fig_sem_ns.items():
            for fig in fig_list:
                for eq_id in fig.get("linked_equations", []) + fig.get("recovered_equations", []):
                    add_link(fig_id, eq_id, "Figure", "Equation", "visualizes", 0.8,
                             ["Context intersection"], "Figure paragraph context references equation")
                    add_link(eq_id, fig_id, "Equation", "Figure", "used_in", 0.8,
                             ["Context intersection"], "Equation is visualized or utilized within figure context")
                
                # Concepts
                for concept in fig.get("linked_concepts", []):
                    # implicit link
                    pass

        # 3. Table Semantics processing
        for tab_id, tab_list in tab_sem_ns.items():
            for tab in tab_list:
                for concept in tab.get("linked_concepts", []):
                    add_link(tab_id, concept, "Table", "Concept", "compares", 0.8,
                             ["Context intersection"], "Table evaluates or compares given concept")
                
                # Evaluate equations (heuristic: if table context references equation)
                # Tables linked claims already processed above.
                for claim in tab.get("linked_claims", []):
                    pass # Handled above via Claim -> Table

        # 4. Definitions & Concepts processing
        for def_node, def_list in def_ns.items():
            for definition in def_list:
                def_id = definition.get("definition_id") or def_node
                term = definition.get("defined_term")
                if term:
                    add_link(term, def_id, "Concept", "Definition", "defined_by", 0.95,
                             ["Explicit definition"], "Concept directly defined by definition text")
                    
                    # Also figure out if definition supports a figure or equation
                    # (In a full graph, if the term is in an equation, we link it)

        # 5. Math Semantics processing
        for eq_node, math_list in math_sem_ns.items():
            for math_rec in math_list:
                variables = math_rec.get("variable_metadata", {})
                for var, meta in variables.items():
                    # meta often contains definition or description
                    # which is a concept
                    concept_desc = meta.get("description")
                    if concept_desc:
                        add_link(eq_node, concept_desc, "Equation", "Concept", "defines", 0.75,
                                 ["Variable mapping"], "Equation variable is mapped to concept")
                        
        # Ensure no duplicates via link_id
        unique_links = {link["link_id"]: link for link in links}
        return list(unique_links.values())


class CrossArtifactLinkingEnricher(BaseEnricher):
    """
    Constructs a deterministic scientific graph by joining existing Stage 3A/B/C registries.
    Never performs new extraction.
    """
    name = "cross_artifact_links"
    version = "1.0.0"
    
    requires = [
        "equation_enricher", "image_enricher", "table_enricher", "caption_enricher", 
        "reference_enricher", "section_enricher", "concept_normalization", "entity_linking",
        "scientific_claims", "definition_extraction", "citation_context", "figure_semantics",
        "math_semantics", "formula_recovery", "table_semantics"
    ]
    provides = ["cross_artifact_links"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.strategy = HeuristicGraphJoinStrategy()

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        if not context.registry_manager:
            return
            
        all_registries = {}
        for req in self.requires:
            ns = context.registry_manager.get_namespace(req)
            if ns:
                all_registries[req] = ns.to_dict()
                
        # Generate the graph
        links = self.strategy.join_artifacts(all_registries, context)
        
        # Store in registry. Key is "graph", value is the list of edges
        # We can append it to the document node id to maintain standard schema structure
        doc_id = getattr(context, "document_id", "document_root")
        if not doc_id and context.registry_manager:
            doc_id = getattr(context.registry_manager, "doc_id", "document_root")
        
        # Save as a single record containing all edges for fast retrieval
        registry.append(doc_id, {
            "schema_version": "1.0",
            "document_id": doc_id,
            "edges": links
        })
