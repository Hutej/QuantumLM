from typing import Dict, Any, List, Optional
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class BaseFigureUnderstandingStrategy:
    def understand(self, caption: str, context: str, section: str) -> Dict[str, Any]:
        raise NotImplementedError

class HeuristicFigureUnderstandingStrategy(BaseFigureUnderstandingStrategy):
    def __init__(self):
        # Type keywords
        self.type_patterns = {
            "Architecture": ["architecture", "framework", "system", "pipeline", "workflow", "block diagram", "overview"],
            "Experimental setup": ["setup", "experiment", "apparatus", "equipment", "hardware layout", "device layout"],
            "Quantum circuit": ["circuit", "quantum circuit", "gate sequence", "ansatz"],
            "Loss curve": ["loss", "convergence", "training curve", "epoch"],
            "Scatter plot": ["scatter", "distribution", "cluster"],
            "Heatmap": ["heatmap", "confusion matrix", "correlation"],
            "Microscopy image": ["microscopy", "sem", "tem", "image of"],
            "Molecule": ["molecule", "chemical structure", "ligand", "protein"],
            "State diagram": ["state diagram", "transition", "automaton", "markov"],
            "Timeline": ["timeline", "chronology", "sequence of events"],
            "Algorithm overview": ["algorithm", "flowchart", "pseudo-code"],
            "Line chart": ["plot", "graph", "curve", "vs", "versus"],
            "Bar chart": ["bar chart", "histogram", "counts"]
        }
        
        # Role keywords
        self.role_patterns = {
            "Method Illustration": ["propose", "method", "approach", "novel", "scheme", "framework"],
            "Experimental Validation": ["validate", "verify", "demonstrate", "empirical", "experiment"],
            "Result Visualization": ["result", "show", "performance", "achieve", "outperform", "accuracy", "error"],
            "Comparison Figure": ["compare", "comparison", "benchmark", "baseline", "vs", "versus"],
            "Theory Illustration": ["theory", "theorem", "lemma", "proof", "illustrate the concept", "intuition"],
            "System Overview": ["overview", "system", "architecture", "pipeline"],
            "Hardware Design": ["hardware", "device", "fabrication", "chip", "layout", "schematic"],
            "Dataset Example": ["dataset", "example", "sample", "corpus", "data point"]
        }

    def understand(self, caption: str, context: str, section: str) -> Dict[str, Any]:
        combined = f"{caption} {context} {section}".lower()
        cap_sec = f"{caption} {section}".lower()
        
        fig_type = "Unknown"
        role = "Result Visualization" # Default fallback
        confidence = 0.3
        reasoning = []
        
        # 1. Determine Figure Type (heavily weighted on caption)
        for t_name, patterns in self.type_patterns.items():
            if any(p in cap_sec for p in patterns):
                fig_type = t_name
                confidence += 0.2
                reasoning.append(f"Caption/Section matches type '{t_name}'")
                break
        if fig_type == "Unknown":
            # Check context as fallback
            for t_name, patterns in self.type_patterns.items():
                if any(p in combined for p in patterns):
                    fig_type = t_name
                    confidence += 0.1
                    reasoning.append(f"Context matches type '{t_name}'")
                    break
                    
        # 2. Determine Scientific Role
        found_role = False
        for r_name, patterns in self.role_patterns.items():
            if any(p in combined for p in patterns):
                role = r_name
                confidence += 0.2
                reasoning.append(f"Context matches scientific role '{r_name}'")
                found_role = True
                break
                
        if not found_role:
            if fig_type in ["Architecture", "System Overview", "Workflow", "Pipeline"]:
                role = "Architecture Description"
                confidence += 0.1
                reasoning.append("Inferred role 'Architecture Description' from figure type")
            elif fig_type == "Quantum circuit":
                role = "Quantum Circuit"
                confidence += 0.1
                reasoning.append("Inferred role 'Quantum Circuit' from figure type")
                
        # Bound confidence
        confidence = min(0.95, max(0.1, confidence))
        
        if not reasoning:
            reasoning.append("Default fallback classifications used due to lack of distinct keywords.")
            
        # Extract a short summary of the context
        sentences = [s.strip() for s in context.split('.') if s.strip()]
        summary = ". ".join(sentences[:2]) + "." if sentences else ""
        
        return {
            "figure_type": fig_type,
            "scientific_role": role,
            "confidence": round(confidence, 2),
            "reasoning": reasoning,
            "surrounding_summary": summary
        }

class FigureUnderstandingV2Enricher(BaseEnricher):
    """
    Transforms figures into structured scientific artifacts by analyzing captions, context, and cross-references.
    """
    name = "figure_semantics"
    version = "1.0.0"
    requires = ["image_enricher", "caption_enricher", "reference_enricher", "concept_normalization", "scientific_claims"]
    provides = ["figure_semantics"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.strategy = HeuristicFigureUnderstandingStrategy()

    def _get_node_text(self, context: EnrichmentContext, node_id: str) -> str:
        if not node_id: return ""
        node = context.index.get_node(node_id)
        if not node: return ""
        return node.text or node.orig_text or ""

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        img_ns = {}
        claims_ns = {}
        concept_ns = {}
        ref_ns = {}
        math_sem_ns = {}
        form_rec_ns = {}
        table_sem_ns = {}
        
        if context.registry_manager:
            i_reg = context.registry_manager.get_namespace("image_enricher")
            img_ns = i_reg.to_dict() if i_reg else {}
            
            c_reg = context.registry_manager.get_namespace("scientific_claims")
            claims_ns = c_reg.to_dict() if c_reg else {}
            
            n_reg = context.registry_manager.get_namespace("concept_normalization")
            concept_ns = n_reg.to_dict() if n_reg else {}
            
            r_reg = context.registry_manager.get_namespace("reference_enricher")
            ref_ns = r_reg.to_dict() if r_reg else {}
            
            m_reg = context.registry_manager.get_namespace("math_semantics")
            math_sem_ns = m_reg.to_dict() if m_reg else {}
            
            f_reg = context.registry_manager.get_namespace("formula_recovery")
            form_rec_ns = f_reg.to_dict() if f_reg else {}
            
            t_reg = context.registry_manager.get_namespace("table_semantics")
            table_sem_ns = t_reg.to_dict() if t_reg else {}

        # Pre-compute equation presence in reference paragraphs
        ref_to_eqs = {}
        for source_id, refs in ref_ns.items():
            # If the paragraph has references, does it also have equations?
            # Actually, to find equations related to the figure, we look at the paragraphs that reference the figure
            pass

        for node_id, records in img_ns.items():
            node = context.index.get_node(node_id)
            if not node: continue
            
            # Context gathering
            parent = context.index.get_parent(node_id)
            siblings = context.index.children_map.get(parent.id, []) if parent else []
            try:
                idx = siblings.index(node_id)
                prev_node = siblings[idx-1] if idx > 0 else None
                next_node = siblings[idx+1] if idx < len(siblings)-1 else None
            except ValueError:
                prev_node, next_node = None, None
                
            context_text = f"{self._get_node_text(context, prev_node)} {self._get_node_text(context, next_node)}"
            
            for rec in records:
                caption = rec.get("caption_text", "")
                section = rec.get("parent_section", "")
                
                # Semantic linking
                linked_claims = []
                for claim_recs in claims_ns.values():
                    for c in claim_recs:
                        if node_id in c.get("linked_figures", []):
                            linked_claims.append(c.get("claim_id"))
                            
                linked_concepts = []
                if node_id in concept_ns:
                    for norm in concept_ns[node_id]:
                        linked_concepts.append(norm.get("canonical_name"))
                        
                # Reference analysis: Find what else is in the paragraphs that reference this figure
                linked_eqs = set()
                recovered_eqs = set()
                ref_tables = set()
                
                linked_ref_ids = rec.get("linked_reference_ids", [])
                for ref_id in linked_ref_ids:
                    # ref_id is the paragraph that references the figure
                    # Check if this paragraph contains or references equations
                    # Equations might be children of the paragraph or just sibling nodes in the same section
                    # We can use the reference enricher: does this paragraph also reference an equation?
                    if ref_id in ref_ns:
                        for paragraph_ref_rec in ref_ns[ref_id]:
                            for r in paragraph_ref_rec.get("references", []):
                                if r.get("reference_type") == "equation" and r.get("resolved"):
                                    eq_target = r.get("target_node_id")
                                    if eq_target:
                                        linked_eqs.add(eq_target)
                                        if eq_target in form_rec_ns:
                                            recovered_eqs.add(eq_target)
                                elif r.get("reference_type") == "table" and r.get("resolved"):
                                    tab_target = r.get("target_node_id")
                                    if tab_target:
                                        ref_tables.add(tab_target)
                    
                    # Also collect concepts from referencing paragraphs
                    if ref_id in concept_ns:
                        for norm in concept_ns[ref_id]:
                            linked_concepts.append(norm.get("canonical_name"))
                
                # Execute Strategy
                analysis = self.strategy.understand(caption, context_text, section)
                
                registry.append(node_id, {
                    "schema_version": "1.0",
                    "source_node_id": node_id,
                    "figure_type": analysis["figure_type"],
                    "scientific_role": analysis["scientific_role"],
                    "caption": caption,
                    "linked_concepts": list(set(linked_concepts)),
                    "linked_entities": [], # Placeholder
                    "linked_claims": list(set(linked_claims)),
                    "linked_equations": list(linked_eqs),
                    "recovered_equations": list(recovered_eqs),
                    "referenced_tables": list(ref_tables),
                    "surrounding_summary": analysis["surrounding_summary"],
                    "section_id": section,
                    "confidence": analysis["confidence"],
                    "reasoning": analysis["reasoning"]
                })
