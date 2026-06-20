import uuid
from abc import ABC, abstractmethod
from typing import Dict, Any, List

from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class FigureUnderstandingStrategy(ABC):
    @abstractmethod
    def classify_figure(self, caption: str, context_text: str) -> Dict[str, Any]:
        pass

class RegexFigureUnderstandingExtractor(FigureUnderstandingStrategy):
    def classify_figure(self, caption: str, context_text: str) -> Dict[str, Any]:
        text = f"{caption} {context_text}".lower()
        if any(w in text for w in ["architecture", "schematic", "system diagram"]):
            return {"type": "Architecture Diagram", "confidence": 0.8}
        if any(w in text for w in ["flowchart", "flow chart", "workflow"]):
            return {"type": "Flowchart", "confidence": 0.8}
        if any(w in text for w in ["experimental setup", "apparatus"]):
            return {"type": "Experimental Setup", "confidence": 0.8}
        if any(w in text for w in ["quantum circuit", "gate sequence", "ansatz"]):
            return {"type": "Quantum Circuit", "confidence": 0.8}
        if any(w in text for w in ["circuit diagram", "circuit logic"]):
            return {"type": "Circuit Diagram", "confidence": 0.7}
        if any(w in text for w in ["performance", "accuracy vs", "loss curve"]):
            return {"type": "Performance Graph", "confidence": 0.8}
        if any(w in text for w in ["heatmap", "heat map"]):
            return {"type": "Heatmap", "confidence": 0.9}
        if any(w in text for w in ["molecule", "chemical structure"]):
            return {"type": "Molecule", "confidence": 0.9}
        if any(w in text for w in ["algorithm pipeline", "pipeline"]):
            return {"type": "Algorithm Pipeline", "confidence": 0.8}
        if any(w in text for w in ["timeline", "evolution over time"]):
            return {"type": "Timeline", "confidence": 0.8}
        if any(w in text for w in ["result", "plot", "shows the"]):
            return {"type": "Result Plot", "confidence": 0.6}
            
        return {"type": "Unknown", "confidence": 0.3}

class FigureUnderstandingEnricher(BaseEnricher):
    """
    Infers semantic role of figures based on context.
    Uses strategy pattern for classification.
    """
    name = "figure_understanding"
    version = "1.0.0"
    requires = ["nlp.normalized_concepts", "nlp.claims", "data.vision.metadata", "data.equation.metadata"]
    provides = ["nlp.figure_understanding"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.extractor: FigureUnderstandingStrategy = RegexFigureUnderstandingExtractor()

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        norm_ns = {}
        claim_ns = {}
        eq_ns = {}
        img_ns = {}
        if context.registry_manager:
            n_reg = context.registry_manager.get_namespace("concept_normalization")
            c_reg = context.registry_manager.get_namespace("scientific_claims")
            e_reg = context.registry_manager.get_namespace("equation_enricher")
            i_reg = context.registry_manager.get_namespace("image_enricher")
            
            norm_ns = n_reg.to_dict() if n_reg else {}
            claim_ns = c_reg.to_dict() if c_reg else {}
            eq_ns = e_reg.to_dict() if e_reg else {}
            img_ns = i_reg.to_dict() if i_reg else {}
            
        for node_id, records in img_ns.items():
            for rec in records:
                caption = rec.get("caption_text", "")
                parent_sec = rec.get("parent_section")
                
                local_concepts = []
                local_claims = []
                local_eqs = []
                context_paragraphs = []
                
                linked_refs = rec.get("linked_reference_ids", [])
                for ref_id in linked_refs:
                    ref_node = context.index.get_node(ref_id)
                    if ref_node and (ref_node.text or ref_node.orig_text):
                        context_paragraphs.append(ref_node.text or ref_node.orig_text)
                        
                    if ref_id in norm_ns:
                        for nrec in norm_ns[ref_id]:
                            if nrec.get("canonical_name"): local_concepts.append(nrec["canonical_name"])
                    if ref_id in claim_ns:
                        for crec in claim_ns[ref_id]:
                            if crec.get("claim_id"): local_claims.append(crec["claim_id"])
                    if ref_id in eq_ns:
                        local_eqs.append(ref_id)
                        
                context_text = " ".join(context_paragraphs)
                classification = self.extractor.classify_figure(caption, context_text)
                        
                registry.append(node_id, {
                    "figure_id": str(uuid.uuid4()),
                    "figure_type": classification["type"],
                    "caption": caption,
                    "linked_concepts": list(set(local_concepts)),
                    "linked_equations": list(set(local_eqs)),
                    "linked_claims": list(set(local_claims)),
                    "section_id": parent_sec,
                    "confidence": classification["confidence"]
                })
