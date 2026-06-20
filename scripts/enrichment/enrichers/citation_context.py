import uuid
from abc import ABC, abstractmethod
from typing import Dict, Any, List

from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class CitationContextExtractorStrategy(ABC):
    @abstractmethod
    def classify_citation(self, text: str) -> Dict[str, Any]:
        pass

class RegexCitationContextExtractor(CitationContextExtractorStrategy):
    def classify_citation(self, text: str) -> Dict[str, Any]:
        t = text.lower()
        if any(w in t for w in ["background", "previously", "earlier", "known"]):
            return {"type": "Background", "confidence": 0.6}
        if any(w in t for w in ["related work", "similar to", "prior art"]):
            return {"type": "Related Work", "confidence": 0.7}
        if any(w in t for w in ["adopt", "follow", "based on", "using the method"]):
            return {"type": "Method Adoption", "confidence": 0.8}
        if any(w in t for w in ["compare", "outperform", "better than"]):
            return {"type": "Comparison", "confidence": 0.8}
        if any(w in t for w in ["extend", "build upon", "generalize"]):
            return {"type": "Extension", "confidence": 0.8}
        if any(w in t for w in ["validate", "confirm", "agree with"]):
            return {"type": "Validation", "confidence": 0.8}
        if any(w in t for w in ["limitation", "fail", "cannot"]):
            return {"type": "Limitation", "confidence": 0.7}
        if any(w in t for w in ["contradict", "disagree", "contrast"]):
            return {"type": "Contradiction", "confidence": 0.8}
        
        return {"type": "Unknown", "confidence": 0.2}

class CitationContextEnricher(BaseEnricher):
    """
    Determines citation intent and context.
    Uses strategy pattern for extraction logic.
    """
    name = "citation_context"
    version = "1.0.0"
    requires = ["nlp.normalized_concepts", "nlp.claims", "nlp.references"]
    provides = ["nlp.citation_context"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.extractor: CitationContextExtractorStrategy = RegexCitationContextExtractor()

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        norm_ns = {}
        claim_ns = {}
        ref_ns = {}
        if context.registry_manager:
            n_reg = context.registry_manager.get_namespace("concept_normalization")
            c_reg = context.registry_manager.get_namespace("scientific_claims")
            r_reg = context.registry_manager.get_namespace("reference_enricher")
            norm_ns = n_reg.to_dict() if n_reg else {}
            claim_ns = c_reg.to_dict() if c_reg else {}
            ref_ns = r_reg.to_dict() if r_reg else {}
            
        for node_id, records in ref_ns.items():
            node = context.index.get_node(node_id)
            if not node: continue
            
            text = node.text or node.orig_text or ""
            if not text: continue
            
            for rec in records:
                classification = self.extractor.classify_citation(text)
                
                local_concepts = []
                if node_id in norm_ns:
                    for nrec in norm_ns[node_id]:
                        if nrec.get("canonical_name"):
                            local_concepts.append(nrec["canonical_name"])
                            
                local_claims = []
                if node_id in claim_ns:
                    for crec in claim_ns[node_id]:
                        if crec.get("claim_id"):
                            local_claims.append(crec["claim_id"])
                            
                parent = context.index.get_parent(node_id)
                section_id = None
                curr = parent
                while curr:
                    if curr.node_type and "section" in curr.node_type.lower():
                        section_id = curr.id
                        break
                    curr = context.index.get_parent(curr.id)
                    
                registry.append(node_id, {
                    "citation_id": str(uuid.uuid4()),
                    "citation_text": text,
                    "citation_type": classification["type"],
                    "source_node_id": node_id,
                    "section_id": section_id,
                    "linked_claims": list(set(local_claims)),
                    "linked_concepts": list(set(local_concepts)),
                    "confidence": classification["confidence"]
                })
