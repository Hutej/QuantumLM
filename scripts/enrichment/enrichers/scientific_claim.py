import uuid
import re
from abc import ABC, abstractmethod
from typing import Dict, Any, List

from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class ScientificClaimExtractorStrategy(ABC):
    @abstractmethod
    def extract_claims(self, text: str) -> List[Dict[str, Any]]:
        pass

class RegexScientificClaimExtractor(ScientificClaimExtractorStrategy):
    def extract_claims(self, text: str) -> List[Dict[str, Any]]:
        results = []
        if not text:
            return results
            
        patterns = [
            (r'(?:[Ww]e propose|[Ww]e present|[Ww]e introduce)\s+(.+?)(?:\.|$)', "PROPOSAL"),
            (r'(?:[Ww]e demonstrate|[Ww]e show|[Ww]e find|[Ww]e prove|[Ww]e observe)\s+(.+?)(?:\.|$)', "FINDING"),
            (r'(?:[Oo]ur results show|[T]hese results indicate|[T]he data suggests)\s+(.+?)(?:\.|$)', "CONCLUSION"),
            (r'(?:[T]his method achieves|[T]he algorithm achieves)\s+(.+?)(?:\.|$)', "PERFORMANCE")
        ]
        
        for p, ctype in patterns:
            for match in re.finditer(p, text):
                claim_text = match.group(1).strip()
                if len(claim_text.split()) > 3:
                    results.append({
                        "claim_text": claim_text,
                        "claim_type": ctype,
                        "confidence": 0.8
                    })
        return results

class ScientificClaimEnricher(BaseEnricher):
    """
    Extracts scientific claims.
    Uses strategy pattern for extraction logic.
    """
    name = "scientific_claims"
    version = "1.0.0"
    requires = ["nlp.normalized_concepts", "data.equation.metadata"] 
    provides = ["nlp.claims"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.extractor: ScientificClaimExtractorStrategy = RegexScientificClaimExtractor()

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        norm_ns = {}
        eq_ns = {}
        if context.registry_manager:
            n_reg = context.registry_manager.get_namespace("concept_normalization")
            e_reg = context.registry_manager.get_namespace("equation_enricher")
            
            norm_ns = n_reg.to_dict() if n_reg else {}
            eq_ns = e_reg.to_dict() if e_reg else {}
            
        text_nodes = context.get_nodes_by_type("text")
        
        for text_node in text_nodes:
            text = text_node.text or text_node.orig_text or ""
            claims = self.extractor.extract_claims(text)
            
            if not claims:
                continue
                
            local_concepts = []
            if text_node.id in norm_ns:
                for rec in norm_ns[text_node.id]:
                    if rec.get("canonical_name"):
                        local_concepts.append(rec["canonical_name"])
                        
            parent = context.index.get_parent(text_node.id)
            section_id = None
            curr = parent
            while curr:
                if curr.node_type and "section" in curr.node_type.lower():
                    section_id = curr.id
                    break
                curr = context.index.get_parent(curr.id)
                
            linked_eqs = []
            siblings = context.index.children_map.get(parent.id if parent else None, [])
            for sib_id in siblings:
                if sib_id in eq_ns: linked_eqs.append(sib_id)
                
            for claim in claims:
                registry.append(text_node.id, {
                    "claim_id": str(uuid.uuid4()),
                    "claim_text": claim["claim_text"],
                    "claim_type": claim["claim_type"],
                    "source_node_id": text_node.id,
                    "section_id": section_id,
                    "linked_concepts": list(set(local_concepts)),
                    "linked_equations": linked_eqs,
                    "confidence": claim["confidence"]
                })
