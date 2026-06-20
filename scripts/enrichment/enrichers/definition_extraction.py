import uuid
import re
from abc import ABC, abstractmethod
from typing import Dict, Any, List

from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class DefinitionExtractorStrategy(ABC):
    @abstractmethod
    def extract_definitions(self, text: str, concepts: List[str]) -> List[Dict[str, Any]]:
        pass

class RegexDefinitionExtractor(DefinitionExtractorStrategy):
    def extract_definitions(self, text: str, concepts: List[str]) -> List[Dict[str, Any]]:
        results = []
        if not text:
            return results
            
        # Basic heuristic patterns
        patterns = [
            r'([A-Za-z0-9\-\s]{2,40})\s+(?:is defined as|refers to|can be defined as|is a)\s+(.+?)(?:\.|$)',
            r'(?:[Ww]e define)\s+([A-Za-z0-9\-\s]{2,40})\s+(?:as)\s+(.+?)(?:\.|$)'
        ]
        
        for p in patterns:
            for match in re.finditer(p, text):
                term = match.group(1).strip()
                defn = match.group(2).strip()
                
                if len(term) < 2 or len(defn.split()) < 3:
                    continue
                    
                # To reduce noise, verify if the term overlaps with known concepts
                # If concepts list is empty, we still extract it as a heuristic candidate.
                valid = True
                if concepts:
                    valid = any(c.lower() in term.lower() for c in concepts) or any(term.lower() in c.lower() for c in concepts)
                    
                if valid:
                    results.append({
                        "concept": term,
                        "definition_text": defn,
                        "confidence": 0.75
                    })
        return results

class DefinitionExtractionEnricher(BaseEnricher):
    """
    Extracts explicit scientific definitions.
    Uses strategy pattern for extraction logic.
    """
    name = "definition_extraction"
    version = "1.0.0"
    requires = ["nlp.normalized_concepts"]
    provides = ["nlp.definitions"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.extractor: DefinitionExtractorStrategy = RegexDefinitionExtractor()

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        norm_ns = {}
        if context.registry_manager:
            n_reg = context.registry_manager.get_namespace("concept_normalization")
            norm_ns = n_reg.to_dict() if n_reg else {}
            
        text_nodes = context.get_nodes_by_type("text")
        
        for text_node in text_nodes:
            text = text_node.text or text_node.orig_text or ""
            if not text: continue
            
            local_concepts = []
            if text_node.id in norm_ns:
                for rec in norm_ns[text_node.id]:
                    c_name = rec.get("canonical_name")
                    if c_name: local_concepts.append(c_name)
                    local_concepts.extend(rec.get("aliases", []))
                    
            definitions = self.extractor.extract_definitions(text, local_concepts)
            
            for defn in definitions:
                parent = context.index.get_parent(text_node.id)
                section_id = None
                curr = parent
                while curr:
                    if curr.node_type and "section" in curr.node_type.lower():
                        section_id = curr.id
                        break
                    curr = context.index.get_parent(curr.id)
                    
                registry.append(text_node.id, {
                    "definition_id": str(uuid.uuid4()),
                    "concept": defn["concept"],
                    "definition_text": defn["definition_text"],
                    "source_node_id": text_node.id,
                    "section_id": section_id,
                    "confidence": defn["confidence"]
                })
