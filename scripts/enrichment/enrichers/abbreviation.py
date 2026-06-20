import re
from typing import Dict, Any, List
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class AbbreviationResolutionEnricher(BaseEnricher):
    """
    Detects abbreviation-definition pairs in text.
    """
    name = "abbreviation_resolution"
    version = "1.0.0"
    requires = []
    provides = ["nlp.abbreviations"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        text_nodes = context.get_nodes_by_type("text")
        
        # Simple heuristic for Abbreviation (Definition)
        # e.g., Quantum Fourier Transform (QFT)
        pattern = r'\b([A-Z][a-zA-Z0-9\-\s]+)\s*\(([A-Z0-9]{2,})\)'
        
        abbreviations = {}
        
        for text_node in text_nodes:
            text = text_node.text or text_node.orig_text or ""
            for match in re.finditer(pattern, text):
                definition = match.group(1).strip()
                abbreviation = match.group(2).strip()
                
                if len(definition.split()) > 1 and abbreviation:
                    if abbreviation not in abbreviations:
                        abbreviations[abbreviation] = {
                            "abbreviation": abbreviation,
                            "definition": definition,
                            "first_seen_node": text_node.id,
                            "confidence": 0.85
                        }
        
        for abbr, data in abbreviations.items():
            registry.append(data["first_seen_node"], data)
