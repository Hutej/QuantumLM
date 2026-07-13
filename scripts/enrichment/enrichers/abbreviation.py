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
        
        # Deterministic extraction of abbreviations
        abbreviations = {}
        
        # We look for explicit declaration structures rather than unbounded lookbehinds
        patterns = [
            # 1. Expansion (ABBR) -> e.g. "Quantum Fourier Transform (QFT)"
            # At most 6 words before the parenthesis. Words can be lower or upper case.
            r'\b((?:[a-zA-Z0-9\-]+\s+){1,6})\(([A-Z0-9]{2,8})\)',
            
            # 2. ABBR (Expansion) -> e.g. "QFT (Quantum Fourier Transform)"
            r'\b([A-Z0-9]{2,8})\s*\(\s*([a-zA-Z0-9\-\s]+?)\s*\)',
            
            # 3. Expansion, abbreviated as ABBR -> e.g. "Quantum Fourier Transform, abbreviated as QFT"
            r'\b((?:[a-zA-Z0-9\-]+\s+){1,6})(?:,|\s)\s*abbreviated\s+(?:as\s+)?([A-Z0-9]{2,8})\b',
            
            # 4. Expansion, also called ABBR -> e.g. "Quantum Fourier Transform, also called QFT"
            r'\b((?:[a-zA-Z0-9\-]+\s+){1,6})(?:,|\s)\s*(?:also\s+)?called\s+([A-Z0-9]{2,8})\b',
            
            # 5. Expansion known as ABBR
            r'\b((?:[a-zA-Z0-9\-]+\s+){1,6})(?:,|\s)\s*known\s+as\s+([A-Z0-9]{2,8})\b'
        ]
        
        for text_node in text_nodes:
            text = text_node.text or text_node.orig_text or ""
            
            for pat_idx, pattern in enumerate(patterns):
                for match in re.finditer(pattern, text):
                    # For patterns 1, 3, 4, 5: group(1) is expansion, group(2) is abbr
                    # For pattern 2: group(1) is abbr, group(2) is expansion
                    if pat_idx == 1:
                        abbreviation = match.group(1).strip()
                        definition = match.group(2).strip()
                    else:
                        definition = match.group(1).strip()
                        abbreviation = match.group(2).strip()
                        
                    # Trim noise from the beginning of the definition (e.g. "it to a controlled-NOT")
                    def_words = definition.split()
                    invalid_starts = {"the", "a", "an", "this", "that", "it", "to", "by", "in", "on", "at", "with", "from", "and", "or"}
                    while def_words and def_words[0].lower() in invalid_starts:
                        def_words.pop(0)
                        
                    definition = " ".join(def_words)
                        
                    # Basic sanity check
                    if abbreviation.isdigit():
                        continue
                        
                    if len(def_words) >= 1 and abbreviation:
                        if abbreviation not in abbreviations:
                            abbreviations[abbreviation] = {
                                "abbreviation": abbreviation,
                                "definition": definition,
                                "first_seen_node": text_node.id,
                                "confidence": 0.90
                            }
        
        for abbr, data in abbreviations.items():
            registry.append(data["first_seen_node"], data)
