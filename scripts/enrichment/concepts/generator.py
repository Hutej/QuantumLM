"""
Candidate Generator for Stage 3B Concept Extraction.

Generates concept candidates from multiple independent sources:
1. spaCy noun chunks (NLP-based)
2. spaCy named entities (NER-based, filtered)
3. Abbreviation regex (acronym detection)
4. Definition context extraction (parenthetical patterns)

Design: Never reject candidates at generation time. All filtering happens
downstream in the validator. The generator's sole responsibility is recall.

Complexity: O(n) where n is text length (spaCy processes linearly).
"""

import re
from typing import List, Tuple


class CandidateGenerator:
    """Generates concept candidates from text using independent sources."""
    
    # Entity types that are never scientific concepts
    _NER_REJECT = {
        "PERSON", "ORG", "GPE", "DATE", "TIME", "MONEY",
        "PERCENT", "QUANTITY", "ORDINAL", "CARDINAL", "LOC",
        "LANGUAGE", "NORP"
    }
    
    # Pre-compiled patterns (compiled once at class load, not per call)
    _ABBREV_RE = re.compile(r'\b([A-Z][A-Z0-9]{1,7})\b')
    _PAREN_DEF_RE = re.compile(
        r'([A-Za-z][\w\s\-]{2,60})\s*\(\s*([A-Z][A-Z0-9]{1,7})\s*\)'
    )
    
    def __init__(self, nlp):
        self.nlp = nlp
        
    def generate(self, text: str, node_type: str) -> List[Tuple[str, str]]:
        """Returns list of (raw_span, source_type).
        
        Every source is independent. Duplicates are resolved downstream.
        """
        candidates = []
        if not text or not text.strip():
            return candidates
            
        # Source 1: spaCy noun chunks (most important for recall)
        if self.nlp:
            doc = self.nlp(text)
            for chunk in doc.noun_chunks:
                candidates.append((chunk.text, "noun_chunk"))
            
            # Source 2: Named entities (filtered by type)
            for ent in doc.ents:
                if ent.label_ not in self._NER_REJECT:
                    candidates.append((ent.text, "named_entity"))
                    
        # Source 3: Uppercase abbreviations
        for match in self._ABBREV_RE.finditer(text):
            candidates.append((match.group(1), "abbreviation_regex"))
        
        # Source 4: Parenthetical definitions like "Quantum Key Distribution (QKD)"
        for match in self._PAREN_DEF_RE.finditer(text):
            expansion = match.group(1).strip()
            abbr = match.group(2).strip()
            candidates.append((expansion, "parenthetical_definition"))
            candidates.append((abbr, "parenthetical_abbreviation"))
            
        return candidates
