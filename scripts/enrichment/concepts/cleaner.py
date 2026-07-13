"""
Candidate Cleaner for Stage 3B Concept Extraction.

Responsibility: Normalize raw text spans into clean canonical forms.
This module performs ONLY text normalization. It does NOT reject candidates.

Pipeline:
1. Unicode normalization (NFKD → ASCII)
2. Whitespace collapse
3. OCR artifact removal (brackets, quotes)
4. Trailing punctuation strip
5. Leading determiner removal
6. Possessive normalization ("system's" → "system")

Complexity: O(w) per span where w = number of words.
"""

import re
import string
import unicodedata
from functools import lru_cache


class CandidateCleaner:
    """Normalizes candidates without aggressively filtering them."""
    
    _DETERMINERS = frozenset({
        "the", "a", "an", "this", "that", "these", "those",
        "some", "any", "all", "each", "every", "no", "such"
    })
    
    # Pre-compiled patterns
    _BRACKET_RE = re.compile(r'^[\[\(\{\'\"\`]+|[\]\)\}\'\"\`]+$')
    _WHITESPACE_RE = re.compile(r'\s+')
    _POSSESSIVE_RE = re.compile(r"'s\b", re.IGNORECASE)
    
    @lru_cache(maxsize=8192)
    def clean(self, raw_span: str) -> str:
        """Clean a raw span. Results are cached for deduplication performance."""
        # 1. Unicode normalization
        span = unicodedata.normalize('NFKD', raw_span).encode('ASCII', 'ignore').decode('utf-8')
        
        # 2. Whitespace normalization
        span = self._WHITESPACE_RE.sub(' ', span).strip()
        
        # 3. OCR artifact removal
        span = self._BRACKET_RE.sub('', span)
        span = span.strip(string.punctuation + ' ')
        
        # 4. Possessive normalization
        span = self._POSSESSIVE_RE.sub('', span)
        
        if not span:
            return ""
        
        # 5. Leading determiner removal
        words = span.split()
        while words and words[0].lower() in self._DETERMINERS:
            words.pop(0)
            
        return " ".join(words).strip()
