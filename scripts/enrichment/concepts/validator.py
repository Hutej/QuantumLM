"""
Candidate Validator for Stage 3B Concept Extraction.

This is the SOLE gatekeeper that determines whether a cleaned span is a valid
scientific concept candidate. If it passes here, it enters the candidate pool.

Design principles:
- Every rejection must be deterministic and explainable.
- Uses spaCy POS information when available via structural heuristics.
- No domain-specific blacklists.
- Sentence fragments, pronouns, citations, metadata, and clause artifacts
  are all rejected HERE, not downstream in Stage 3B.5.

Reject if:
- Empty or single character
- Pure stop word / pure number / Roman numeral
- Contains finite verb (clause detection)
- Contains personal pronoun
- Contains citation syntax ([N], et al., (YYYY))
- Contains document reference (Fig. X, Eq. X, Sec. X)
- Contains metadata tokens (copyright, acknowledgement, etc.)
- Starts with preposition/article (truncated noun phrase)
- Ends with stop word (dangling phrase)
- Contains sentence punctuation (. ? ! ;)
- Exceeds 6 words (unlikely to be a concept)
- Low scientific density (>70% stop words for 4+ word spans)

Complexity: O(w) per span where w = number of words.
"""

import re
from functools import lru_cache


class CandidateValidator:
    """Uses deterministic linguistic validation to reject obvious noise."""
    
    FINITE_VERBS = frozenset({
        # Copula / Auxiliary
        "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having",
        "do", "does", "did",
        # Modal
        "will", "would", "shall", "should", "can", "could",
        "may", "might", "must",
        # Common scientific reporting verbs
        "show", "shows", "showed", "shown",
        "present", "presents", "presented",
        "describe", "describes", "described",
        "demonstrate", "demonstrates", "demonstrated",
        "characterize", "characterizes", "characterized",
        "obtain", "obtains", "obtained",
        "find", "finds", "found",
        "report", "reports", "reported",
        "propose", "proposes", "proposed",
        "consider", "considers", "considered",
        "assume", "assumes", "assumed",
        "discuss", "discusses", "discussed",
        "derive", "derives", "derived",
        "compute", "computes", "computed",
        "calculate", "calculates", "calculated",
        "introduce", "introduces", "introduced",
        "define", "defines", "defined",
        "note", "notes", "noted",
        "observe", "observes", "observed",
        "measure", "measures", "measured",
        "study", "studies", "studied",
        "investigate", "investigates", "investigated",
        "analyze", "analyzes", "analyzed",
        "support", "supports", "supported",
        "see", "require", "requires", "required",
        "provide", "provides", "provided",
        "contain", "contains", "contained",
        "yield", "yields", "yielded",
        "allow", "allows", "allowed",
        "give", "gives", "given",
        "enable", "enables", "enabled",
        "perform", "performs", "performed",
        "represent", "represents", "represented",
        "include", "includes", "included",
        "determine", "determines", "determined",
        "establish", "establishes", "established",
        "result", "results", "resulted",
        "implement", "implements", "implemented",
        "achieve", "achieves", "achieved",
        "reduce", "reduces", "reduced",
        "increase", "increases", "increased",
        "apply", "applies", "applied",
    })
    
    PRONOUNS = frozenset({
        "i", "we", "you", "he", "she", "it", "they",
        "me", "us", "him", "her", "them",
        "my", "our", "your", "his", "their", "its",
        "myself", "ourselves", "yourself", "himself", "herself",
        "itself", "themselves"
    })
    
    STOP_WORDS = frozenset({
        "the", "a", "an", "this", "that", "these", "those",
        "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having",
        "do", "does", "did",
        "will", "would", "shall", "should", "can", "could",
        "may", "might", "must",
        "and", "or", "but", "nor", "not", "no", "so", "yet",
        "in", "on", "at", "by", "for", "with", "from", "to",
        "of", "about", "into", "through", "during", "between",
        "it", "its", "we", "our", "they", "their", "he", "she",
        "him", "her", "his", "you", "your", "my", "me",
        "if", "then", "than", "as", "also", "very", "more", "most",
        "each", "every", "all", "both", "some", "any", "many", "much",
        "such", "only", "just", "already", "still",
        "here", "there", "where", "when", "how", "what", "which", "who",
        "up", "out", "over", "under", "above", "below",
    })
    
    FRAGMENT_STARTERS = frozenset({
        "in", "on", "at", "by", "for", "with", "from", "to",
        "of", "about", "into", "through", "during", "between",
    })
    
    FRAGMENT_ENDERS = frozenset({
        "the", "a", "an", "and", "or", "of", "in", "on", "at",
        "by", "for", "with", "from", "to", "but",
    })
    
    BOILERPLATE = frozenset({
        "abstract", "introduction", "conclusion", "conclusions",
        "references", "bibliography", "acknowledgements", "acknowledgments",
        "acknowledgement", "acknowledgment", "appendix",
        "copyright", "funded", "funding", "grant",
        "submitted", "accepted", "revised", "received",
        "publisher", "springer", "elsevier", "wiley", "ieee",
        "isbn", "issn", "doi", "arxiv", "preprint",
        "university", "institute", "department", "laboratory",
        "address", "email", "correspondence", "summary",
    })
    
    # Pre-compiled patterns (compiled once)
    _URL_RE = re.compile(r'https?://|\S+@\S+')
    _CITATION_RE = re.compile(r'(?i)\b(et al\.?|\[\d+\]|\(\d{4}\))\b')
    _SENTENCE_PUNCT_RE = re.compile(r'[.?!;]')
    _ALPHA_RE = re.compile(r'[a-zA-Z]')
    _REF_PATTERNS = [
        re.compile(r"^(?:in\s+|see\s+|from\s+)?fig(?:ure)?s?\.?\s*\d+", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?eq(?:uation)?s?\.?\s*[\(\d]", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?sec(?:tion)?s?\.?\s*[ivxlcdm\d]+", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?tab(?:le)?s?\.?\s*\d+", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?appendix\s*[a-z\d]", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?ref(?:erence)?s?\.?\s*[\[\d]", re.I),
        re.compile(r"^(?:contract|project|grant)\s+nos?\.?", re.I),
    ]
    _ROMAN_RE = re.compile(r"^(?:in\s+)?[ivxlcdm]+$", re.I)
    _NUMBER_RE = re.compile(r"^\d[\d\s\.,\-\+]*$")
    
    @lru_cache(maxsize=16384)
    def validate(self, span: str) -> tuple:
        """Validate a cleaned span. Returns (is_valid, reason).
        
        Results are cached so identical spans are never validated twice.
        """
        if not span or not span.strip():
            return False, "Empty span"
        
        words = span.split()
        if not words:
            return False, "Empty span"
            
        words_lower = [w.lower() for w in words]
        span_lower = span.lower().strip()
        
        # Rule 1: Single character
        if len(span.strip()) <= 1:
            return False, "Single character"
        
        # Rule 2: No alphabetical content
        if not self._ALPHA_RE.search(span):
            return False, "No alphabetical characters"
        
        # Rule 3: Pure number
        if self._NUMBER_RE.match(span_lower):
            return False, "Pure numeric span"
        
        # Rule 4: Pure stop word
        if span_lower in self.STOP_WORDS:
            return False, "Pure stop word"
        
        # Rule 5: Roman numeral
        if self._ROMAN_RE.match(span_lower):
            return False, "Roman numeral"
        
        # Rule 6: URL/Email
        if self._URL_RE.search(span):
            return False, "Contains URL or email"
        
        # Rule 7: Citation text
        if self._CITATION_RE.search(span):
            return False, "Contains citation"
        
        # Rule 8: Author citation
        if span_lower.endswith(" et al") or span_lower.endswith(" et al."):
            return False, "Author citation"
        
        # Rule 9: Document reference
        for pat in self._REF_PATTERNS:
            if pat.match(span_lower):
                return False, "Document reference"
        
        # Rule 10: Sentence punctuation
        if self._SENTENCE_PUNCT_RE.search(span):
            return False, "Contains sentence punctuation"
        
        # Rule 11: Contains finite verb
        if any(w in self.FINITE_VERBS for w in words_lower):
            return False, f"Contains finite verb"
        
        # Rule 12: Contains pronoun
        if any(w in self.PRONOUNS for w in words_lower):
            return False, "Contains pronoun"
        
        # Rule 13: Boilerplate start
        if words_lower[0] in self.BOILERPLATE:
            return False, "Starts with boilerplate token"
        
        # Rule 14: Fragment starter (preposition start)
        if len(words) >= 2 and words_lower[0] in self.FRAGMENT_STARTERS:
            return False, f"Starts with preposition '{words_lower[0]}'"
        
        # Rule 15: Fragment ender (dangling stop word)
        if len(words) >= 2 and words_lower[-1] in self.FRAGMENT_ENDERS:
            return False, f"Ends with stop word '{words_lower[-1]}'"
        
        # Rule 16: Excessive length
        if len(words) > 6:
            return False, f"Too long ({len(words)} words)"
        
        # Rule 17: Low scientific density (for 4+ word spans)
        if len(words) >= 4:
            stop_count = sum(1 for w in words_lower if w in self.STOP_WORDS)
            scientific_density = 1.0 - (stop_count / len(words))
            if scientific_density < 0.4:
                return False, f"Low scientific density ({scientific_density:.2f})"
        
        # Rule 18: Boilerplate density
        meta_hits = sum(1 for w in words_lower if w in self.BOILERPLATE)
        if meta_hits >= 2 or (len(words) <= 3 and meta_hits >= 1):
            return False, "Contains boilerplate tokens"
        
        return True, ""
