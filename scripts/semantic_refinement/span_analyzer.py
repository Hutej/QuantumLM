"""
Grammar-based Span Validator for Stage 3B.5 — Mention-Centric Architecture.

Uses spaCy DEPENDENCY PARSING (not just POS tags) to validate term candidates.
A valid term must match the grammar:

  Term -> PreModifier* HeadNoun PostModifier*

  HeadNoun:     Token with POS in {NOUN, PROPN}. Must not be a pronoun or gerund.
  PreModifier:  Tokens with dep in {amod, compound, nummod} preceding the head.
  PostModifier: Tokens with dep in {prep, pobj} following the head (only "of" phrases).

Exclusions:
  - Tokens with dep in {advcl, relcl, mark, ccomp} → reject the span.
  - Sentence adverbs (e.g., "only", "also", "thus") → reject the span.

Also computes:
  - C-value termhood scores for frequency-based filtering.
  - Head-lemma extraction for downstream blocking in DuplicateResolver.

This replaces the previous POS-only and keyword-heuristic approach with
a strict dependency-based grammar that deterministically rejects fragments
like "their Hamiltonian" and "given drift Hamiltonian H".
"""

import re
import math
from typing import Dict, Any, Optional, Tuple
from functools import lru_cache


class SpanQualityAnalyzer:
    """Grammar-based span quality analyzer using dependency parsing."""

    # Dependency labels that indicate clause contamination
    INVALID_DEPS = frozenset({'advcl', 'relcl', 'mark', 'ccomp'})

    # Sentence adverbs that should never appear in a valid term
    SENTENCE_ADVERBS = frozenset({
        'only', 'also', 'thus', 'however', 'therefore',
        'furthermore', 'hence', 'moreover', 'nevertheless',
        'consequently', 'accordingly',
    })

    # Valid dependency labels for pre-modifiers (tokens BEFORE the head noun)
    VALID_PRE_DEPS = frozenset({'amod', 'compound', 'nummod'})

    # Valid dependency labels for post-modifiers (tokens AFTER the head noun)
    VALID_POST_DEPS = frozenset({'prep', 'pobj'})

    METADATA_TOKENS = frozenset({
        "copyright", "funded", "funding", "grant", "contract",
        "acknowledgment", "acknowledgement", "acknowledgments",
        "acknowledgements", "publisher", "springer", "elsevier",
        "wiley", "ieee", "isbn", "issn", "doi", "arxiv", "preprint",
        "submitted", "accepted", "revised", "received",
        "university", "institute", "department", "laboratory",
        "address", "email", "correspondence",
    })

    _REF_PATTERNS = [
        re.compile(r"^(?:in\s+|see\s+|from\s+)?fig(?:ure)?s?\.?\s*\d+", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?eq(?:uation)?s?\.?\s*[\(\d]", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?sec(?:tion)?s?\.?\s*[ivxlcdm\d]+", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?tab(?:le)?s?\.?\s*\d+", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?appendix\s*[a-z\d]", re.I),
        re.compile(r"^(?:in\s+|see\s+|from\s+)?ref(?:erence)?s?\.?\s*[\[\d]", re.I),
    ]
    _ROMAN_RE = re.compile(r"^(?:in\s+)?[ivxlcdm]+$", re.I)
    _NUMBER_RE = re.compile(r"^\d[\d\s\.,\-\+]*$")

    def __init__(self, nlp=None):
        """Initialize with optional spaCy model for dependency-based validation."""
        self.nlp = nlp

    def is_valid_term(self, span) -> bool:
        """Validate a spaCy span against the Term Grammar.

        Uses dependency parsing to reject fragments that survived shallow
        regex/POS chunking in Stage 3B. Examples of rejected spans:
          - "their Hamiltonian" → "their" is DET/PRON, not in {amod, compound, nummod}
          - "given drift Hamiltonian H" → "given" is a verb participle
          - "only the coupling" → "only" is a sentence adverb

        Args:
            span: A spaCy Span object (from doc.noun_chunks or doc[:]).

        Returns:
            True if the span matches the term grammar, False otherwise.
        """
        if span is None or len(span) == 0:
            return False

        # Find the syntactic root of the span
        root = span.root

        # 1. HeadNoun constraint: root must be NOUN or PROPN
        if root.pos_ not in {'NOUN', 'PROPN'}:
            # Exception: single-token spans where spaCy misclassifies a
            # capitalized domain term as ADJ (e.g., "Hamiltonian" → ADJ).
            # Accept if the token is title-cased and the span is just one token.
            if len(span) == 1 and root.text[0].isupper() and root.pos_ == 'ADJ':
                return True
            return False

        # Reject pronouns and gerunds masquerading as nouns
        if root.tag_ in {'PRP', 'PRP$', 'VBG'}:
            return False

        for token in span:
            # 2. Clause contamination: reject entire span
            if token.dep_ in self.INVALID_DEPS:
                return False

            # 3. Sentence adverb contamination
            if token.lower_ in self.SENTENCE_ADVERBS:
                return False

            # Skip the root itself — it's already validated
            if token == root:
                continue

            # 4. PreModifier rules: tokens before the head noun
            if token.i < root.i:
                # Allow determiners to pass through silently only if they're
                # part of a recognized pattern, but reject possessive pronouns
                # like "their", "his", etc. which indicate clause fragments
                if token.pos_ == 'PRON' or token.tag_ in {'PRP$', 'PRP'}:
                    return False
                if token.dep_ not in self.VALID_PRE_DEPS:
                    # Allow determiners (det) and quantifiers — they don't
                    # contaminate the term, but we strip them later.
                    # However, VERB/AUX tokens are always rejected.
                    if token.pos_ in {'VERB', 'AUX'}:
                        return False
                    if token.dep_ == 'det':
                        continue  # Tolerate determiners in grammar check
                    if token.pos_ == 'ADJ' and token.dep_ in {'amod', 'attr'}:
                        continue  # Tolerate adjective modifiers
                    return False

            # 5. PostModifier rules: tokens after the head noun
            if token.i > root.i:
                if token.dep_ not in self.VALID_POST_DEPS:
                    # Allow single-letter symbols like "H" after the noun
                    # (e.g., "Hamiltonian H") — these are common in physics
                    if len(token.text) == 1 and token.text.isupper():
                        continue
                    return False
                # Only allow "of" prepositions in post-modification
                if token.dep_ == 'prep' and token.lower_ != 'of':
                    return False

        return True

    def analyze(self, name: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Analyze a concept span string. Combines structural rules + grammar.

        This method preserves backward compatibility with ConceptQualityFilter
        which calls analyze(name) on string inputs.
        """
        if not name or not name.strip():
            return False, {"rule": "empty_span", "reason": "Empty span", "confidence": 1.0}

        name = name.strip()
        name_lower = name.lower()
        words = name_lower.split()

        # === Structural rules (always apply) ===
        if len(name) <= 1:
            return False, {"rule": "too_short", "reason": f"Single char: '{name}'", "confidence": 1.0}

        if self._ROMAN_RE.match(name_lower):
            return False, {"rule": "roman_numeral", "reason": f"Roman numeral: '{name}'", "confidence": 1.0}

        for pat in self._REF_PATTERNS:
            if pat.match(name_lower):
                return False, {"rule": "doc_reference", "reason": f"Document reference: '{name}'", "confidence": 1.0}

        if self._NUMBER_RE.match(name_lower):
            return False, {"rule": "pure_number", "reason": f"Number: '{name}'", "confidence": 1.0}

        if not re.search(r"[a-zA-Z]", name):
            return False, {"rule": "no_alpha", "reason": f"No alpha: '{name}'", "confidence": 1.0}

        if name_lower.endswith(" et al") or name_lower.endswith(" et al."):
            return False, {"rule": "citation", "reason": f"Citation: '{name}'", "confidence": 1.0}

        # Metadata density
        meta_hits = sum(1 for w in words if w in self.METADATA_TOKENS)
        if meta_hits >= 2 or (len(words) <= 3 and meta_hits >= 1):
            return False, {"rule": "metadata", "reason": f"Metadata: '{name}'", "confidence": 0.9}

        if len(words) >= 7:
            return False, {"rule": "too_long", "reason": f"Too long ({len(words)} words): '{name[:60]}'", "confidence": 0.8}

        # === Dependency-based grammar check (when spaCy available) ===
        if self.nlp and len(words) >= 2:
            doc = self.nlp(name)
            span = doc[:]
            if not self.is_valid_term(span):
                return False, {
                    "rule": "term_grammar",
                    "reason": f"Failed dependency-based term grammar: '{name}'",
                    "confidence": 0.95
                }

        return True, None

    def calculate_c_value(self, term: str, freq_dict: Dict[str, int]) -> float:
        """Calculate C-value termhood score.

        C_value(t) = log2(|t|) * freq(t)                      if t is NOT nested
        C_value(t) = log2(|t|) * (freq(t) - 1/T * Σ freq(t_a)) if t IS nested

        Where t_a are longer terms containing t, and T is the number of such terms.
        If C-value ≤ 0, the mention should be dropped.

        Args:
            term: The surface form of the term.
            freq_dict: Dict mapping term strings to their corpus frequency.

        Returns:
            C-value score (≥ 0.0). Returns 0.0 for terms not in freq_dict.
        """
        freq_t = freq_dict.get(term, 0)
        length_t = len(term.split())

        if freq_t == 0:
            return 0.0

        # Find all longer terms t_a that contain t as a substring
        longer_terms = [t_a for t_a in freq_dict if term in t_a and t_a != term]
        T = len(longer_terms)

        # Smoothing: single-word terms get log2(2) = 1.0
        length_log = math.log2(length_t) if length_t > 1 else math.log2(2)

        if T == 0:
            # Term is not nested inside any longer term
            c_val = length_log * freq_t
        else:
            # Term is nested: discount by average frequency of containing terms
            sum_freq_t_a = sum(freq_dict.get(t_a, 0) for t_a in longer_terms)
            c_val = length_log * (freq_t - (1.0 / T) * sum_freq_t_a)

        return max(0.0, c_val)

    def extract_head_lemma(self, span) -> str:
        """Extract the syntactic head noun lemma from a spaCy span.

        Used for downstream blocking in DuplicateResolver — mentions are
        only compared within the same head_lemma block.

        Args:
            span: A spaCy Span object.

        Returns:
            Lowercased lemma of the syntactic head noun. Falls back to
            the full span text if no NOUN/PROPN root is found.
        """
        if span is None or len(span) == 0:
            return ""

        root = span.root
        if root.pos_ in {'NOUN', 'PROPN'}:
            return root.lemma_.lower()

        # Handle single-token capitalized terms misclassified as ADJ
        if len(span) == 1 and root.text[0].isupper() and root.pos_ == 'ADJ':
            return root.lemma_.lower()

        # Fallback: find rightmost NOUN/PROPN in the span
        for token in reversed(span):
            if token.pos_ in {'NOUN', 'PROPN'}:
                return token.lemma_.lower()

        return span.text.lower()
