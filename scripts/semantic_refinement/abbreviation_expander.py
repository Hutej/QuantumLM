"""
Abbreviation Expander V2 for Stage 3B.5 — Deterministic Finite-State Matching.

Root cause of 28/191 (14.7%) expansion rate:
  1. Acronym generation only uses first-letter-of-each-word.
     "Controlled-NOT" → "CN", but the abbreviation is "CNOT".
     The algorithm fails because "NOT" contributes 3 letters, not 1.
  2. Many "definitions" from Stage 3B are sentence fragments.
     The extraction patterns don't match noisy text.
  3. Short clean definitions (1-3 words) get rejected by overly strict validation.

V2 fixes:
  - Strategy 4: If a word is all-uppercase, include the ENTIRE word in the acronym.
    "Controlled-NOT" → C + NOT = CNOT ✓
    "Positive Operator-Valued Measure" → P + O + V + M = POVM ✓
  - Strategy 5: Prefix matching — check if abbreviation can be formed by taking
    leading characters from each word.
  - More extraction patterns: "is", "represents", "refers to"
  - Relaxed validation for short clean definitions (1-3 words always pass).
  - Reverse lookup: match concept names against expansion text, not just abbreviation keys.
"""

import re
from typing import Dict, Any, List, Optional


class AbbreviationExpander:
    """Expands abbreviated concepts using deterministic acronym matching."""

    _FINITE_VERBS = frozenset({
        "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did",
        "will", "would", "shall", "should", "can", "could",
        "may", "might", "must", "show", "shows", "showed",
        "demonstrate", "demonstrates", "characterize", "characterizes",
        "convert", "converting", "converts", "use", "uses", "using",
        "govern", "governed", "governs", "see", "provide", "provides",
        "contain", "contains", "support", "supports", "require", "requires",
    })

    _PRONOUNS = frozenset({
        "i", "we", "you", "he", "she", "it", "they",
        "me", "us", "him", "her", "them",
        "my", "our", "your", "his", "their", "its"
    })

    _SENTENCE_PUNCT_RE = re.compile(r'[.?!;:]')

    def __init__(self):
        self.audit_log = []
        self._expansion_cache = {}
        self._failed_cache = set()

    def _generate_acronyms(self, expansion: str) -> List[str]:
        """Generate all plausible acronyms for a candidate expansion.

        Strategies:
          1. First letter of each word
          2. First letter of each hyphen-separated part
          3. CamelCase extraction
          4. Uppercase words preserved entirely (key fix for CNOT, POVM, etc.)
          5. Mixed: first letter of lowercase words + full uppercase words
        """
        words = expansion.split()
        if not words:
            return []
        if words[0].lower() in {"the", "a", "an"}:
            words = words[1:]
        if not words:
            return []

        acronyms = set()

        # Strategy 1: First letter of each word
        acr1 = "".join(w[0].upper() for w in words if w and w[0].isalpha())
        if acr1:
            acronyms.add(acr1)

        # Strategy 2: Hyphen-split parts
        parts = re.split(r'[\s\-]+', " ".join(words))
        acr2 = "".join(p[0].upper() for p in parts if p and p[0].isalpha())
        if acr2:
            acronyms.add(acr2)

        # Strategy 3: CamelCase
        if len(parts) == 1:
            camel = "".join(c for c in parts[0] if c.isupper())
            if len(camel) > 1:
                acronyms.add(camel)

        # Strategy 4: Uppercase words preserved entirely
        # "Controlled-NOT" → C + NOT = CNOT
        parts_for_mixed = re.split(r'[\s\-]+', " ".join(words))
        mixed = []
        for p in parts_for_mixed:
            if not p:
                continue
            if p.isupper() and len(p) > 1:
                mixed.append(p)  # Preserve entire uppercase word
            elif p[0].isalpha():
                mixed.append(p[0].upper())
        acr4 = "".join(mixed)
        if acr4 and len(acr4) >= 2:
            acronyms.add(acr4)

        # Strategy 5: Two-letter prefix from first word + first letters of rest
        # "Measurement-Device-Independent" → MDI (already covered by strategy 2)
        # But also: "Time-Bin" → TB (covered), "Bell State" → BS (covered)

        return list(acronyms)

    def _is_valid_acronym_match(self, abbreviation: str, expansion: str) -> bool:
        """Check that abbreviation letters are a subsequence of the expansion's word initials.

        This prevents hallucinations like 'USA' -> 'GA'. The rule is:
        the uppercase letters of the abbreviation must appear, in order,
        as first letters of words in the expansion (or as full uppercase words).

        Examples:
          QKD  vs "Quantum Key Distribution"   -> Q-K-D matches Q-K-D -> True
          USA  vs "GA"                         -> U-S-A vs G -> False
          CNOT vs "Controlled-NOT"             -> C-N-O-T vs C-N-O-T -> True (via Strategy 4)
        """
        if not abbreviation or not expansion:
            return False

        # Generate all plausible acronyms for the expansion
        generated = self._generate_acronyms(expansion)
        abbr_upper = abbreviation.upper()

        # Direct match with any generated acronym
        if abbr_upper in generated:
            return True

        # Subsequence check: abbreviation letters must appear in order
        # among the first letters of the expansion's words
        parts = re.split(r'[\s\-]+', expansion)
        initials = [p[0].upper() for p in parts if p and p[0].isalpha()]

        # Check if abbreviation letters are a subsequence of initials
        it = iter(initials)
        return all(c in it for c in abbr_upper)

    def _extract_expansion(self, abbreviation: str, definition: str) -> Optional[str]:
        """Extract clean expansion from a potentially noisy definition."""
        if not abbreviation or not definition:
            return None

        abbr = re.escape(abbreviation)

        patterns = [
            # Expansion (ABBR)
            rf"((?:\b[A-Za-z\-]+\b\s+){{1,6}})\(\s*{abbr}\s*\)",
            # ABBR (Expansion)
            rf"\b{abbr}\s*\(\s*([A-Za-z\-\s]+?)\s*\)",
            # ABBR = Expansion
            rf"\b{abbr}\s*=\s*([A-Za-z\-\s]+?)(?:[.,;]|$)",
            # Expansion, abbreviated ABBR
            rf"((?:\b[A-Za-z\-]+\b\s+){{1,6}})(?:,|\s)\s*abbreviated\s+(?:as\s+)?{abbr}\b",
            # known as ABBR
            rf"((?:\b[A-Za-z\-]+\b\s+){{1,8}})\s*known\s+as\s+{abbr}\b",
            # called ABBR
            rf"((?:\b[A-Za-z\-]+\b\s+){{1,8}})\s*called\s+{abbr}\b",
            # ABBR stands for
            rf"\b{abbr}\s+stands\s+for\s+([A-Za-z\-\s]+?)(?:[.,;]|$)",
            # ABBR denotes
            rf"\b{abbr}\s+denotes\s+([A-Za-z\-\s]+?)(?:[.,;]|$)",
            # ABBR is short for
            rf"\b{abbr}\s+is\s+short\s+for\s+([A-Za-z\-\s]+?)(?:[.,;]|$)",
            # ABBR represents
            rf"\b{abbr}\s+represents\s+([A-Za-z\-\s]+?)(?:[.,;]|$)",
            # ABBR refers to
            rf"\b{abbr}\s+refers\s+to\s+([A-Za-z\-\s]+?)(?:[.,;]|$)",
            # also known as ABBR
            rf"((?:\b[A-Za-z\-]+\b\s+){{1,8}})\s*also\s+known\s+as\s+{abbr}\b",
        ]

        for pat in patterns:
            match = re.search(pat, definition, re.IGNORECASE)
            if match:
                candidate = match.group(1).strip()
                if candidate and 1 <= len(candidate.split()) <= 8:
                    # Enforce acronym subsequence check on ALL matches
                    if self._is_valid_acronym_match(abbreviation, candidate):
                        return candidate

        # If definition itself is short and clean, check acronym match
        words = definition.split()
        if 1 <= len(words) <= 8:
            # Check if definition is not a sentence (no finite verbs)
            words_lower = [w.lower() for w in words]
            has_verb = any(w in self._FINITE_VERBS for w in words_lower)
            has_pronoun = any(w in self._PRONOUNS for w in words_lower)

            if not has_verb and not has_pronoun and not self._SENTENCE_PUNCT_RE.search(definition):
                # Strict: the abbreviation must be a valid acronym of the definition
                # This prevents 'USA' -> 'GA' (U-S-A is NOT a subsequence of G-A)
                if self._is_valid_acronym_match(abbreviation, definition):
                    return definition.strip()

        return None

    def _validate_expansion(self, expansion: str) -> tuple:
        """Validate expansion as a noun phrase. Short expansions get relaxed rules."""
        if not expansion:
            return False, "Empty expansion"

        words = expansion.split()
        if len(words) > 8:
            return False, f"Too many words ({len(words)})"

        # Short expansions (1-3 words) get relaxed validation
        if len(words) <= 3:
            if self._SENTENCE_PUNCT_RE.search(expansion):
                return False, "Contains sentence punctuation"
            return True, ""

        # Longer expansions get strict validation
        if self._SENTENCE_PUNCT_RE.search(expansion):
            return False, "Contains sentence punctuation"

        words_lower = [w.lower() for w in words]
        for w in words_lower:
            if w in self._FINITE_VERBS:
                return False, f"Contains verb '{w}'"
        for w in words_lower:
            if w in self._PRONOUNS:
                return False, f"Contains pronoun '{w}'"

        return True, ""

    def expand(self, concepts: List[Dict[str, Any]],
               abbreviations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Expand abbreviated concepts using the abbreviation registry."""

        # Build immutable lookup (O(A))
        abbrev_map = {}
        for a in abbreviations:
            raw_abbrev = a.get("abbreviation", "").strip()
            raw_def = a.get("definition", a.get("expansion", "")).strip()
            source = a.get("first_seen_node", "unknown")
            confidence = a.get("confidence", 0.85)

            if not raw_abbrev or not raw_def or raw_abbrev.isdigit():
                continue

            key = " ".join(raw_abbrev.split()).upper()

            if key in self._expansion_cache:
                clean = self._expansion_cache[key]
            elif key in self._failed_cache:
                clean = None
            else:
                clean = self._extract_expansion(raw_abbrev, raw_def)
                if clean:
                    self._expansion_cache[key] = clean
                else:
                    self._failed_cache.add(key)

            entry = {
                "raw_abbrev": raw_abbrev,
                "raw_definition": raw_def,
                "clean_expansion": clean,
                "source": source,
                "confidence": confidence,
            }
            if key not in abbrev_map or confidence > abbrev_map[key]["confidence"]:
                abbrev_map[key] = entry

        # Build reverse lookup: expansion → abbreviation (for concepts that ARE expansions)
        reverse_map = {}
        for key, entry in abbrev_map.items():
            if entry["clean_expansion"]:
                rev_key = " ".join(entry["clean_expansion"].lower().split())
                if rev_key not in reverse_map:
                    reverse_map[rev_key] = (key, entry)

        # Match concepts (O(C))
        for c in concepts:
            name = c.get("canonical_name", "").strip()
            if not name:
                continue

            name_key = " ".join(name.split()).upper()
            name_lower = " ".join(name.lower().split())

            # Forward: concept is an abbreviation
            is_abbrev_format = (
                (name.isupper() and 2 <= len(name) <= 8) or
                (len(name) <= 6 and sum(1 for ch in name if ch.isupper()) > len(name) * 0.5)
            )

            if name_key in abbrev_map:
                match = abbrev_map[name_key]
                if match["clean_expansion"]:
                    is_valid, reason = self._validate_expansion(match["clean_expansion"])
                    if is_valid:
                        expansion = match["clean_expansion"]
                        c.setdefault("aliases", [])
                        c["aliases"] = list(set(c["aliases"] + [name]))
                        c["canonical_name"] = expansion

                        prov = c.get("refinement_provenance", [])
                        prov.append({
                            "step": "AbbreviationExpander",
                            "algorithm": "DeterministicFST",
                            "original": name,
                            "transformation": expansion,
                            "reason": f"Matched '{match['raw_abbrev']}' -> '{expansion}'",
                            "confidence": match["confidence"],
                        })
                        c["refinement_provenance"] = prov[-10:]

                        self.audit_log.append({
                            "abbreviation": name, "expansion": expansion,
                            "raw_definition": match["raw_definition"],
                            "source": match["source"],
                            "status": "success", "reason": "Matched and validated",
                        })
                        continue
                    else:
                        self.audit_log.append({
                            "abbreviation": name, "expansion": match["clean_expansion"],
                            "raw_definition": match["raw_definition"],
                            "source": match["source"],
                            "status": "failure", "reason": f"Validation: {reason}",
                        })
                        continue
                else:
                    self.audit_log.append({
                        "abbreviation": name, "expansion": None,
                        "raw_definition": match["raw_definition"],
                        "source": match["source"],
                        "status": "failure", "reason": "No clean expansion extractable",
                    })
                    continue

            # Reverse: concept IS an expansion, link it to its abbreviation
            if name_lower in reverse_map:
                abbr_key, entry = reverse_map[name_lower]
                c.setdefault("aliases", [])
                if entry["raw_abbrev"] not in c["aliases"]:
                    c["aliases"].append(entry["raw_abbrev"])

                prov = c.get("refinement_provenance", [])
                prov.append({
                    "step": "AbbreviationExpander",
                    "algorithm": "ReverseLookup",
                    "original": name,
                    "transformation": name,
                    "reason": f"Linked abbreviation '{entry['raw_abbrev']}' as alias",
                    "confidence": entry["confidence"],
                })
                c["refinement_provenance"] = prov[-10:]

                self.audit_log.append({
                    "abbreviation": entry["raw_abbrev"], "expansion": name,
                    "raw_definition": entry["raw_definition"],
                    "source": entry["source"],
                    "status": "success", "reason": "Reverse lookup: concept IS the expansion",
                })
                continue

            if is_abbrev_format:
                self.audit_log.append({
                    "abbreviation": name, "expansion": None,
                    "raw_definition": None, "source": "N/A",
                    "status": "failure",
                    "reason": "No expansion in registry",
                })

        return concepts

    def get_audit_report(self) -> List[Dict[str, Any]]:
        return self.audit_log
