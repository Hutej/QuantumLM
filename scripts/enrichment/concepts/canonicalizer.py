"""
Canonicalization Engine for Stage 3B Concept Extraction.

Uses an inverted token index to avoid O(N²) pairwise comparisons.
Only candidates sharing at least one informative token are compared.

Pipeline:
1. Build inverted token index (token → candidate indices)
2. For each candidate, gather comparison targets via index
3. Check abbreviation initials match
4. Check Jaccard token overlap (threshold 0.85)
5. Merge matched candidates

Complexity: O(N × T̄ × S̄) where:
  N = number of candidates
  T̄ = average tokens per concept (~2-3)
  S̄ = average bucket size (typically ≪ N)
  
In practice this is near-linear for scientific concept distributions.
"""

from typing import List
from collections import defaultdict
from .candidate import ConceptCandidate
from .merger import ConceptMerger


class CanonicalizationEngine:
    """General-purpose canonicalization engine with no hardcoded scientific terms."""
    
    _STOPWORDS = frozenset({
        "of", "the", "and", "in", "for", "with", "a", "an",
        "on", "to", "by", "at", "or", "from"
    })
    
    def __init__(self):
        self.merger = ConceptMerger()
        
    def _jaccard(self, w1: set, w2: set) -> float:
        if not w1 or not w2:
            return 0.0
        return len(w1 & w2) / len(w1 | w2)
    
    def _tokenize(self, name: str) -> set:
        """Extract informative tokens (lowercase, stopwords removed)."""
        return {w for w in name.lower().split() if w not in self._STOPWORDS}
        
    def canonicalize(self, candidates: List[ConceptCandidate]) -> List[ConceptCandidate]:
        if not candidates:
            return []
        
        # 1. Build inverted index
        token_index = defaultdict(list)
        candidate_tokens = []
        
        for i, c in enumerate(candidates):
            if not c.canonical_name:
                candidate_tokens.append(set())
                continue
            tokens = self._tokenize(c.canonical_name)
            candidate_tokens.append(tokens)
            for t in tokens:
                token_index[t].append(i)
                    
        # 2. Identify abbreviation candidates for forced comparison
        abbreviations = frozenset(
            i for i, c in enumerate(candidates)
            if c.canonical_name and len(c.canonical_name) <= 8
            and c.canonical_name.isalpha() and c.canonical_name.isupper()
        )
        
        final_concepts = []
        skip_indices = set()
        
        for i, base in enumerate(candidates):
            if i in skip_indices:
                continue
                
            base_tokens = candidate_tokens[i]
            
            # Gather comparison targets via inverted index
            targets = set()
            for t in base_tokens:
                for j in token_index[t]:
                    if j > i and j not in skip_indices:
                        targets.add(j)
            
            # Always check abbreviations against all candidates
            for j in abbreviations:
                if j > i and j not in skip_indices:
                    targets.add(j)
                    
            base_norm = base.canonical_name.lower()
            
            for j in targets:
                if j in skip_indices:
                    continue
                    
                target = candidates[j]
                target_norm = target.canonical_name.lower()
                target_tokens = candidate_tokens[j]
                
                # Check 1: Abbreviation initials match
                is_abbr = False
                if len(target_norm) <= 8 and target_norm.isalpha():
                    initials = "".join(w[0] for w in base_norm.split() if w.isalpha())
                    if target_norm == initials:
                        is_abbr = True
                        
                # Check reverse direction too
                if not is_abbr and len(base_norm) <= 8 and base_norm.isalpha():
                    initials = "".join(w[0] for w in target_norm.split() if w.isalpha())
                    if base_norm == initials:
                        is_abbr = True
                
                if is_abbr:
                    skip_indices.add(j)
                    self.merger.merge(base, target, "Abbreviation initials match", 1.0)
                    continue
                    
                # Check 2: Jaccard token overlap
                sim = self._jaccard(base_tokens, target_tokens)
                if sim >= 0.85:
                    skip_indices.add(j)
                    self.merger.merge(base, target, f"Jaccard similarity ({sim:.2f})", sim)
                    
            final_concepts.append(base)
            
        return final_concepts
