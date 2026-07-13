"""
Candidate Scorer for Stage 3B Concept Extraction.

Responsibility: Calculate preliminary evidence scores for candidates based
on structural signals available at extraction time (within a single document).

This is NOT the final quality score. Stage 3B.5 computes the full multi-channel
evidence score using cross-registry information.

Evidence channels available at Stage 3B:
1. Frequency (mention count within document)
2. Title occurrence
3. Abstract occurrence
4. Section occurrence
5. Caption occurrence
6. Equation proximity
7. Source diversity (noun_chunk + named_entity + abbreviation)

Weight justification:
- Frequency: log-scaled to prevent high-frequency generic terms from dominating.
  A concept mentioned 10 times gets 0.5, not 1.0.
- Title/Abstract: These are the most important locations. Combined they can push
  a concept to 0.7 on their own, which is correct because a concept in the title
  IS important.
- Source diversity: Multiple independent extraction sources (noun_chunk + NER)
  confirming the same span is a strong signal.

Complexity: O(1) per candidate.
"""

import math
from .candidate import ConceptCandidate


class CandidateScorer:
    """Calculates independent evidence scores for candidates."""
    
    # Weights (sum intentionally > 1.0 to allow strong concepts to saturate)
    W_FREQUENCY = 0.25
    W_TITLE = 0.30
    W_ABSTRACT = 0.25
    W_SECTION = 0.10
    W_CAPTION = 0.10
    W_EQUATION = 0.15
    W_SOURCE_DIVERSITY = 0.15
    
    def score(self, candidate: ConceptCandidate) -> None:
        """Score a single candidate using local evidence channels."""
        evidence = {}
        score = 0.0
        
        # Channel 1: Frequency (log-scaled, saturates at ~10 mentions)
        freq = candidate.mention_count
        freq_signal = min(1.0, math.log1p(freq) / math.log1p(10))
        score += self.W_FREQUENCY * freq_signal
        evidence["frequency"] = freq
        evidence["frequency_signal"] = round(freq_signal, 3)
        
        # Channel 2: Title occurrence
        if candidate.in_title:
            score += self.W_TITLE
            evidence["in_title"] = True
            
        # Channel 3: Abstract occurrence
        if candidate.in_abstract:
            score += self.W_ABSTRACT
            evidence["in_abstract"] = True
            
        # Channel 4: Section occurrence
        if candidate.in_section:
            score += self.W_SECTION
            evidence["in_section"] = True
            
        # Channel 5: Caption occurrence
        if candidate.in_caption:
            score += self.W_CAPTION
            evidence["in_caption"] = True
            
        # Channel 6: Equation proximity
        if candidate.has_equations:
            score += self.W_EQUATION
            evidence["has_equations"] = True
            
        # Channel 7: Source diversity
        n_sources = len(candidate.sources)
        if n_sources >= 2:
            diversity = min(1.0, n_sources / 3.0)
            score += self.W_SOURCE_DIVERSITY * diversity
            evidence["source_diversity"] = n_sources
            
        candidate.total_score = min(score, 1.0)
        candidate.evidence_scores = evidence
