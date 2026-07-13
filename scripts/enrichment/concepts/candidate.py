"""
ConceptCandidate: Data model for extracted concept candidates.

Design decisions:
- Mentions stored as count (not list) to prevent unbounded memory growth.
- Provenance uses a ring buffer with max 10 entries to prevent JSON bloat.
- Evidence channels are explicit booleans/sets, aggregated at scoring time.
- All fields have sensible defaults via dataclass.
"""

from typing import Dict, Any, List, Set
from dataclasses import dataclass, field


MAX_PROVENANCE = 10


@dataclass
class ConceptCandidate:
    raw_span: str
    cleaned_span: str = ""
    canonical_name: str = ""
    
    # Mention tracking (count, not list, for memory efficiency)
    mention_count: int = 0
    sources: Set[str] = field(default_factory=set)
    locations: Set[str] = field(default_factory=set)
    
    # Evidence channels (structural)
    in_title: bool = False
    in_abstract: bool = False
    in_section: bool = False
    in_caption: bool = False
    has_equations: bool = False
    has_definition: bool = False
    
    # Related artifacts
    related_equations: Set[str] = field(default_factory=set)
    related_tables: Set[str] = field(default_factory=set)
    related_references: Set[str] = field(default_factory=set)
    related_figures: Set[str] = field(default_factory=set)
    
    # Validation & Scoring
    is_valid: bool = True
    rejection_reason: str = ""
    evidence_scores: Dict[str, float] = field(default_factory=dict)
    total_score: float = 0.0
    
    # Post-processing
    aliases: Set[str] = field(default_factory=set)
    concept_type: str = "Unknown"
    ontology_reason: str = ""
    refinement_provenance: List[Dict[str, Any]] = field(default_factory=list)
    why_retained: str = ""
    
    def add_mention(self):
        """Increment mention count."""
        self.mention_count += 1
    
    def add_provenance(self, entry: Dict[str, Any]):
        """Ring buffer append: keeps only the last MAX_PROVENANCE entries."""
        self.refinement_provenance.append(entry)
        if len(self.refinement_provenance) > MAX_PROVENANCE:
            self.refinement_provenance = self.refinement_provenance[-MAX_PROVENANCE:]
