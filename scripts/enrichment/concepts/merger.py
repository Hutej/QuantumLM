"""
Concept Merger for Stage 3B Concept Extraction.

Handles the state mutation of merging one concept into another.
Uses provenance ring buffer to prevent unbounded growth.
"""

from .candidate import ConceptCandidate


class ConceptMerger:
    """Handles the state mutation of merging one concept into another."""
    
    def merge(self, base: ConceptCandidate, target: ConceptCandidate, reason: str, confidence: float):
        """Merge target into base, preserving all evidence and aliases."""
        base.aliases.add(target.canonical_name)
        base.aliases.update(target.aliases)
        base.locations.update(target.locations)
        base.related_equations.update(target.related_equations)
        base.related_tables.update(target.related_tables)
        base.related_references.update(target.related_references)
        base.related_figures.update(target.related_figures)
        
        # Merge mention counts
        base.mention_count += target.mention_count
        
        # Merge evidence logically (OR)
        if target.in_title: base.in_title = True
        if target.in_abstract: base.in_abstract = True
        if target.in_section: base.in_section = True
        if target.in_caption: base.in_caption = True
        if target.has_equations: base.has_equations = True
        if target.has_definition: base.has_definition = True
        
        # Merge sources
        base.sources.update(target.sources)
        
        base.add_provenance({
            "step": "CanonicalizationEngine",
            "algorithm": "InvertedTokenIndexMerge",
            "original": target.canonical_name,
            "transformation": base.canonical_name,
            "reason": reason,
            "confidence": confidence,
        })
