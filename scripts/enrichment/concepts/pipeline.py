"""
Stage 3B Concept Extraction Pipeline.

Master orchestrator that chains:
  Generator → Cleaner → Validator → Scorer → Reduction → Canonicalizer → Ontology → Output

Responsibility boundary:
  Stage 3B handles ALL linguistic extraction, validation, and normalization.
  Stage 3B.5 handles ONLY refinement (dedup, scoring, abbreviation joining).
  
  A concept that passes Stage 3B should NEVER be a sentence fragment, clause,
  citation, or metadata artifact. Stage 3B.5 should never need to repair these.
"""

from typing import Dict, Any, List
from .candidate import ConceptCandidate
from .generator import CandidateGenerator
from .cleaner import CandidateCleaner
from .validator import CandidateValidator
from .scorer import CandidateScorer
from .canonicalizer import CanonicalizationEngine
from .ontology import OntologyClassifier


class ConceptExtractionPipeline:
    """Master Orchestrator for the Concept Extraction redesign."""
    
    def __init__(self, nlp):
        self.generator = CandidateGenerator(nlp)
        self.cleaner = CandidateCleaner()
        self.validator = CandidateValidator()
        self.scorer = CandidateScorer()
        self.canonicalizer = CanonicalizationEngine()
        self.ontology = OntologyClassifier()
        
    def process_document(self, nodes: List[Any]) -> List[Dict[str, Any]]:
        # Map to hold deduplicated candidates (keyed by cleaned span)
        candidate_map = {}
        
        # Phase 1-3: Generate, Clean, Validate
        for node in nodes:
            if node.node_type not in ("text", "title", "abstract", "section", "caption", "formula"):
                continue
                
            text = node.text or node.orig_text or ""
            raw_spans = self.generator.generate(text, node.node_type)
            
            for raw_span, source in raw_spans:
                cleaned = self.cleaner.clean(raw_span)
                if not cleaned:
                    continue
                    
                is_valid, reason = self.validator.validate(cleaned)
                if not is_valid:
                    continue
                    
                key = cleaned.lower()
                if key not in candidate_map:
                    candidate_map[key] = ConceptCandidate(
                        raw_span=raw_span,
                        cleaned_span=cleaned,
                        canonical_name=cleaned
                    )
                    
                cand = candidate_map[key]
                cand.add_mention()
                cand.sources.add(source)
                cand.locations.add(node.id)
                
                # Structural evidence
                if node.node_type == "formula":
                    cand.related_equations.add(node.id)
                    cand.has_equations = True
                if node.node_type == "title":
                    cand.in_title = True
                if node.node_type == "abstract":
                    cand.in_abstract = True
                if node.node_type == "section":
                    cand.in_section = True
                if node.node_type == "caption":
                    cand.in_caption = True
        
        candidates = list(candidate_map.values())
        
        # Phase 4: Score
        for cand in candidates:
            self.scorer.score(cand)
            
        # Phase 5: Rank
        candidates.sort(key=lambda x: x.total_score, reverse=True)
        
        # Phase 6: Pre-canonicalization reduction
        # Remove low-evidence candidates and substrings of higher-scoring ones
        surviving = [c for c in candidates if c.total_score >= 0.15 or (
            len(c.canonical_name) <= 8 and c.canonical_name.isupper()
        )]
        
        # Substring absorption (O(S²) but S is reduced)
        reduction_skip = set()
        for i, cand in enumerate(surviving):
            if i in reduction_skip:
                continue
            is_abbr = len(cand.canonical_name) <= 8 and cand.canonical_name.isupper()
            if cand.total_score >= 0.35 or is_abbr:
                continue
            cand_norm = " " + cand.canonical_name.lower() + " "
            for j in range(i):
                if j in reduction_skip:
                    continue
                higher_norm = " " + surviving[j].canonical_name.lower() + " "
                if cand_norm in higher_norm:
                    reduction_skip.add(i)
                    break
                    
        retained_for_canon = [c for i, c in enumerate(surviving) if i not in reduction_skip]
        
        # Phase 7: Canonicalize
        retained = self.canonicalizer.canonicalize(retained_for_canon)
        
        # Phase 8: Ontology classification & output
        output = []
        for c in retained:
            ctype, reason = self.ontology.classify(c.canonical_name)
            c.concept_type = ctype
            c.ontology_reason = reason
            
            locs = list(c.locations)
            node_id = locs[0] if locs else "unknown"
            
            output.append({
                "node_id": node_id,
                "record": {
                    "canonical_name": c.canonical_name,
                    "aliases": list(c.aliases),
                    "confidence": c.total_score,
                    "location": {
                        "node_ids": locs,
                        "paragraph_id": node_id
                    },
                    "related_equations": list(c.related_equations),
                    "related_tables": list(c.related_tables),
                    "related_references": list(c.related_references),
                    "concept_type": c.concept_type,
                    "why_retained": "Passed 18-rule validation and evidence threshold.",
                    "evidence_used": c.evidence_scores,
                    "quality_breakdown": {"overall": c.total_score},
                    "refinement_provenance": c.refinement_provenance,
                    "ontology_reason": c.ontology_reason,
                    "mention_count": c.mention_count,
                }
            })
            
        return output
