from typing import Dict, Any, List
from ..knowledge_unit import KnowledgeUnitQuality, KnowledgeUnit

class QualityScorer:
    def score(self, ku: KnowledgeUnit, edges: List[Dict[str, Any]]) -> KnowledgeUnitQuality:
        # Coverage
        doc_ids = set()
        for l in [ku.definitions, ku.claims, ku.equations, ku.tables, ku.figures]:
            for item in l:
                if item.source and item.source.document_id:
                    doc_ids.add(item.source.document_id)
        
        art_count = len(ku.definitions) + len(ku.claims) + len(ku.equations) + len(ku.tables) + len(ku.figures)
        rel_count = len(edges)
        
        coverage = min(1.0, art_count / 15.0)
        
        # Confidence
        confs = [e.get("confidence", 0.0) for e in edges]
        avg_conf = sum(confs) / len(confs) if confs else 0.85
        
        # Completeness & Coverages
        def_cov = 1.0 if ku.definitions else 0.0
        eq_cov = min(1.0, len(ku.equations) / 2.0)
        fig_cov = min(1.0, len(ku.figures) / 2.0)
        tab_cov = min(1.0, len(ku.tables) / 2.0)
        claim_cov = min(1.0, len(ku.claims) / 3.0)
        cit_cov = min(1.0, len(ku.citations) / 3.0)
        
        comps = (def_cov + eq_cov + fig_cov + tab_cov + claim_cov) / 5.0
        
        # Artifact Diversity
        present_types = sum([1 for l in [ku.definitions, ku.claims, ku.equations, ku.tables, ku.figures, ku.citations] if len(l) > 0])
        diversity = present_types / 6.0
        
        # Relationship Density
        density = min(1.0, rel_count / (art_count + 1))
        
        q = KnowledgeUnitQuality(
            coverage_score=round(coverage, 3),
            confidence_score=round(avg_conf, 3),
            completeness_score=round(comps, 3),
            definition_coverage=round(def_cov, 3),
            equation_coverage=round(eq_cov, 3),
            figure_coverage=round(fig_cov, 3),
            table_coverage=round(tab_cov, 3),
            claim_coverage=round(claim_cov, 3),
            citation_coverage=round(cit_cov, 3),
            artifact_diversity=round(diversity, 3),
            relationship_density=round(density, 3),
            evidence_count=len(ku.claims),
            document_count=len(doc_ids) or 1,
            artifact_count=art_count,
            relationship_count=rel_count
        )
        return q
