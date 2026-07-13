"""
Final Concept Filter for Stage 3B.5.

This is the ONLY module that may discard concepts. It runs AFTER evidence
accumulation and quality scoring. Concepts are discarded only if:

1. Grammar-based span analysis fails (via SpanQualityAnalyzer with spaCy)
2. Person entity cross-reference match
3. Quality score below minimum threshold

This module NEVER runs before evidence accumulation.
"""

import re
from typing import Dict, Any, List
from scripts.semantic_refinement.span_analyzer import SpanQualityAnalyzer


class ConceptQualityFilter:
    """Final filter — runs after evidence accumulation and scoring."""

    # Minimum quality score to survive (concepts below this are noise)
    MIN_QUALITY_THRESHOLD = 0.05

    def __init__(self, nlp=None):
        self.span_analyzer = SpanQualityAnalyzer(nlp=nlp)

    def _build_person_index(self, registries: Dict[str, Any]) -> set:
        person_names = set()
        cit_ns = registries.get("citation_context", {})
        for doc_records in cit_ns.values():
            for rec in doc_records:
                for author in rec.get("cited_authors", []):
                    if isinstance(author, str):
                        person_names.add(author.strip().lower())
                cit_text = rec.get("citation_text", "")
                for m in re.findall(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+et\s+al", cit_text):
                    person_names.add(m.strip().lower())

        el_ns = registries.get("entity_linking", {})
        for doc_records in el_ns.values():
            for rec in doc_records:
                name = rec.get("canonical_name", "")
                if not name: continue
                words = name.split()
                if 2 <= len(words) <= 3 and all(
                    w[0].isupper() and w[1:].islower() for w in words if len(w) > 1
                ):
                    person_names.add(name.lower())

        def_ns = registries.get("definition_extraction", {})
        defined = set()
        for doc_records in def_ns.values():
            for rec in doc_records:
                t = rec.get("concept", "")
                if t: defined.add(t.lower())
        person_names -= defined
        return person_names

    def filter(self, concepts: List[Dict[str, Any]], registries: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Final filtering — AFTER evidence accumulation and scoring."""
        person_names = self._build_person_index(registries)

        filtered = []
        for c in concepts:
            name = c.get("canonical_name", "").strip()
            if not name:
                continue

            # 1. Grammar-based span validation
            is_valid, rejection = self.span_analyzer.analyze(name)
            if not is_valid:
                prov = c.get("refinement_provenance", [])
                prov.append({
                    "step": "FinalFilter",
                    "algorithm": "GrammarBasedSpanAnalysis",
                    "original": name,
                    "transformation": None,
                    "reason": rejection["reason"],
                    "rule": rejection["rule"],
                    "confidence": rejection["confidence"],
                })
                c["refinement_provenance"] = prov[-10:]
                continue

            # 2. Person entity filtering
            if name.lower() in person_names:
                prov = c.get("refinement_provenance", [])
                prov.append({
                    "step": "FinalFilter",
                    "algorithm": "PersonEntity",
                    "original": name,
                    "transformation": None,
                    "reason": f"Person entity: '{name}'",
                    "rule": "person_entity",
                    "confidence": 0.8,
                })
                c["refinement_provenance"] = prov[-10:]
                continue

            # 3. Quality score threshold
            quality = c.get("quality_metrics", {}).get("Overall Quality", 0)
            if quality < self.MIN_QUALITY_THRESHOLD:
                prov = c.get("refinement_provenance", [])
                prov.append({
                    "step": "FinalFilter",
                    "algorithm": "QualityThreshold",
                    "original": name,
                    "transformation": None,
                    "reason": f"Quality {quality:.4f} below threshold {self.MIN_QUALITY_THRESHOLD}",
                    "rule": "low_quality",
                    "confidence": 1.0,
                })
                c["refinement_provenance"] = prov[-10:]
                continue

            filtered.append(c)

        return filtered
