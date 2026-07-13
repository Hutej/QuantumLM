"""
Quality Scorer for Stage 3B.5 — Mention-Centric Architecture.

ARCHITECTURAL CHANGE:
  The old scorer used weighted averaging of 11 bounded-transform channels.
  This compressed most scores into a narrow band around ~0.1, making it
  impossible to distinguish strong concepts from weak ones.

  The new scorer uses BAYESIAN LOG-ODDS:
    logit(P(valid)) = w_0 + w_1*f_def + w_2*f_abbrev + w_3*f_type
                      + w_4*f_df + w_5*f_cval + w_6*f_cross

  All features are BINARY (0 or 1), not continuous. This eliminates the
  bounded-transform saturation problem and produces well-separated scores.

  The output P(valid) is a sigmoid: 1 / (1 + exp(-logit)), guaranteed
  to be in [0.0, 1.0].

  Weight justification:
    w_0 = -1.5   Bias (prior: most raw extractions are noise)
    w_1 =  1.0   f_def: Has a formal definition → strong signal
    w_2 =  1.0   f_abbrev: Has abbreviation expansion → established term
    w_3 =  0.5   f_type: Has ontology type (not "Untyped") → moderate signal
    w_4 =  0.5   f_df: Appears in >1 document → moderate signal
    w_5 =  0.8   f_cval: C-value above threshold → termhood confirmed
    w_6 =  1.2   f_cross: Cross-document frequency ≥ 3 → strongest signal

  Also preserves backward-compatible quality_metrics and confidence_explanation
  fields for downstream JSON consumers.
"""

import math
from typing import Dict, Any, List


class QualityScorer:
    """Bayesian log-odds quality scorer with binary features."""

    # Bayesian log-odds weights
    W_BIAS   = -0.5   # w_0: prior (relaxed to give single-document concepts a fair chance)
    W_DEF    =  1.0   # w_1: has formal definition
    W_ABBREV =  1.0   # w_2: has abbreviation expansion
    W_TYPE   =  0.5   # w_3: has ontology type (not Untyped)
    W_DF     =  0.5   # w_4: appears in >1 document
    W_CVAL   =  0.8   # w_5: C-value above threshold
    W_CROSS  =  1.2   # w_6: cross-document frequency ≥ 3

    # C-value threshold for f_cval feature
    CVAL_THRESHOLD = 1.0

    def score(self, concepts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Score entities using Bayesian log-odds over binary features.

        OLD approach: Weighted average of 11 bounded-transform channels.
        NEW approach: Logistic regression over 7 binary features.

        The output p_valid = sigmoid(logit) is guaranteed in [0.0, 1.0].
        Concepts with p_valid > 0.5 pass the downstream Concepthood Gate.

        Args:
            concepts: List of entity dicts with accumulated evidence
                      (from EvidenceAccumulator).

        Returns:
            The same list with p_valid and quality_metrics attached.
        """
        for entity in concepts:
            mentions = entity.get("mentions", [])
            ev = entity.get("_evidence", {})
            name = entity.get("canonical_name", entity.get("surface_form", ""))
            explanations = []

            # === Binary Feature Extraction ===

            # f_def: Has at least one definition context
            definition_count = entity.get("definition_count", 0)
            if definition_count == 0:
                # Fallback to evidence dict for backward compat
                definition_count = 1 if ev.get("definition", 0.0) > 0 else 0
            f_def = 1 if definition_count > 0 else 0
            if f_def:
                explanations.append(f"Has definition ({definition_count} contexts)")

            # f_abbrev: Has abbreviation expansion
            f_abbrev = 1 if (
                any(m.get("is_abbreviation_expansion", False) for m in mentions)
                or ev.get("has_abbreviation", 0.0) > 0
            ) else 0
            if f_abbrev:
                explanations.append("Has abbreviation")

            # f_type: Has at least one ontology type that is not "Untyped"/"Unknown"
            entity_types = entity.get("types", set())
            if isinstance(entity_types, list):
                entity_types = set(entity_types)
            concept_type = entity.get("concept_type", "Untyped")
            all_types = entity_types | {concept_type}
            meaningful_types = all_types - {"Untyped", "Unknown", ""}
            f_type = 1 if meaningful_types else 0
            if f_type:
                explanations.append(f"Typed: {', '.join(sorted(meaningful_types))}")

            # f_df: Appears in more than 1 document
            doc_freq = entity.get("doc_frequency", ev.get("document_frequency", 0))
            f_df = 1 if doc_freq > 1 else 0
            if f_df:
                explanations.append(f"In {doc_freq} documents")

            # f_cval: Maximum C-value across mentions exceeds threshold
            max_cval = max(
                (m.get("c_value", 0.0) for m in mentions),
                default=0.0
            )
            f_cval = 1 if max_cval >= self.CVAL_THRESHOLD else 0
            if f_cval:
                explanations.append(f"C-value {max_cval:.2f} ≥ {self.CVAL_THRESHOLD}")

            # f_cross: Cross-document frequency ≥ 3 (strongest signal)
            f_cross = 1 if doc_freq >= 3 else 0
            if f_cross:
                explanations.append(f"Cross-document ({doc_freq} docs)")

            # === Bayesian Log-Odds Calculation ===
            logit = (
                self.W_BIAS +
                self.W_DEF    * f_def +
                self.W_ABBREV * f_abbrev +
                self.W_TYPE   * f_type +
                self.W_DF     * f_df +
                self.W_CVAL   * f_cval +
                self.W_CROSS  * f_cross
            )

            # Sigmoid activation → P(valid) ∈ [0.0, 1.0]
            p_valid = 1.0 / (1.0 + math.exp(-logit))
            entity["p_valid"] = p_valid

            # === Quality Classification ===
            if p_valid >= 0.80:
                cls = "Excellent"
            elif p_valid >= 0.60:
                cls = "Strong"
            elif p_valid >= 0.40:
                cls = "Average"
            else:
                cls = "Weak"

            if not explanations:
                explanations.append("No supporting evidence")

            # Count active features
            features = [f_def, f_abbrev, f_type, f_df, f_cval, f_cross]
            active = sum(1 for f in features if f > 0)

            # === Backward-Compatible Output ===
            # Preserve quality_metrics structure for downstream JSON consumers
            mention_count = ev.get("mention_count", len(mentions)) if mentions else 1
            entity["quality_metrics"] = {
                "Overall Quality": round(p_valid, 4),
                "Quality Class": cls,
                "Scoring Method": "BayesianLogOdds",
                "Logit": round(logit, 4),
                "Active Features": active,
                "Coverage": round(active / 6.0, 3),
                # Binary feature values for transparency
                "f_definition": f_def,
                "f_abbreviation": f_abbrev,
                "f_ontology_type": f_type,
                "f_doc_frequency": f_df,
                "f_cvalue": f_cval,
                "f_cross_document": f_cross,
                # Raw counts for debugging
                "Definition Count": definition_count,
                "Doc Frequency": doc_freq,
                "Max C-value": round(max_cval, 4),
                "Mention Count": mention_count,
                # Preserved fields for report compatibility
                "Relationship Count": ev.get("total_links", 0),
            }
            entity["confidence_explanation"] = explanations

            # Provenance tracking
            prov = entity.get("refinement_provenance", [])
            prov.append({
                "step": "QualityScorer",
                "algorithm": "BayesianLogOdds",
                "original": name,
                "transformation": cls,
                "reason": " | ".join(explanations),
                "confidence": round(p_valid, 4),
            })
            entity["refinement_provenance"] = prov[-10:]

        return concepts
