"""
Mention Adapter for Stage 3B.5 — Anti-Corruption Layer.

Converts raw Stage 3B JSON registries into the Mention-Centric schema
required by the redesigned pipeline. Each raw concept dictionary from
registries["concept_normalization"] becomes a unified Mention dictionary
with head_lemma, tokens, and context flags.

This module is the ONLY entry point from raw JSON into the pipeline.
All downstream modules operate on Mention dictionaries, never raw JSON.

Key operations:
  1. Build O(1) node_id lookup sets from definition_extraction and
     scientific_claims registries.
  2. Parse each canonical_name with spaCy to extract syntactic head
     and token set.
  3. Cross-reference location.node_ids to flag definition/claim contexts.
  4. Attach the spaCy span (_spacy_span) so the SpanQualityAnalyzer can
     run grammar checks without re-parsing.
"""

import uuid
from typing import Dict, Any, List, Set


class MentionAdapter:
    """Converts raw Stage 3B concept registries into Mention dictionaries."""

    def __init__(self, nlp):
        """Initialize with a spaCy language model (e.g. en_core_web_sm)."""
        self.nlp = nlp

    def _build_node_id_set(self, registry_entries) -> Set[str]:
        """Build an O(1) lookup set of all node_ids from a registry.

        Handles both dict-of-lists (node_id -> [records]) and
        flat list ([records]) formats that appear in Stage 3B output.
        """
        node_ids = set()
        if isinstance(registry_entries, dict):
            # Format: {node_id: [record, ...]} — node_id IS the key
            for node_id, records in registry_entries.items():
                node_ids.add(node_id)
                if isinstance(records, list):
                    for rec in records:
                        for nid in rec.get("location", {}).get("node_ids", []):
                            node_ids.add(nid)
        elif isinstance(registry_entries, list):
            # Format: [record, ...] — node_ids inside each record
            for rec in registry_entries:
                for nid in rec.get("location", {}).get("node_ids", []):
                    node_ids.add(nid)
        return node_ids

    def adapt(self, registries: Dict[str, Any], doc_id: str) -> List[Dict[str, Any]]:
        """Convert raw JSON registries into a list of Mention dictionaries.

        Args:
            registries: The full registries dict from a Stage 3B semantic IR JSON.
            doc_id: Document identifier for provenance tracking.

        Returns:
            List of Mention dicts, each containing:
              - mention_id, doc_id, surface_form, head_lemma, tokens
              - is_definition_context, is_claim_context, is_abbreviation_expansion
              - types (set), node_ids, _spacy_span
              - Original fields preserved for downstream compatibility:
                canonical_name, concept_type, confidence, aliases, location,
                refinement_provenance, quality_breakdown, evidence_used,
                related_equations, related_references
        """
        # Gracefully handle missing registries
        raw_concepts_registry = registries.get("concept_normalization", {})
        definitions = registries.get("definition_extraction", {})
        claims = registries.get("scientific_claims", {})

        # 1. Build O(1) lookup sets for context cross-referencing
        def_node_ids = self._build_node_id_set(definitions)
        claim_node_ids = self._build_node_id_set(claims)

        # Flatten concept_normalization: it's typically {node_id: [records]}
        raw_concepts = []
        if isinstance(raw_concepts_registry, dict):
            for recs in raw_concepts_registry.values():
                if isinstance(recs, list):
                    raw_concepts.extend(recs)
                elif isinstance(recs, dict):
                    raw_concepts.append(recs)
        elif isinstance(raw_concepts_registry, list):
            raw_concepts = raw_concepts_registry

        mentions = []
        for raw_c in raw_concepts:
            canonical_name = raw_c.get("canonical_name", "")
            if not canonical_name or not canonical_name.strip():
                continue

            canonical_name = canonical_name.strip()

            # 2. Parse surface form with spaCy for syntactic analysis
            doc = self.nlp(canonical_name)

            # 2b. Strip determiners ("The", "This", "A", "An", etc.)
            # "The Hamiltonian" → "Hamiltonian", "This coupling" → "coupling"
            non_det_indices = [t.i for t in doc if t.dep_ != 'det']
            if non_det_indices:
                cleaned_span = doc[non_det_indices[0]:non_det_indices[-1] + 1]
                cleaned_surface = cleaned_span.text.strip()
            else:
                # All tokens are determiners — keep the original (rare edge case)
                cleaned_span = doc[:]
                cleaned_surface = canonical_name

            # If stripping determiners changed the surface form, use the cleaned version
            if cleaned_surface and cleaned_surface != canonical_name:
                canonical_name = cleaned_surface

            # 3. Extract Head-Noun Lemma — the syntactic root of the NP
            # This strips away junk modifiers like "their" or "given drift"
            # and keeps only the core noun (e.g., "Hamiltonian")
            root_token = cleaned_span.root

            if root_token.pos_ in {'NOUN', 'PROPN'}:
                head_lemma = root_token.lemma_.lower()
            elif len(cleaned_span) == 1 and root_token.text[0].isupper() and root_token.pos_ == 'ADJ':
                # Handle capitalized domain terms spaCy misclassifies as ADJ
                # (e.g., "Hamiltonian" → ADJ instead of NOUN)
                head_lemma = root_token.lemma_.lower()
            else:
                # If the syntactic root isn't a noun, scan for the rightmost
                # NOUN/PROPN as a fallback (common in fragments)
                head_lemma = canonical_name.lower()
                for token in reversed(cleaned_span):
                    if token.pos_ in {'NOUN', 'PROPN'}:
                        head_lemma = token.lemma_.lower()
                        break

            tokens = {t.text.lower() for t in cleaned_span}

            # 4. Cross-reference Node IDs to flag definition/claim contexts
            node_ids = raw_c.get("location", {}).get("node_ids", [])
            is_def = any(nid in def_node_ids for nid in node_ids)
            is_claim = any(nid in claim_node_ids for nid in node_ids)

            # 5. Build unified Mention dictionary
            # Preserve original fields for downstream JSON I/O compatibility
            concept_type = raw_c.get("concept_type", "Untyped")
            if concept_type == "Unknown":
                concept_type = "Untyped"

            mention = {
                # --- New Mention-Centric fields ---
                "mention_id": str(uuid.uuid4()),
                "doc_id": doc_id,
                "surface_form": canonical_name,
                "head_lemma": head_lemma,
                "tokens": tokens,
                "is_definition_context": is_def,
                "is_claim_context": is_claim,
                "is_abbreviation_expansion": False,  # Set by AbbreviationExpander
                "types": {concept_type},
                "node_ids": node_ids,
                "_spacy_span": cleaned_span,  # Determiner-stripped span for grammar checks

                # --- Preserved Stage 3B fields for JSON I/O ---
                "canonical_name": canonical_name,
                "concept_type": concept_type,
                "confidence": raw_c.get("confidence", 0.0),
                "aliases": list(raw_c.get("aliases", [])),
                "location": raw_c.get("location", {}),
                "refinement_provenance": list(raw_c.get("refinement_provenance", [])),
                "quality_breakdown": raw_c.get("quality_breakdown", {}),
                "evidence_used": raw_c.get("evidence_used", {}),
                "related_equations": raw_c.get("related_equations", []),
                "related_references": raw_c.get("related_references", []),
                "ontology_reason": raw_c.get("ontology_reason", ""),
            }
            mentions.append(mention)

        return mentions
