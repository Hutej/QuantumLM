"""
Evidence Accumulator for Stage 3B.5 — Mention-Centric Architecture.

ARCHITECTURAL CHANGE:
  The old EvidenceAccumulator used TOKEN-OVERLAP matching to link evidence
  to concepts. This was O(C × R) and produced false positives when unrelated
  concepts shared common tokens (e.g., "quantum" appearing in both
  "quantum key distribution" and "quantum error correction").

  The new architecture uses EXACT entity_id grouping. By this point in the
  pipeline, DuplicateResolver has already assigned entity_ids via Union-Find.
  We simply iterate over each entity's mentions list and aggregate counts.

  REMOVED methods:
    - _token_overlap_match()
    - _build_token_lookup()
    - _build_claim_lookup()
    - _build_entity_lookup()
  These are no longer needed because evidence is accumulated from the
  mentions themselves, not by fuzzy-matching against registry entries.

  PRESERVED methods:
    - _build_abbreviation_set() — still useful for feature extraction
    - _build_section_index() — still useful for section importance signals
    - _build_link_index() — still useful for artifact link counts

Complexity: O(E × M̄) where E = entities, M̄ = avg mentions per entity.
"""

from typing import Dict, Any, List, Set, FrozenSet
from collections import defaultdict


class EvidenceAccumulator:
    """Accumulates evidence via exact entity_id grouping over mentions."""

    _STOPWORDS = frozenset({
        "the", "a", "an", "this", "that", "these", "those",
        "is", "are", "was", "were", "be", "been", "being",
        "and", "or", "but", "not", "no", "so",
        "in", "on", "at", "by", "for", "with", "from", "to",
        "of", "about", "into", "through", "during", "between",
        "it", "its", "we", "our", "they", "their",
    })

    def accumulate(self, concepts: List[Dict[str, Any]],
                   registries: Dict[str, Any],
                   global_registry: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Accumulate evidence for each entity by aggregating over its mentions.

        This replaces the old token-overlap approach with exact entity_id grouping.
        Each concept at this stage is an entity dict containing a "mentions" list
        populated by DuplicateResolver.

        Args:
            concepts: List of entity dicts, each with a "mentions" list.
            registries: Document-level registries (for abbreviation/section signals).
            global_registry: Corpus-wide registry (for document frequencies).

        Returns:
            The same concepts list, with evidence attached to each entity.
        """
        if global_registry is None:
            global_registry = {}

        # Build supplementary indexes for signals not captured in mentions
        abbrev_set = self._build_abbreviation_set(registries)
        section_index = self._build_section_index(registries)
        link_index = self._build_link_index(registries)
        global_doc_freq = global_registry.get("document_frequencies", {})

        for entity in concepts:
            mentions = entity.get("mentions", [])
            name = entity.get("canonical_name", entity.get("surface_form", ""))
            aliases = set(entity.get("aliases", []))
            all_names = aliases | {name}

            evidence = {}

            # === 1. Mention count — exact count from entity's mentions list ===
            # OLD: Counted via token-overlap matching against concept_normalization
            # NEW: Direct len() on the mentions list (no string matching)
            evidence["mention_count"] = len(mentions) if mentions else entity.get("mention_count", 1)

            # === 2. Definition count — sum boolean flags from mentions ===
            # OLD: Token-overlap matched against definition_extraction registry
            # NEW: Exact aggregation over is_definition_context flags
            definition_count = sum(
                1 for m in mentions if m.get("is_definition_context", False)
            )
            evidence["definition"] = 1.0 if definition_count > 0 else 0.0
            entity["definition_count"] = definition_count

            # === 3. Claim count — sum boolean flags from mentions ===
            # OLD: Token-overlap matched against scientific_claims linked_concepts
            # NEW: Exact aggregation over is_claim_context flags
            claim_count = sum(
                1 for m in mentions if m.get("is_claim_context", False)
            )
            evidence["claim_count"] = claim_count
            entity["claim_count"] = claim_count

            # === 4. Document frequency — count unique doc_ids ===
            # OLD: Fuzzy token-signature matching against global_doc_freq
            # NEW: Exact count of unique doc_ids in the mentions list
            unique_docs = set()
            for m in mentions:
                doc_id = m.get("doc_id", "")
                if doc_id:
                    unique_docs.add(doc_id)
            doc_frequency = len(unique_docs)

            # Also check global registry for cross-document frequency
            # (mentions from other documents not in this entity's list)
            content_tokens = frozenset(
                w for w in name.lower().replace('-', ' ').split()
                if w not in self._STOPWORDS and len(w) > 1
            )
            if content_tokens:
                sig = frozenset(sorted(content_tokens))
                global_freq = global_doc_freq.get(sig, 0)
                doc_frequency = max(doc_frequency, global_freq)

            evidence["document_frequency"] = doc_frequency
            entity["doc_frequency"] = doc_frequency

            # === 5. Abbreviation confirmed ===
            has_abbrev = any(
                n.upper() in abbrev_set for n in all_names
            ) or any(
                m.get("is_abbreviation_expansion", False) for m in mentions
            )
            evidence["has_abbreviation"] = 1.0 if has_abbrev else 0.0

            # === 6. Section importance (title/abstract occurrence) ===
            in_title, in_abstract = False, False
            for n in all_names:
                n_lower = n.lower().strip()
                if n_lower in section_index:
                    if section_index[n_lower].get("title"):
                        in_title = True
                    if section_index[n_lower].get("abstract"):
                        in_abstract = True
            evidence["in_title"] = in_title
            evidence["in_abstract"] = in_abstract

            # === 7. Artifact links (equations, figures, tables, citations) ===
            eq_links, fig_links, tab_links, cit_links, total_links = 0, 0, 0, 0, 0
            # Check node_ids from all mentions for artifact linkage
            all_node_ids = set()
            for m in mentions:
                for nid in m.get("node_ids", []):
                    all_node_ids.add(nid)
            for nid in all_node_ids:
                if nid in link_index:
                    links = link_index[nid]
                    eq_links = max(eq_links, links.get("Equation", 0))
                    fig_links = max(fig_links, links.get("Figure", 0))
                    tab_links = max(tab_links, links.get("Table", 0))
                    cit_links = max(cit_links, links.get("Citation", 0))
                    total_links = max(total_links, links.get("total", 0))

            evidence["equation_links"] = eq_links
            evidence["figure_links"] = fig_links
            evidence["table_links"] = tab_links
            evidence["citation_links"] = cit_links
            evidence["total_links"] = total_links

            # === 8. Vocabulary density ===
            words = name.split()
            if words:
                stop_count = sum(1 for w in words if w.lower() in self._STOPWORDS)
                evidence["vocab_density"] = 1.0 - (stop_count / len(words))
            else:
                evidence["vocab_density"] = 0.0

            entity["_evidence"] = evidence

        return concepts

    def _build_abbreviation_set(self, registries: Dict[str, Any]) -> set:
        """Build set of known abbreviations (UPPER)."""
        abbrevs = set()
        for doc_records in registries.get("abbreviation_resolution", {}).values():
            if isinstance(doc_records, list):
                for rec in doc_records:
                    abbr = rec.get("abbreviation", "").strip().upper()
                    if abbr and not abbr.isdigit():
                        abbrevs.add(abbr)
        return abbrevs

    def _build_link_index(self, registries: Dict[str, Any]) -> Dict[str, Dict]:
        """Build node_id → {type: count, total: N}."""
        index = {}
        for doc_records in registries.get("cross_artifact_links", {}).values():
            if isinstance(doc_records, list):
                for rec in doc_records:
                    for edge in rec.get("edges", []):
                        src = edge.get("source_node_id", "")
                        tgt = edge.get("target_node_id", "")
                        src_type = edge.get("source_type", "")
                        tgt_type = edge.get("target_type", "")
                        for node_id, linked_type in [(src, tgt_type), (tgt, src_type)]:
                            if not node_id:
                                continue
                            if node_id not in index:
                                index[node_id] = {"total": 0}
                            index[node_id]["total"] += 1
                            index[node_id][linked_type] = index[node_id].get(linked_type, 0) + 1
        return index

    def _build_section_index(self, registries: Dict[str, Any]) -> Dict[str, Dict]:
        """Build concept_name → {title: bool, abstract: bool}."""
        index = {}
        section_ns = registries.get("section_enricher", {})
        title_nodes, abstract_nodes = set(), set()
        for doc_records in section_ns.values():
            if isinstance(doc_records, list):
                for rec in doc_records:
                    sec = rec.get("section_title", "").lower()
                    nid = rec.get("source_node_id", "")
                    if "title" in sec or not sec:
                        title_nodes.add(nid)
                    if "abstract" in sec:
                        abstract_nodes.add(nid)
        cn_ns = registries.get("concept_normalization", {})
        for node_id, records in cn_ns.items():
            if isinstance(records, list):
                for rec in records:
                    name = rec.get("canonical_name", "").lower().strip()
                    if name:
                        if name not in index:
                            index[name] = {"title": False, "abstract": False}
                        if node_id in title_nodes:
                            index[name]["title"] = True
                        if node_id in abstract_nodes:
                            index[name]["abstract"] = True
        return index
