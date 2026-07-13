"""
Duplicate Resolver for Stage 3B.5 — Mention-Centric Architecture.

Core algorithm: Head-Noun Blocking + Union-Find Synonym Clustering +
Hyponymy (IS-A) Edge Detection.

Critical change from V1:
  The old algorithm merged concepts if their token sets differed by at most
  1 token. This CONFLATED HYPONYMS (subtypes) WITH SYNONYMS (duplicates).
  Example: "Hamiltonian" was absorbed into "system Hamiltonian" because
  {hamiltonian} ⊂ {system, hamiltonian} (1 token difference).

New algorithm:
  1. BLOCKING: Group mentions by head_lemma. Only compare within blocks.
     This prevents "Bell state" from ever being compared to "Hamiltonian".

  2. SYNONYM detection (→ MERGE via Union-Find):
     - Normalized surface forms match exactly, OR
     - An abbreviation link connects the two mentions.

  3. HYPONYM detection (→ IS-A edge, NO merge):
     - head_lemma matches AND one mention's token set is a STRICT SUBSET
       of the other's. The shorter one is the parent (more general concept).
     - Example: tokens("Hamiltonian") < tokens("system Hamiltonian")
       → IS-A edge: "system Hamiltonian" IS-A "Hamiltonian". NOT merged.

  4. CANONICAL LABEL: For a merged synonym cluster, pick the shortest
     mention that is a bare head (no modifiers, len(tokens)==1). If none,
     use the most frequent surface form.

Complexity: O(N × B̄²) where B̄ = average block size (typically small).
"""

import re
import uuid
from typing import Dict, Any, List, Tuple
from collections import defaultdict, Counter
from functools import lru_cache


class DuplicateResolver:
    """Head-noun blocking duplicate resolution with hyponymy detection."""

    _STOPWORDS = frozenset({
        "of", "the", "and", "in", "for", "with", "a", "an",
        "on", "to", "by", "at", "or", "from"
    })

    # --- Union-Find ---
    def _uf_find(self, parent, i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]  # Path compression
            i = parent[i]
        return i

    def _uf_union(self, parent, rank, i, j):
        ri, rj = self._uf_find(parent, i), self._uf_find(parent, j)
        if ri == rj:
            return
        if rank[ri] < rank[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        if rank[ri] == rank[rj]:
            rank[ri] += 1

    # --- Normalization (preserved for backward compatibility) ---
    @staticmethod
    @lru_cache(maxsize=8192)
    def _normalize(text: str) -> str:
        """Normalize surface form for synonym comparison."""
        t = " ".join(text.lower().split())
        t = t.replace('-', ' ')
        t = re.sub(r"'s\b", "", t)
        t = " ".join(t.split())
        # Simple plural normalization
        if t.endswith('ies') and len(t) > 4:
            t = t[:-3] + 'y'
        elif t.endswith('ses') or t.endswith('xes') or t.endswith('zes'):
            t = t[:-2]
        elif t.endswith('ches') or t.endswith('shes'):
            t = t[:-2]
        elif t.endswith('es') and not t.endswith('ss') and len(t) > 3:
            t = t[:-2]
        elif t.endswith('s') and not t.endswith('ss') and not t.endswith('us') and len(t) > 3:
            t = t[:-1]
        return t

    @staticmethod
    def _content_tokens(text: str) -> frozenset:
        """Extract content tokens (stopwords removed, len > 1)."""
        return frozenset(
            w for w in text.lower().replace('-', ' ').split()
            if w not in DuplicateResolver._STOPWORDS and len(w) > 1
        )

    # Mention-level fields to extract into lightweight copies.
    # This avoids circular references when the entity dict is serialized.
    _MENTION_FIELDS = (
        "mention_id", "doc_id", "surface_form", "head_lemma", "tokens",
        "is_definition_context", "is_claim_context", "is_abbreviation_expansion",
        "c_value", "node_ids", "entity_id", "canonical_name", "types",
    )

    def _to_mention_record(self, concept: Dict) -> Dict:
        """Extract a lightweight mention dict from a concept, breaking circular refs."""
        return {k: concept[k] for k in self._MENTION_FIELDS if k in concept}

    def _merge_into(self, base: Dict, target: Dict, reason: str):
        """Merge target concept into base concept, preserving provenance."""
        raw_target = target.get("canonical_name", target.get("surface_form", ""))
        existing = set(base.get("aliases", []))
        existing.update(target.get("aliases", []))
        existing.add(raw_target)
        base_name = base.get("canonical_name", base.get("surface_form", ""))
        existing.discard(base_name)
        base["aliases"] = list(existing)

        # Merge mention counts
        base["mention_count"] = base.get("mention_count", 1) + target.get("mention_count", 1)

        # Merge mention-centric fields — use COPIES, never self-references.
        # The old code did base["mentions"] = [base] which caused circular refs.
        base_mentions = list(base.get("mentions", []))
        target_mentions = target.get("mentions", [self._to_mention_record(target)])
        base["mentions"] = base_mentions + target_mentions

        # Merge types (multi-label)
        base_types = base.get("types", set())
        target_types = target.get("types", set())
        if isinstance(base_types, list):
            base_types = set(base_types)
        if isinstance(target_types, list):
            target_types = set(target_types)
        base["types"] = base_types | target_types

        prov = base.get("refinement_provenance", []) + target.get("refinement_provenance", [])
        prov.append({
            "step": "DuplicateResolver",
            "algorithm": "HeadNounBlocking",
            "original": raw_target,
            "transformation": base_name,
            "reason": reason,
            "confidence": 1.0,
        })
        base["refinement_provenance"] = prov[-10:]

    def resolve(self, concepts: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Resolve duplicates using head-noun blocking and detect hyponymy.

        Args:
            concepts: List of Mention dictionaries from MentionAdapter.
                      Each must have: head_lemma, tokens (set), surface_form
                      or canonical_name.

        Returns:
            Tuple of (merged_concepts, is_a_edges).
            - merged_concepts: Deduplicated list with canonical labels.
            - is_a_edges: List of {"child": ..., "parent": ..., "type": "hyponym"} dicts.
        """
        if not concepts:
            return [], []

        # Ensure every concept has an entity_id
        for c in concepts:
            if "entity_id" not in c:
                c["entity_id"] = str(uuid.uuid4())

        # === Pass 1: Head-Noun Blocking ===
        # Group mentions by head_lemma so we only compare within blocks.
        # This prevents "Bell state" from being compared to "Hamiltonian".
        blocks = defaultdict(list)
        for c in concepts:
            head_lemma = c.get("head_lemma", "")
            if not head_lemma:
                # Fallback: use the surface form's last word as a rough head
                sf = c.get("surface_form", c.get("canonical_name", ""))
                head_lemma = sf.lower().split()[-1] if sf else "unknown"
            blocks[head_lemma].append(c)

        merged_concepts = []
        all_is_a_edges = []

        for head_lemma, block_concepts in blocks.items():
            block_merged, block_edges = self._resolve_block(block_concepts)
            merged_concepts.extend(block_merged)
            all_is_a_edges.extend(block_edges)

        return merged_concepts, all_is_a_edges

    def _resolve_block(self, block_concepts: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Resolve duplicates within a single head-lemma block."""
        if len(block_concepts) <= 1:
            # Single concept in block — initialize its mentions list
            if block_concepts:
                c = block_concepts[0]
                if "mentions" not in c:
                    c["mentions"] = [self._to_mention_record(c)]
            return block_concepts, []

        n = len(block_concepts)
        is_a_edges = []

        # Build token sets for each concept
        concept_tokens = []
        for c in block_concepts:
            tokens = c.get("tokens", set())
            if isinstance(tokens, set):
                tokens = frozenset(tokens)
            elif isinstance(tokens, list):
                tokens = frozenset(tokens)
            else:
                # Fallback: build from surface form
                sf = c.get("surface_form", c.get("canonical_name", ""))
                tokens = self._content_tokens(sf)
            concept_tokens.append(tokens)

        # Union-Find for synonym merging
        parent = list(range(n))
        rank = [0] * n

        # === Pairwise Decision Logic ===
        for i in range(n):
            for j in range(i + 1, n):
                cA = block_concepts[i]
                cB = block_concepts[j]

                sf_A = self._normalize(
                    cA.get("surface_form", cA.get("canonical_name", ""))
                )
                sf_B = self._normalize(
                    cB.get("surface_form", cB.get("canonical_name", ""))
                )

                tok_A = concept_tokens[i]
                tok_B = concept_tokens[j]

                is_abbrev_A = cA.get("is_abbreviation_expansion", False)
                is_abbrev_B = cB.get("is_abbreviation_expansion", False)

                # Check if they share an abbreviation alias
                aliases_A = set(a.upper() for a in cA.get("aliases", []))
                aliases_B = set(a.upper() for a in cB.get("aliases", []))
                shared_abbrev = bool(aliases_A & aliases_B)

                # SYNONYM: Merge if normalized forms match or abbreviation links them
                if sf_A == sf_B or shared_abbrev:
                    self._uf_union(parent, rank, i, j)

                # HYPONYM: Strict subset → IS-A relationship, do NOT merge
                # This is the CRITICAL fix: the old algorithm merged these!
                elif tok_A and tok_B:
                    if tok_A < tok_B:
                        # A's tokens are a strict subset of B's tokens
                        # A is the parent (more general), B is the child (more specific)
                        is_a_edges.append({
                            "parent": cA.get("entity_id", ""),
                            "child": cB.get("entity_id", ""),
                            "parent_name": cA.get("surface_form", cA.get("canonical_name", "")),
                            "child_name": cB.get("surface_form", cB.get("canonical_name", "")),
                            "type": "hyponym",
                        })
                    elif tok_B < tok_A:
                        is_a_edges.append({
                            "parent": cB.get("entity_id", ""),
                            "child": cA.get("entity_id", ""),
                            "parent_name": cB.get("surface_form", cB.get("canonical_name", "")),
                            "child_name": cA.get("surface_form", cA.get("canonical_name", "")),
                            "type": "hyponym",
                        })

        # === Group by Union-Find roots ===
        families = defaultdict(list)
        for i in range(n):
            root = self._uf_find(parent, i)
            families[root].append(i)

        merged = []
        for root_idx, members in families.items():
            if len(members) == 1:
                c = block_concepts[members[0]]
                if "mentions" not in c:
                    c["mentions"] = [self._to_mention_record(c)]
                merged.append(c)
                continue

            # === Canonical Label Selection ===
            # Pick the shortest mention that is a bare head (no modifiers)
            bare_heads = [
                i for i in members
                if len(concept_tokens[i]) == 1
            ]
            if bare_heads:
                # Among bare heads, pick the shortest surface form
                best_idx = min(bare_heads, key=lambda i: len(
                    block_concepts[i].get("surface_form",
                    block_concepts[i].get("canonical_name", ""))
                ))
            else:
                # No bare head: pick the most frequent surface form
                surface_counts = Counter()
                for i in members:
                    sf = block_concepts[i].get("surface_form",
                         block_concepts[i].get("canonical_name", ""))
                    surface_counts[sf] += 1
                most_common_sf = surface_counts.most_common(1)[0][0]
                best_idx = next(
                    i for i in members
                    if block_concepts[i].get("surface_form",
                       block_concepts[i].get("canonical_name", "")) == most_common_sf
                )

            base = block_concepts[best_idx]
            if "mentions" not in base:
                base["mentions"] = [self._to_mention_record(base)]

            for i in members:
                if i == best_idx:
                    continue
                self._merge_into(base, block_concepts[i],
                                 "Head-noun blocking synonym merge")

            # Assign unified entity_id across all mentions
            entity_id = base.get("entity_id", str(uuid.uuid4()))
            base["entity_id"] = entity_id
            for m in base.get("mentions", []):
                m["entity_id"] = entity_id

            # Set canonical label
            base["canonical_name"] = base.get("surface_form",
                                               base.get("canonical_name", ""))

            merged.append(base)

        return merged, is_a_edges
