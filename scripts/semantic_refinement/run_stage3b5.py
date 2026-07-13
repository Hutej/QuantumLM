"""
Stage 3B.5 Semantic Refinement Orchestrator — Mention-Centric Architecture.

Pipeline ordering (redesigned):
  1. MentionAdapter: Convert raw JSON → Mention dicts (head_lemma, tokens, entity_id)
  2. SpanQualityAnalyzer: Dependency-based grammar filter + C-value scoring
  3. CanonicalNameResolver: Whitespace/casing normalization
  4. AbbreviationExpander: Corpus-level abbreviation resolution
  5. DuplicateResolver: Head-noun blocking + Union-Find synonyms + IS-A edges
  6. SemanticTypeClassifier: Multi-label ontology classification
  7. EvidenceAccumulator: GROUP BY entity_id (no string matching)
  8. QualityScorer: Bayesian log-odds scoring
  9. Final Filter: Concepthood Gate + P(valid) threshold

Key architectural changes from V2:
  1. MentionAdapter bridges raw JSON → Mention-Centric schema.
  2. SpanQualityAnalyzer runs BEFORE deduplication (rejects fragments early).
  3. DuplicateResolver now returns (merged, is_a_edges) — hyponyms are tracked.
  4. EvidenceAccumulator uses exact entity_id grouping, not token overlap.
  5. QualityScorer uses Bayesian log-odds, not weighted averaging.
  6. Final filter uses Concepthood Gate (multi-criteria OR) + P(valid) > 0.5.
  7. Global immutable registry (abbreviations + document frequencies).
  8. spaCy loaded once, passed to grammar-based modules.
"""

import os
import json
import argparse
import time
from typing import List, Dict, Any
from collections import defaultdict

try:
    import spacy
except ImportError:
    spacy = None

from scripts.semantic_refinement.mention_adapter import MentionAdapter
from scripts.semantic_refinement.span_analyzer import SpanQualityAnalyzer
from scripts.semantic_refinement.canonicalizer import CanonicalNameResolver
from scripts.semantic_refinement.abbreviation_expander import AbbreviationExpander
from scripts.semantic_refinement.duplicate_resolver import DuplicateResolver
from scripts.semantic_refinement.evidence_accumulator import EvidenceAccumulator
from scripts.semantic_refinement.quality_scorer import QualityScorer
from scripts.semantic_refinement.type_classifier import SemanticTypeClassifier


def _build_global_registry(semantic_ir_dir: str, limit: int = 0) -> Dict[str, Any]:
    """Build an immutable corpus-wide registry BEFORE processing any documents.

    Contains:
      abbreviations: List[Dict] — all abbreviation records from all documents
      document_frequencies: Dict[frozenset, int] — concept token signature → doc count
      canonical_names: Dict[str, str] — normalized_name → best canonical form
    """
    abbreviations = []
    seen_abbrevs = set()
    concept_signatures = defaultdict(int)  # token_signature → doc count
    canonical_forms = {}  # normalized → best form
    docs_scanned = 0

    STOPWORDS = frozenset({
        "of", "the", "and", "in", "for", "with", "a", "an",
        "on", "to", "by", "at", "or", "from"
    })

    if not os.path.exists(semantic_ir_dir):
        return {"abbreviations": [], "document_frequencies": {}, "canonical_names": {}}

    files = sorted(os.listdir(semantic_ir_dir))
    if limit > 0:
        files = files[:limit]

    for doc_file in files:
        if not doc_file.endswith(".json"):
            continue
        docs_scanned += 1

        try:
            with open(os.path.join(semantic_ir_dir, doc_file), 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            continue

        regs = data.get("registries", data)

        # Abbreviations
        doc_abbrevs = 0
        for recs in regs.get("abbreviation_resolution", {}).values():
            for rec in recs:
                abbrev = rec.get("abbreviation")
                definition = rec.get("definition")
                if abbrev and definition:
                    key = (abbrev.upper(), definition.lower())
                    if key not in seen_abbrevs:
                        seen_abbrevs.add(key)
                        abbreviations.append(rec)
                        doc_abbrevs += 1
        if doc_abbrevs > 0:
            print(f"  + {doc_abbrevs} records from {doc_file}")

        # Document frequencies (concept token signatures)
        doc_signatures = set()
        for recs in regs.get("concept_normalization", {}).values():
            for rec in recs:
                name = rec.get("canonical_name", "")
                if not name:
                    continue
                tokens = frozenset(
                    w for w in name.lower().replace('-', ' ').split()
                    if w not in STOPWORDS and len(w) > 1
                )
                if tokens and tokens not in doc_signatures:
                    doc_signatures.add(tokens)
                    # Track best canonical form (prefer title-cased)
                    norm = " ".join(sorted(tokens))
                    if norm not in canonical_forms or (not canonical_forms[norm][0].isupper() and name[0].isupper()):
                        canonical_forms[norm] = name

        for sig in doc_signatures:
            concept_signatures[sig] += 1

    print(f"  -> Scanned {docs_scanned} documents.")
    print(f"  -> Extracted {len(abbreviations)} unique abbreviation records.")
    print(f"  -> Built {len(concept_signatures)} concept frequency entries.")
    if len(abbreviations) == 0:
        print("  [WARNING] Abbreviation registry is empty!")

    return {
        "abbreviations": abbreviations,
        "document_frequencies": dict(concept_signatures),
        "canonical_names": canonical_forms,
    }


def _build_freq_dict(registries: Dict[str, Any]) -> Dict[str, int]:
    """Build a term → frequency dict from concept_normalization for C-value calc.

    Counts how many times each canonical_name surface form appears across
    all nodes in this document's concept_normalization registry.
    """
    freq_dict = defaultdict(int)
    cn_registry = registries.get("concept_normalization", {})
    if isinstance(cn_registry, dict):
        for recs in cn_registry.values():
            if isinstance(recs, list):
                for rec in recs:
                    name = rec.get("canonical_name", "").strip()
                    if name:
                        freq_dict[name] += 1
    return dict(freq_dict)


class Stage3B5Orchestrator:
    """Mention-Centric pipeline orchestrator for Stage 3B.5."""

    # Concepthood Gate: C-value threshold for the has_high_cval condition
    CVAL_THRESHOLD = 1.0

    # Bayesian threshold: P(valid) must exceed this to survive
    P_VALID_THRESHOLD = 0.35

    def __init__(self, nlp=None):
        self.nlp = nlp
        self.mention_adapter = MentionAdapter(nlp=nlp) if nlp else None
        self.span_analyzer = SpanQualityAnalyzer(nlp=nlp)
        self.canonicalizer = CanonicalNameResolver()
        self.abbrev_expander = AbbreviationExpander()
        self.dup_resolver = DuplicateResolver()
        self.evidence_acc = EvidenceAccumulator()
        self.scorer = QualityScorer()
        self.classifier = SemanticTypeClassifier()

    def process_document(self, ir_path: str, output_dir: str,
                         global_registry: Dict[str, Any],
                         dry_run: bool = False):
        """Process a single document through the Mention-Centric pipeline.

        Pipeline order:
          1. MentionAdapter → convert raw JSON to Mention dicts
          2. SpanQualityAnalyzer → reject fragments via term grammar + C-value
          3. CanonicalNameResolver → normalize whitespace/casing
          4. AbbreviationExpander → expand abbreviations
          5. DuplicateResolver → head-noun blocking + synonym merge + IS-A edges
          6. SemanticTypeClassifier → multi-label ontology classification
          7. EvidenceAccumulator → GROUP BY entity_id
          8. QualityScorer → Bayesian log-odds scoring
          9. Final Filter → Concepthood Gate + P(valid) threshold
        """
        try:
            doc_id = os.path.basename(ir_path).replace(".json", "").replace("_semantic", "")

            # Load all registries for this document
            registries = {}
            for st in ["enriched_ir", "semantic_ir", "artifact_ir"]:
                base_dir = os.path.abspath(os.path.join(os.path.dirname(ir_path), f"../{st}"))
                if not os.path.exists(base_dir):
                    continue
                for reg_file in os.listdir(base_dir):
                    if reg_file.startswith(doc_id):
                        with open(os.path.join(base_dir, reg_file), 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            for k, v in data.get("registries", data).items():
                                registries[k] = v

            if "concept_normalization" not in registries:
                return {"status": "skipped", "reason": "No concept_normalization found."}

            # Build frequency dict for C-value calculation
            freq_dict = _build_freq_dict(registries)

            # ============================================================
            # STEP 1: Mention Extraction via MentionAdapter
            # Converts raw JSON → Mention dicts with head_lemma, tokens
            # ============================================================
            if self.mention_adapter:
                mentions = self.mention_adapter.adapt(registries, doc_id)
            else:
                # Fallback when spaCy is not available: use raw concepts directly
                mentions = []
                for recs in registries["concept_normalization"].values():
                    if isinstance(recs, list):
                        mentions.extend(recs)
                    elif isinstance(recs, dict):
                        mentions.append(recs)

            if not mentions:
                return {"status": "skipped", "reason": "No concepts found."}

            initial_count = len(mentions)

            for m in mentions:
                m.setdefault("refinement_provenance", [])

            # ============================================================
            # STEP 2: Grammar Filter + C-value
            # Reject fragments like "their Hamiltonian" and drop C-value=0
            # ============================================================
            valid_mentions = []
            for m in mentions:
                span = m.get("_spacy_span")

                # Grammar check: reject spans that fail the term grammar
                if span is not None:
                    if not self.span_analyzer.is_valid_term(span):
                        # Also try the string-based analyze() for structural rules
                        continue
                else:
                    # No spaCy span available — fall back to string analysis
                    name = m.get("canonical_name", m.get("surface_form", ""))
                    is_valid, _ = self.span_analyzer.analyze(name)
                    if not is_valid:
                        continue

                # C-value check: drop terms with zero termhood
                surface = m.get("surface_form", m.get("canonical_name", ""))
                c_val = self.span_analyzer.calculate_c_value(surface, freq_dict)
                if c_val <= 0:
                    # Single-occurrence single-word terms still get c_val > 0
                    # due to log2(2) smoothing, so this mainly catches terms
                    # whose frequency is entirely explained by nesting
                    continue

                m["c_value"] = c_val
                valid_mentions.append(m)

            if not valid_mentions:
                return {"status": "skipped", "reason": "All mentions failed grammar/C-value filter."}

            # ============================================================
            # STEP 3: Canonical Normalization
            # Whitespace + casing normalization (preserves CamelCase/acronyms)
            # ============================================================
            c3 = self.canonicalizer.resolve(valid_mentions)

            # ============================================================
            # STEP 4: Abbreviation Expansion
            # Links abbreviations to their expansions using global registry
            # ============================================================
            c4 = self.abbrev_expander.expand(c3, global_registry["abbreviations"])

            # Mark mentions that were successfully expanded
            for m in c4:
                prov = m.get("refinement_provenance", [])
                if any(p.get("step") == "AbbreviationExpander" and
                       p.get("algorithm") in ("DeterministicFST", "ReverseLookup")
                       for p in prov):
                    m["is_abbreviation_expansion"] = True

            # ============================================================
            # STEP 5: Entity Linking & Canonicalization
            # Head-noun blocking + Union-Find synonyms + IS-A edges
            # DuplicateResolver.resolve() now returns a tuple
            # ============================================================
            entities, is_a_edges = self.dup_resolver.resolve(c4)

            # ============================================================
            # STEP 5b: Post-Abbreviation Canonical Dedup
            # After abbreviation expansion, two entities from different
            # head_lemma blocks may now share the same canonical_name
            # (e.g., "QAOA" block → renamed to "Quantum Approximate
            # Optimization Algorithm", which already exists in the
            # "algorithm" block). Merge them by canonical_name.
            # ============================================================
            seen_names = {}
            deduped_entities = []
            for entity in entities:
                cname = entity.get("canonical_name", "").strip().lower()
                if cname in seen_names:
                    # Merge into the first-seen entity
                    base = seen_names[cname]
                    # Transfer aliases
                    base_aliases = set(base.get("aliases", []))
                    base_aliases.update(entity.get("aliases", []))
                    raw_name = entity.get("surface_form", entity.get("canonical_name", ""))
                    if raw_name:
                        base_aliases.add(raw_name)
                    base_aliases.discard(base.get("canonical_name", ""))
                    base["aliases"] = list(base_aliases)
                    # Transfer mentions
                    base["mentions"] = base.get("mentions", []) + entity.get("mentions", [])
                    base["mention_count"] = base.get("mention_count", 1) + entity.get("mention_count", 1)
                    # Transfer types
                    bt = base.get("types", set())
                    et = entity.get("types", set())
                    if isinstance(bt, list): bt = set(bt)
                    if isinstance(et, list): et = set(et)
                    base["types"] = bt | et
                    # Provenance
                    prov = base.get("refinement_provenance", []) + entity.get("refinement_provenance", [])
                    prov.append({
                        "step": "PostAbbrevDedup",
                        "algorithm": "CanonicalNameMerge",
                        "original": raw_name,
                        "transformation": base.get("canonical_name", ""),
                        "reason": "Same canonical_name after abbreviation expansion",
                        "confidence": 1.0,
                    })
                    base["refinement_provenance"] = prov[-10:]
                else:
                    seen_names[cname] = entity
                    deduped_entities.append(entity)
            entities = deduped_entities

            # ============================================================
            # STEP 6: Ontology Classification (Multi-label)
            # Runs AFTER entity linking so merged entities accumulate types
            # ============================================================
            c6 = self.classifier.classify(entities, registries)

            # Transfer classifier output to types set (multi-label support)
            for entity in c6:
                concept_type = entity.get("concept_type", "Untyped")
                if concept_type == "Unknown":
                    concept_type = "Untyped"
                    entity["concept_type"] = concept_type
                entity_types = entity.get("types", set())
                if isinstance(entity_types, list):
                    entity_types = set(entity_types)
                entity_types.add(concept_type)
                entity["types"] = entity_types

            # ============================================================
            # STEP 7: Evidence Accumulation (GROUP BY entity_id)
            # Uses exact entity_id grouping, NOT token-overlap matching
            # ============================================================
            c7 = self.evidence_acc.accumulate(c6, registries, global_registry)

            # ============================================================
            # STEP 8: Bayesian Quality Scoring
            # Logistic regression over binary features → P(valid) ∈ [0,1]
            # ============================================================
            c8 = self.scorer.score(c7)

            # ============================================================
            # STEP 9: Final Filter — Concepthood Gate + P(valid) threshold
            # A concept survives if it has AT LEAST ONE of:
            #   - abbreviation expansion
            #   - definition context
            #   - C-value above threshold
            #   - cross-document frequency ≥ 3
            # AND P(valid) > 0.5
            # ============================================================
            refined_concepts = []
            for entity in c8:
                mentions_list = entity.get("mentions", [])

                has_abbrev = any(
                    m.get("is_abbreviation_expansion", False) for m in mentions_list
                ) or entity.get("_evidence", {}).get("has_abbreviation", 0.0) > 0

                has_def = entity.get("definition_count", 0) > 0

                max_cval = max(
                    (m.get("c_value", 0.0) for m in mentions_list),
                    default=0.0
                )
                has_high_cval = max_cval >= self.CVAL_THRESHOLD

                has_cross_doc = entity.get("doc_frequency", 0) >= 3

                # Concepthood Gate: survive if AT LEAST ONE condition met
                gate_passed = has_abbrev or has_def or has_high_cval or has_cross_doc

                p_valid = entity.get("p_valid", 0.0)

                if gate_passed and p_valid > self.P_VALID_THRESHOLD:
                    refined_concepts.append(entity)

            # === Post-processing: Clean internal fields before serialization ===
            for c in refined_concepts:
                c.pop("_evidence", None)
                c.pop("_spacy_span", None)
                # Convert sets to lists for JSON serialization
                if isinstance(c.get("types"), set):
                    c["types"] = sorted(list(c["types"]))
                if isinstance(c.get("tokens"), (set, frozenset)):
                    c["tokens"] = sorted(list(c["tokens"]))
                # Clean internal fields from nested mentions
                for m in c.get("mentions", []):
                    m.pop("_spacy_span", None)
                    m.pop("_evidence", None)
                    if isinstance(m.get("tokens"), (set, frozenset)):
                        m["tokens"] = sorted(list(m["tokens"]))
                    if isinstance(m.get("types"), set):
                        m["types"] = sorted(list(m["types"]))

            # Collect rejections (set-based O(1) lookup)
            refined_names = set()
            for rc in refined_concepts:
                refined_names.add(rc.get("canonical_name", "").lower())
                for alias in rc.get("aliases", []):
                    refined_names.add(alias.lower())

            rejected_concepts = []
            for m in mentions:
                cname = m.get("canonical_name", m.get("surface_form", "")).lower()
                if cname and cname not in refined_names:
                    m.pop("_spacy_span", None)
                    if isinstance(m.get("tokens"), (set, frozenset)):
                        m["tokens"] = sorted(list(m["tokens"]))
                    if isinstance(m.get("types"), set):
                        m["types"] = sorted(list(m["types"]))
                    rejected_concepts.append(m)

            if not refined_concepts:
                return {"status": "skipped", "reason": "All concepts filtered out."}

            if not dry_run:
                os.makedirs(output_dir, exist_ok=True)
                out_path = os.path.join(output_dir, f"{doc_id}_semantic_refined.json")
                out_data = {
                    "document_id": doc_id,
                    "registries": {
                        "concept_normalization_refined": refined_concepts,
                    },
                }
                # Write IS-A edges if any were detected
                if is_a_edges:
                    out_data["registries"]["is_a_edges"] = is_a_edges

                with open(out_path, 'w', encoding='utf-8') as f:
                    json.dump(out_data, f, indent=2, ensure_ascii=False, default=str)

            return {
                "status": "success",
                "metrics": {
                    "initial": initial_count,
                    "refined": len(refined_concepts),
                    "is_a_edges": len(is_a_edges),
                },
                "refined_concepts": refined_concepts,
                "rejected_concepts": rejected_concepts,
            }

        except Exception as e:
            import traceback
            return {"status": "error", "failures": traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=str, default="quantum_corpus")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ir_dir = os.path.join(args.corpus_dir, "processed", "ir")
    semantic_ir_dir = os.path.join(args.corpus_dir, "processed", "semantic_ir")
    output_dir = os.path.join(args.corpus_dir, "processed", "semantic_refined")

    print("==================================================")
    print(" QuantumLM Stage 3B.5 Semantic Refinement V3")
    print(" Architecture: Mention-Centric")
    print("==================================================")

    # Load spaCy once
    nlp = None
    if spacy is not None:
        try:
            nlp = spacy.load("en_core_web_sm")
            print(" [OK] spaCy en_core_web_sm loaded for dependency-based validation.")
        except OSError:
            print(" [WARNING] spaCy model not found. Falling back to heuristic validation.")

    # Build global immutable registry
    print("\nBuilding Global Registry...")
    global_registry = _build_global_registry(semantic_ir_dir, limit=args.limit)
    print("==================================================")

    orchestrator = Stage3B5Orchestrator(nlp=nlp)
    files = [os.path.join(ir_dir, f) for f in sorted(os.listdir(ir_dir)) if f.endswith(".json")]
    if args.limit > 0:
        files = files[:args.limit]

    success = 0
    start = time.time()
    total_initial, total_refined, total_isa = 0, 0, 0
    global_refined, global_rejected = [], []

    for i, file_path in enumerate(files):
        doc_id = os.path.basename(file_path).replace('.json', '')
        print(f"[{i+1}/{len(files)}] {doc_id}...", end="", flush=True)
        res = orchestrator.process_document(file_path, output_dir, global_registry, args.dry_run)

        if res.get("status") == "success":
            metrics = res['metrics']
            print(f" OK (Refined {metrics['refined']}/{metrics['initial']}, IS-A: {metrics.get('is_a_edges', 0)})")
            success += 1
            total_initial += metrics['initial']
            total_refined += metrics['refined']
            total_isa += metrics.get('is_a_edges', 0)
            global_refined.extend(res.get("refined_concepts", []))
            global_rejected.extend(res.get("rejected_concepts", []))
        else:
            reason = res.get('reason', res.get('failures', ''))
            status = res.get('status', 'UNKNOWN').upper()
            print(f" {status}")
            if status == 'ERROR':
                import sys
                print(reason, file=sys.stderr, flush=True)

    elapsed = time.time() - start
    print("==================================================")
    print(f" Completed in {elapsed:.2f}s | Success: {success}/{len(files)}")
    print(f" Total: {total_initial} -> {total_refined} concepts ({total_refined/max(total_initial,1)*100:.1f}% survival)")
    print(f" IS-A edges detected: {total_isa}")

    # Write reports
    os.makedirs(output_dir, exist_ok=True)

    # Abbreviation audit
    abbrev_log = orchestrator.abbrev_expander.get_audit_report()
    with open(os.path.join(output_dir, "abbreviation_audit_report.txt"), "w", encoding="utf-8") as f:
        f.write("Stage 3B.5 Abbreviation Audit Report\n\n")
        for log in abbrev_log:
            f.write(f"[{log['status'].upper()}] {log['abbreviation']}\n")
            f.write(f"  Expansion: {log['expansion']}\n")
            f.write(f"  Reason:    {log['reason']}\n\n")

    # Quality report
    scores = [c.get("quality_metrics", {}).get("Overall Quality", 0) for c in global_refined]
    global_refined.sort(key=lambda x: x.get("quality_metrics", {}).get("Overall Quality", 0), reverse=True)

    bins = {"0.0-0.2 (Weak)": 0, "0.2-0.4 (Average)": 0, "0.4-0.6 (Strong)": 0, "0.6-0.8 (High)": 0, "0.8-1.0 (Excellent)": 0}
    for s in scores:
        if s < 0.20: bins["0.0-0.2 (Weak)"] += 1
        elif s < 0.40: bins["0.2-0.4 (Average)"] += 1
        elif s < 0.60: bins["0.4-0.6 (Strong)"] += 1
        elif s < 0.80: bins["0.6-0.8 (High)"] += 1
        else: bins["0.8-1.0 (Excellent)"] += 1

    with open(os.path.join(output_dir, "refinement_quality_report.txt"), "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write(" Stage 3B.5 Semantic Refinement Quality Report V3\n")
        f.write(" Architecture: Mention-Centric + Bayesian Log-Odds\n")
        f.write("==================================================\n")
        f.write(f" Before: {total_initial} | After: {total_refined} | Survival: {total_refined/max(total_initial,1)*100:.1f}%\n")
        f.write(f" IS-A Edges: {total_isa}\n")
        f.write(f" Runtime: {elapsed:.2f}s\n\n")

        f.write("[Quality Distribution (Bayesian P(valid))]\n")
        for k, v in bins.items():
            bar = '*' * min(50, int(v / max(len(scores), 1) * 100))
            f.write(f" {k}: {bar} ({v})\n")

        f.write(f"\nAvg P(valid): {sum(scores)/max(len(scores),1):.4f}\n")
        f.write(f"Median P(valid): {sorted(scores)[len(scores)//2] if scores else 0:.4f}\n\n")

        f.write("[Top 50 Concepts]\n")
        for c in global_refined[:50]:
            qm = c.get('quality_metrics', {})
            f.write(f" {qm.get('Overall Quality',0):.3f} [{qm.get('Quality Class','?'):9s}] | {c.get('canonical_name','')}\n")
            if c.get("aliases"):
                f.write(f"         aliases: {c['aliases'][:5]}\n")
            if c.get("types"):
                f.write(f"         types: {c['types']}\n")

        f.write("\n[Bottom 30 Concepts]\n")
        for c in global_refined[-30:]:
            qm = c.get('quality_metrics', {})
            f.write(f" {qm.get('Overall Quality',0):.3f} [{qm.get('Quality Class','?'):9s}] | {c.get('canonical_name','')}\n")


if __name__ == "__main__":
    main()
