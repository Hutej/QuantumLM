"""
Stage 3C Diagnostic Explorer
=============================
Inspects the semantic quality of Stage 3C enrichment output.
Shows what the math, table, and figure enrichers actually understood.

Usage:
  python diagnose_stage3c.py                    # Auto-pick first file, show 1 of each
  python diagnose_stage3c.py --stats            # Aggregate stats across all artifact_ir files
  python diagnose_stage3c.py --search "CNOT"    # Search across all enrichers for a term
  python diagnose_stage3c.py --doc <doc_id>     # Inspect a specific document
  python diagnose_stage3c.py --all              # Show ALL equations, tables, figures for first doc
"""

import os
import sys
import json
import argparse
import glob
from collections import Counter

ARTIFACT_DIR = os.path.join("quantum_corpus", "processed", "artifact_ir")
SEPARATOR = "=" * 60
THIN_SEP = "-" * 60


def load_artifact(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_files(doc_id=None):
    """Return list of artifact_ir JSON paths."""
    if doc_id:
        p = os.path.join(ARTIFACT_DIR, f"{doc_id}_artifact.json")
        return [p] if os.path.exists(p) else []
    return sorted(glob.glob(os.path.join(ARTIFACT_DIR, "*.json")))


# ─── Printers ────────────────────────────────────────────────

def print_equation(node_id, rec, idx=1):
    print(f"\n  📐 Equation #{idx}  (node: {node_id})")
    print(f"  {'Equation Type:':<22} {rec.get('equation_type', 'N/A')}")
    print(f"  {'Confidence:':<22} {rec.get('confidence', 'N/A')}")
    print(f"  {'Canonical Expression:':<22} {rec.get('canonical_expression', 'N/A')[:80]}")
    print(f"  {'Symbols:':<22} {rec.get('symbols', [])}")
    print(f"  {'Variable Metadata:':<22} {list(rec.get('variable_metadata', {}).keys()) or 'None'}")
    print(f"  {'Parser Status:':<22} {rec.get('parser_status', 'N/A')}")
    print(f"  {'Parser Confidence:':<22} {rec.get('parser_confidence', 'N/A')}")
    print(f"  {'AST Available:':<22} {rec.get('ast_available', False)}")
    deps = rec.get("dependency_ids", [])
    print(f"  {'Dependency IDs:':<22} {deps if deps else 'None'}")


def print_table(node_id, rec, idx=1):
    print(f"\n  📊 Table #{idx}  (node: {node_id})")
    print(f"  {'Table Type:':<22} {rec.get('table_type', 'N/A')}")
    print(f"  {'Semantic Role:':<22} {rec.get('semantic_role', 'N/A')}")
    print(f"  {'Confidence:':<22} {rec.get('confidence', 'N/A')}")
    print(f"  {'Parameters:':<22} {rec.get('detected_parameters', []) or 'None'}")
    print(f"  {'Metrics:':<22} {rec.get('detected_metrics', []) or 'None'}")
    print(f"  {'Units:':<22} {rec.get('detected_units', []) or 'None'}")
    rels = rec.get("detected_relationships", [])
    if rels:
        print(f"  {'Relationships:':<22}")
        for r in rels[:5]:
            print(f"    {r.get('source', '?')} --[{r.get('relation', '?')}]--> {r.get('target', '?')}")
    else:
        print(f"  {'Relationships:':<22} None")
    linked_c = rec.get("linked_concepts", [])
    linked_cl = rec.get("linked_claims", [])
    if linked_c:
        print(f"  {'Linked Concepts:':<22} {linked_c[:5]}")
    if linked_cl:
        print(f"  {'Linked Claims:':<22} {linked_cl[:3]}")


def print_figure(node_id, rec, idx=1):
    print(f"\n  🖼️  Figure #{idx}  (node: {node_id})")
    print(f"  {'Figure Type:':<22} {rec.get('figure_type', 'N/A')}")
    print(f"  {'Scientific Role:':<22} {rec.get('scientific_role', 'N/A')}")
    print(f"  {'Confidence:':<22} {rec.get('confidence', 'N/A')}")
    caption = rec.get("caption") or ""
    print(f"  {'Caption:':<22} {caption[:100]}{'...' if len(caption) > 100 else ''}")
    print(f"  {'Linked Equations:':<22} {rec.get('linked_equations', []) or 'None'}")
    print(f"  {'Recovered Equations:':<22} {rec.get('recovered_equations', []) or 'None'}")
    print(f"  {'Referenced Tables:':<22} {rec.get('referenced_tables', []) or 'None'}")
    linked_c = rec.get("linked_concepts", [])
    if linked_c:
        print(f"  {'Linked Concepts:':<22} {linked_c[:5]}")
    reasoning = rec.get("reasoning", [])
    if reasoning:
        print(f"  {'Reasoning:':<22}")
        for r in reasoning:
            print(f"    → {r}")
    summary = rec.get("surrounding_summary", "")
    if summary:
        print(f"  {'Context Summary:':<22} {summary[:120]}{'...' if len(summary) > 120 else ''}")


# ─── Commands ────────────────────────────────────────────────

def cmd_inspect(doc_id=None, show_all=False):
    """Default: show 1 equation, 1 table, 1 figure from a single document."""
    files = find_files(doc_id)
    if not files:
        print(f"No artifact_ir files found{' for ' + doc_id if doc_id else ''}.")
        return

    path = files[0]
    fname = os.path.basename(path)
    did = fname.replace("_artifact.json", "")
    data = load_artifact(path)
    regs = data.get("registries", data)

    print(SEPARATOR)
    print(f"  Stage 3C Diagnostic — Document: {did}")
    print(SEPARATOR)

    # Math Semantics
    math_ns = regs.get("math_semantics", {})
    eq_items = [(nid, rec) for nid, recs in math_ns.items() for rec in recs]
    print(f"\n{'─'*40}")
    print(f"  MATH SEMANTICS  ({len(eq_items)} equations)")
    print(f"{'─'*40}")
    limit = len(eq_items) if show_all else min(1, len(eq_items))
    for i, (nid, rec) in enumerate(eq_items[:limit], 1):
        print_equation(nid, rec, i)
    if not eq_items:
        print("  (No equations found in this document)")

    # Table Semantics
    table_ns = regs.get("table_semantics", {})
    tbl_items = [(nid, rec) for nid, recs in table_ns.items() for rec in recs]
    print(f"\n{'─'*40}")
    print(f"  TABLE SEMANTICS  ({len(tbl_items)} tables)")
    print(f"{'─'*40}")
    limit = len(tbl_items) if show_all else min(1, len(tbl_items))
    for i, (nid, rec) in enumerate(tbl_items[:limit], 1):
        print_table(nid, rec, i)
    if not tbl_items:
        print("  (No tables found in this document)")

    # Figure Semantics
    fig_ns = regs.get("figure_semantics", {})
    fig_items = [(nid, rec) for nid, recs in fig_ns.items() for rec in recs]
    print(f"\n{'─'*40}")
    print(f"  FIGURE SEMANTICS  ({len(fig_items)} figures)")
    print(f"{'─'*40}")
    limit = len(fig_items) if show_all else min(1, len(fig_items))
    for i, (nid, rec) in enumerate(fig_items[:limit], 1):
        print_figure(nid, rec, i)
    if not fig_items:
        print("  (No figures found in this document)")

    # Formula Recovery (bonus)
    form_ns = regs.get("formula_recovery", {})
    form_items = [(nid, rec) for nid, recs in form_ns.items() for rec in recs]
    print(f"\n{'─'*40}")
    print(f"  FORMULA RECOVERY  ({len(form_items)} recovered)")
    print(f"{'─'*40}")
    limit = len(form_items) if show_all else min(1, len(form_items))
    for i, (nid, rec) in enumerate(form_items[:limit], 1):
        print(f"\n  🔧 Recovery #{i}  (node: {nid})")
        print(f"  {'Original:':<22} {rec.get('original_expression', 'N/A')[:80]}")
        print(f"  {'Recovered:':<22} {rec.get('recovered_expression', 'N/A')[:80]}")
        actions = rec.get("recovery_actions", [])
        if actions:
            print(f"  {'Actions:':<22}")
            for a in actions:
                print(f"    → {a}")
        else:
            print(f"  {'Actions:':<22} (No recovery needed)")
        print(f"  {'Confidence:':<22} {rec.get('confidence', 'N/A')}")
    if not form_items:
        print("  (No formula recovery records found)")

    print(f"\n{SEPARATOR}")


def cmd_stats():
    """Aggregate statistics across all artifact_ir files."""
    files = find_files()
    if not files:
        print("No artifact_ir files found.")
        return

    total_eqs = 0
    total_tables = 0
    total_figures = 0
    total_formulas = 0
    eq_type_counter = Counter()
    tbl_type_counter = Counter()
    fig_type_counter = Counter()
    fig_role_counter = Counter()
    parser_status_counter = Counter()
    docs_with_eqs = 0
    docs_with_tables = 0
    docs_with_figures = 0

    for path in files:
        data = load_artifact(path)
        regs = data.get("registries", data)

        math_ns = regs.get("math_semantics", {})
        eq_items = [rec for recs in math_ns.values() for rec in recs]
        if eq_items:
            docs_with_eqs += 1
        total_eqs += len(eq_items)
        for rec in eq_items:
            eq_type_counter[rec.get("equation_type", "Unknown")] += 1
            parser_status_counter[rec.get("parser_status", "UNKNOWN")] += 1

        table_ns = regs.get("table_semantics", {})
        tbl_items = [rec for recs in table_ns.values() for rec in recs]
        if tbl_items:
            docs_with_tables += 1
        total_tables += len(tbl_items)
        for rec in tbl_items:
            tbl_type_counter[rec.get("table_type", "Unknown")] += 1

        fig_ns = regs.get("figure_semantics", {})
        fig_items = [rec for recs in fig_ns.values() for rec in recs]
        if fig_items:
            docs_with_figures += 1
        total_figures += len(fig_items)
        for rec in fig_items:
            fig_type_counter[rec.get("figure_type", "Unknown")] += 1
            fig_role_counter[rec.get("scientific_role", "Unknown")] += 1

        form_ns = regs.get("formula_recovery", {})
        total_formulas += sum(len(recs) for recs in form_ns.values())

    print(SEPARATOR)
    print("  Stage 3C Enrichment Statistics")
    print(f"  Documents Scanned: {len(files)}")
    print(SEPARATOR)

    print(f"\n  Total Equations:      {total_eqs}  (in {docs_with_eqs} docs)")
    print(f"  Total Tables:         {total_tables}  (in {docs_with_tables} docs)")
    print(f"  Total Figures:        {total_figures}  (in {docs_with_figures} docs)")
    print(f"  Total Formula Fixes:  {total_formulas}")

    print(f"\n{THIN_SEP}")
    print("  [Equation Type Distribution]")
    for t, c in eq_type_counter.most_common(15):
        bar = "█" * min(50, c)
        print(f"    {t:<30} {c:>5}  {bar}")

    print(f"\n{THIN_SEP}")
    print("  [Parser Status Distribution]")
    for t, c in parser_status_counter.most_common():
        print(f"    {t:<20} {c:>5}")

    print(f"\n{THIN_SEP}")
    print("  [Table Type Distribution]")
    for t, c in tbl_type_counter.most_common(15):
        bar = "█" * min(50, c)
        print(f"    {t:<30} {c:>5}  {bar}")

    print(f"\n{THIN_SEP}")
    print("  [Figure Type Distribution]")
    for t, c in fig_type_counter.most_common(15):
        bar = "█" * min(50, c)
        print(f"    {t:<30} {c:>5}  {bar}")

    print(f"\n{THIN_SEP}")
    print("  [Figure Scientific Role Distribution]")
    for t, c in fig_role_counter.most_common(15):
        bar = "█" * min(50, c)
        print(f"    {t:<30} {c:>5}  {bar}")

    print(f"\n{SEPARATOR}")


def cmd_search(query):
    """Search across all enrichment registries for a term."""
    files = find_files()
    query_lower = query.lower()
    hits = []

    for path in files:
        did = os.path.basename(path).replace("_artifact.json", "")
        data = load_artifact(path)
        regs = data.get("registries", data)

        # Search math_semantics
        for nid, recs in regs.get("math_semantics", {}).items():
            for rec in recs:
                searchable = json.dumps(rec, default=str).lower()
                if query_lower in searchable:
                    hits.append(("Equation", did, nid, rec))

        # Search table_semantics
        for nid, recs in regs.get("table_semantics", {}).items():
            for rec in recs:
                searchable = json.dumps(rec, default=str).lower()
                if query_lower in searchable:
                    hits.append(("Table", did, nid, rec))

        # Search figure_semantics
        for nid, recs in regs.get("figure_semantics", {}).items():
            for rec in recs:
                searchable = json.dumps(rec, default=str).lower()
                if query_lower in searchable:
                    hits.append(("Figure", did, nid, rec))

    print(SEPARATOR)
    print(f"  Search: '{query}' — {len(hits)} matches")
    print(SEPARATOR)

    for i, (atype, did, nid, rec) in enumerate(hits[:20], 1):
        if atype == "Equation":
            print(f"\n  [{i}] {atype} in {did}")
            print_equation(nid, rec, i)
        elif atype == "Table":
            print(f"\n  [{i}] {atype} in {did}")
            print_table(nid, rec, i)
        elif atype == "Figure":
            print(f"\n  [{i}] {atype} in {did}")
            print_figure(nid, rec, i)

    if len(hits) > 20:
        print(f"\n  ... and {len(hits) - 20} more matches (showing first 20)")

    print(f"\n{SEPARATOR}")


# ─── Main ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stage 3C Diagnostic Explorer")
    parser.add_argument("--stats", action="store_true", help="Show aggregate statistics")
    parser.add_argument("--search", type=str, default=None, help="Search for a term across all enrichers")
    parser.add_argument("--doc", type=str, default=None, help="Inspect a specific document by ID")
    parser.add_argument("--all", action="store_true", help="Show ALL items (not just 1) for inspect mode")
    args = parser.parse_args()

    if args.stats:
        cmd_stats()
    elif args.search:
        cmd_search(args.search)
    else:
        cmd_inspect(doc_id=args.doc, show_all=args.all)


if __name__ == "__main__":
    main()
