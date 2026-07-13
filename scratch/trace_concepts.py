import sys
import os
import json
sys.path.append("d:/QuantumLM")

# Import pipeline components
from scripts.enrichment.enrichers.concept import ConceptEnricher
from scripts.semantic_refinement.canonicalizer import CanonicalNameResolver
from scripts.semantic_refinement.abbreviation_expander import AbbreviationExpander
from scripts.semantic_refinement.duplicate_resolver import DuplicateResolver
from scripts.semantic_refinement.quality_filter import ConceptQualityFilter

# Set up mock components
config = {}
ce = ConceptEnricher(config)
ce.nlp = None # Use heuristic for trace since spacy might not be downloaded

cnr = CanonicalNameResolver()
ae = AbbreviationExpander()
dr = DuplicateResolver()
qf = ConceptQualityFilter()

# 1. Quantum Key Distribution
text1 = "Abstract Quantumnetworkswill support long-distance quantum key distribution"
# 2. Entanglement Generation
text2 = "We demonstrate Entanglement Generation over a network."
# 3. Hamiltonian
text3 = "The system is governed by a Hamiltonian."
# 4. CNOT
text4 = "We separately characterize our native CZ gate by converting it to a controlled-NOT (CNOT)"

print("=== TRACE 1: Quantum Key Distribution ===")
# Trace 1: The fragment issue
print("Raw Text:", text1)
concepts1 = ce._extract_concepts_heuristic(text1)
print("Stage 3B (heuristic) output:", [c['canonical_name'] for c in concepts1])

print("\n=== TRACE 2: Entanglement Generation ===")
print("Raw Text:", text2)
concepts2 = ce._extract_concepts_heuristic(text2)
print("Stage 3B (heuristic) output:", [c['canonical_name'] for c in concepts2])

print("\n=== TRACE 3: CNOT ===")
print("Raw Text:", text4)
# Here we mock abbreviation resolution
abbr_records = [{
    "abbreviation": "CNOT",
    "definition": "We separately characterize our native CZ gate by converting it to a controlled-NOT",
    "first_seen_node": "node_1",
    "confidence": 0.9
}]
cnot_concept = [{"canonical_name": "CNOT", "aliases": []}]
expanded = ae.expand(cnot_concept, abbr_records)
print("Abbreviation Expander Output:", expanded[0]['canonical_name'])
print("Explanation: The fallback logic in AbbreviationExpander assigns match['raw_definition'] to canonical_name if clean_expansion fails.")

