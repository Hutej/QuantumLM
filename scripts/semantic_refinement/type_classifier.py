"""
Deterministic Semantic Type Classifier for Stage 3B.5.

Classifies concepts into predefined scientific ontology types without using an LLM.
Uses explicit structural evidence: name heuristics, definition parsing,
and cross-artifact linkage profiles.
"""

from typing import Dict, Any, List, Set
import re

class SemanticTypeClassifier:
    
    # Predefined ontology
    TYPES = [
        "Algorithm", "Model", "Method", "Theory", "Physical Law", "Physical Quantity", 
        "Quantum Gate", "Quantum Circuit", "Quantum Device", "Material", "Dataset", 
        "Benchmark", "Metric", "Loss Function", "Optimization Algorithm", "Hardware", 
        "Programming Framework", "Library", "Organization", "Institution", "Person", 
        "Research Field", "Task", "Mathematical Object", "Chemical", "Biological Entity", 
        "Unknown"
    ]
    
    # Lexical triggers mapping words to types
    LEXICAL_TRIGGERS = {
        "Algorithm": ["algorithm", "heuristic", "solver", "subroutine"],
        "Optimization Algorithm": ["optimizer", "descent", "sgd", "adam", "annealing"],
        "Model": ["model", "architecture", "network", "cnn", "rnn", "transformer"],
        "Method": ["method", "technique", "approach", "scheme", "protocol"],
        "Theory": ["theory", "theorem", "lemma", "conjecture", "hypothesis"],
        "Physical Law": ["law", "principle", "rule", "postulate"],
        "Physical Quantity": ["energy", "mass", "velocity", "momentum", "spin", "temperature", "entropy", "hamiltonian", "frequency", "phase"],
        "Quantum Gate": ["gate", "cnot", "toffoli", "pauli", "hadamard"],
        "Quantum Circuit": ["circuit", "ansatz", "vqe", "qaoa"],
        "Quantum Device": ["device", "qubit", "resonator", "processor", "transmon", "interferometer"],
        "Material": ["silicon", "gaas", "graphene", "superconductor", "semiconductor", "alloy", "metal", "crystal"],
        "Dataset": ["dataset", "corpus", "mnist", "cifar", "imagenet"],
        "Benchmark": ["benchmark", "suite"],
        "Metric": ["metric", "fidelity", "accuracy", "precision", "recall", "f1", "error"],
        "Loss Function": ["loss", "cost", "objective", "mse", "cross-entropy"],
        "Hardware": ["hardware", "cpu", "gpu", "tpu", "fpga", "chip"],
        "Programming Framework": ["framework", "pytorch", "tensorflow", "qiskit", "cirq", "pennylane"],
        "Library": ["library", "package", "module", "scipy", "numpy"],
        "Organization": ["organization", "agency", "consortium"],
        "Institution": ["institution", "university", "laboratory", "institute", "center"],
        "Research Field": ["field", "mechanics", "optics", "thermodynamics", "learning", "chemistry", "biology"],
        "Task": ["task", "classification", "regression", "clustering", "generation", "simulation"],
        "Mathematical Object": ["matrix", "vector", "tensor", "operator", "manifold", "space", "polynomial", "function", "equation", "distribution"],
        "Chemical": ["molecule", "acid", "protein", "ion", "isotope"],
    }
    
    def __init__(self):
        # Pre-compile regex for faster matching
        self.trigger_patterns = {
            t: [re.compile(r"\b" + w + r"\b", re.IGNORECASE) for w in words]
            for t, words in self.LEXICAL_TRIGGERS.items()
        }
    
    def classify(self, concepts: List[Dict[str, Any]], registries: Dict[str, Any]) -> List[Dict[str, Any]]:
        
        # Build indexes
        definition_index = {}
        for doc_records in registries.get("definition_extraction", {}).values():
            for rec in doc_records:
                term = rec.get("concept", "").lower().strip()
                if term:
                    definition_index[term] = rec.get("definition_text", "")
                    
        link_index = {}
        for doc_records in registries.get("cross_artifact_links", {}).values():
            for rec in doc_records:
                for edge in rec.get("edges", []):
                    src = edge.get("source_node_id", "")
                    tgt = edge.get("target_node_id", "")
                    src_type = edge.get("source_type", "")
                    tgt_type = edge.get("target_type", "")
                    
                    for node_id, linked_type in [(src, tgt_type), (tgt, src_type)]:
                        if not node_id: continue
                        if node_id not in link_index:
                            link_index[node_id] = set()
                        link_index[node_id].add(linked_type)
                        
        for c in concepts:
            name = c.get("canonical_name", "")
            name_lower = name.lower()
            
            # Step 1: Lexical matching on the canonical name itself
            predicted_type = self._lexical_match(name_lower)
            reason = "Matched lexical patterns in canonical name"
            
            # Step 2: If unknown, try matching on its definition
            if predicted_type == "Unknown":
                for alias in c.get("aliases", []) + [name]:
                    alias_lower = alias.lower()
                    if alias_lower in definition_index:
                        def_text = definition_index[alias_lower]
                        predicted_type = self._lexical_match(def_text)
                        if predicted_type != "Unknown":
                            reason = f"Inferred from formal definition: '{def_text[:40]}...'"
                            break
            
            # Step 3: If still unknown, infer from cross-artifact linkages
            if predicted_type == "Unknown":
                linked_types = link_index.get(name, set())
                if "Equation" in linked_types and "Table" not in linked_types:
                    predicted_type = "Mathematical Object"
                    reason = "Inferred from exclusive linkage to Equations"
                elif "Figure" in linked_types and "Table" in linked_types:
                    predicted_type = "Metric" # Often metrics are plotted and tabulated
                    reason = "Inferred from linkage to both Figures and Tables"
            
            if predicted_type == "Unknown":
                reason = "No structural evidence found for classification"
                
            c["concept_type"] = predicted_type
            
            # Append explanation
            if "refinement_provenance" not in c:
                c["refinement_provenance"] = []
            c["refinement_provenance"].append({
                "step": "SemanticTypeClassifier",
                "algorithm": "LexicalAndStructuralOntologyMapping",
                "original": name,
                "transformation": predicted_type,
                "reason": reason,
                "confidence": 1.0 if predicted_type != "Unknown" else 0.0,
                "timestamp": __import__('datetime').datetime.now().isoformat()
            })
            
        return concepts

    def _lexical_match(self, text: str) -> str:
        for sem_type, patterns in self.trigger_patterns.items():
            for pat in patterns:
                if pat.search(text):
                    return sem_type
        return "Unknown"
