class OntologyClassifier:
    """Deterministic scientific ontology classifier."""
    def __init__(self):
        self.ontology_keywords = {
            "Algorithm": ["algorithm", "heuristic", "solver", "subroutine"],
            "Optimization": ["optimizer", "descent", "sgd", "adam", "annealing", "optimization"],
            "Protocol": ["protocol", "scheme", "handshake"],
            "Quantum Gate": ["gate", "cnot", "toffoli", "hadamard", "pauli"],
            "Quantum State": ["state", "superposition", "entanglement", "bell", "ghz"],
            "Hamiltonian": ["hamiltonian", "energy", "ising", "heisenberg"],
            "Operator": ["operator", "observable", "unitary", "hermitian"],
            "Particle": ["photon", "electron", "qubit", "fermion", "boson", "atom", "ion"],
            "Material": ["silicon", "superconductor", "graphene", "diamond", "crystal"],
            "Dataset": ["dataset", "corpus", "mnist", "imagenet"],
            "Metric": ["fidelity", "accuracy", "precision", "recall", "error", "rate"],
            "Experiment": ["experiment", "setup", "demonstration", "trial", "measurement"],
            "Equation": ["equation", "formula", "theorem", "lemma"],
            "Hardware": ["hardware", "device", "processor", "chip", "fpga", "gpu", "qpu"],
            "Software": ["software", "library", "framework", "compiler", "qiskit", "cirq", "pennylane"],
            "Measurement": ["measurement", "tomography", "readout", "detection"],
            "Physical Quantity": ["temperature", "voltage", "frequency", "phase", "amplitude", "probability"],
            "Theory": ["theory", "mechanics", "electrodynamics", "relativity"]
        }
        
    def classify(self, canonical_name: str) -> tuple[str, str]:
        canonical_lower = canonical_name.lower()
        for category, keywords in self.ontology_keywords.items():
            if any(kw in canonical_lower for kw in keywords):
                return category, f"Matched lexical structure indicative of {category}"
        return "Unknown", "No specific ontological keyword matched."
