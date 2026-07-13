import re
from typing import Dict, Any, List, Optional
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class BaseTableClassifier:
    def classify(self, text: str, caption: str, context: str, section: str) -> Dict[str, Any]:
        raise NotImplementedError

class HeuristicTableClassifier(BaseTableClassifier):
    def __init__(self):
        self.params = {"learning rate", "batch size", "temperature", "qubits", "epochs", "optimizer", "momentum", "decay"}
        self.metrics = {"accuracy", "f1", "precision", "recall", "loss", "energy", "fidelity", "error rate", "bleu", "wer"}
        self.units = {"%", "ghz", "mhz", "khz", "hz", "k", "ev", "mev", "ms", "ns", "us"}
        
    def classify(self, text: str, caption: str, context: str, section: str) -> Dict[str, Any]:
        combined = f"{text} {caption} {context} {section}".lower()
        cap_sec = f"{caption} {section}".lower()
        
        result = {
            "table_type": "Unknown",
            "semantic_role": "Data Presentation",
            "detected_parameters": [],
            "detected_metrics": [],
            "detected_units": [],
            "detected_relationships": [],
            "confidence": 0.3
        }
        
        # Classification
        if any(w in cap_sec for w in ["hyperparameter", "configuration", "setup"]):
            result["table_type"] = "Hyperparameter Configuration"
            result["semantic_role"] = "Experimental Setup"
            result["confidence"] = 0.8
        elif any(w in cap_sec for w in ["ablation", "component effect"]):
            result["table_type"] = "Ablation Study"
            result["semantic_role"] = "Component Analysis"
            result["confidence"] = 0.85
        elif any(w in cap_sec for w in ["dataset", "statistics", "corpus", "corpus statistics"]):
            result["table_type"] = "Dataset Statistics"
            result["semantic_role"] = "Data Overview"
            result["confidence"] = 0.75
        elif any(w in cap_sec for w in ["benchmark", "comparison", "state-of-the-art", "sota"]):
            result["table_type"] = "Benchmark Comparison"
            result["semantic_role"] = "Performance Evaluation"
            result["confidence"] = 0.9
        elif any(w in cap_sec for w in ["hardware", "specification", "device"]):
            result["table_type"] = "Hardware Specification"
            result["semantic_role"] = "Infrastructure"
            result["confidence"] = 0.8
        elif any(w in cap_sec for w in ["architecture", "model size", "parameters", "layers"]):
            result["table_type"] = "Model Architecture"
            result["semantic_role"] = "Design Specification"
            result["confidence"] = 0.75
        elif any(w in cap_sec for w in ["circuit", "gate", "t-count", "cnot"]):
            result["table_type"] = "Quantum Circuit Parameters"
            result["semantic_role"] = "Quantum Algorithm Design"
            result["confidence"] = 0.85
        elif any(w in cap_sec for w in ["result", "performance", "evaluation"]):
            result["table_type"] = "Experimental Results"
            result["semantic_role"] = "Outcome Presentation"
            result["confidence"] = 0.7
            
        # Extraction
        for p in self.params:
            if p in combined: result["detected_parameters"].append(p)
        for m in self.metrics:
            if m in combined: result["detected_metrics"].append(m)
            
        # Extract units using regex word boundaries to avoid partial matches
        for u in self.units:
            if re.search(r'\b' + re.escape(u) + r'\b', combined) or (u == "%" and "%" in combined):
                result["detected_units"].append(u)
                
        # Heuristic Relationships
        if result["detected_parameters"] and result["detected_metrics"]:
            # Simple heuristic: Parameters affect Metrics
            for p in result["detected_parameters"][:2]: # Limit to avoid combinatorial explosion
                for m in result["detected_metrics"][:2]:
                    result["detected_relationships"].append({
                        "source": p,
                        "target": m,
                        "relation": "affects"
                    })
                    
        return result

class TableSemanticsEnricher(BaseEnricher):
    """
    Analyzes tables to extract deep scientific semantics: parameters, metrics, units, and relationships.
    """
    name = "table_semantics"
    version = "1.0.0"
    requires = ["table_enricher", "concept_normalization", "scientific_claims"]
    provides = ["table_semantics"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.classifier = HeuristicTableClassifier()

    def _get_node_text(self, context: EnrichmentContext, node_id: str) -> str:
        if not node_id: return ""
        node = context.index.get_node(node_id)
        if not node: return ""
        return node.text or node.orig_text or ""

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        tbl_ns = {}
        claims_ns = {}
        concept_ns = {}
        
        if context.registry_manager:
            t_reg = context.registry_manager.get_namespace("table_enricher")
            tbl_ns = t_reg.to_dict() if t_reg else {}
            
            c_reg = context.registry_manager.get_namespace("scientific_claims")
            claims_ns = c_reg.to_dict() if c_reg else {}
            
            n_reg = context.registry_manager.get_namespace("concept_normalization")
            concept_ns = n_reg.to_dict() if n_reg else {}

        for node_id, records in tbl_ns.items():
            node = context.index.get_node(node_id)
            if not node: continue
            
            table_text = node.text or node.orig_text or ""
            
            # Find context
            parent = context.index.get_parent(node_id)
            siblings = context.index.children_map.get(parent.id, []) if parent else []
            try:
                idx = siblings.index(node_id)
                prev_node = siblings[idx-1] if idx > 0 else None
                next_node = siblings[idx+1] if idx < len(siblings)-1 else None
            except ValueError:
                prev_node, next_node = None, None
                
            context_text = f"{self._get_node_text(context, prev_node)} {self._get_node_text(context, next_node)}"
            
            # Find semantic links
            linked_claims = []
            for claim_recs in claims_ns.values():
                for c in claim_recs:
                    if node_id in c.get("linked_tables", []) or node_id in c.get("linked_figures", []): # claims might use linked_figures generically
                        linked_claims.append(c.get("claim_id"))
                        
            linked_concepts = []
            if node_id in concept_ns:
                for norm in concept_ns[node_id]:
                    linked_concepts.append(norm.get("canonical_name"))
                    
            for rec in records:
                caption = rec.get("caption_text", "")
                section = rec.get("parent_section", "")
                
                analysis = self.classifier.classify(table_text, caption, context_text, section)
                
                registry.append(node_id, {
                    "schema_version": "1.0",
                    "table_id": node_id,
                    "source_node_id": node_id,
                    "table_type": analysis["table_type"],
                    "semantic_role": analysis["semantic_role"],
                    "detected_parameters": analysis["detected_parameters"],
                    "detected_metrics": analysis["detected_metrics"],
                    "detected_units": analysis["detected_units"],
                    "detected_entities": [], # Placeholder for downstream ER
                    "detected_relationships": analysis["detected_relationships"],
                    "key_findings": [], # Placeholder for LLM inference
                    "linked_claims": list(set(linked_claims)),
                    "linked_concepts": list(set(linked_concepts)),
                    "linked_sections": [section] if section else [],
                    "confidence": analysis["confidence"]
                })
