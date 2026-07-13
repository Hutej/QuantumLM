from typing import Dict, Any

try:
    import spacy
except ImportError:
    spacy = None

from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace
from ..concepts.pipeline import ConceptExtractionPipeline

class ConceptEnricher(BaseEnricher):
    """
    Thin orchestrator for the Stage 3B Concept Extraction pipeline.
    Delegates all generation, cleaning, validation, scoring, ranking, 
    and canonicalization to independent, modular components in the `concepts` package.
    """
    name = "concept_enricher"
    version = "4.0.0"
    requires = [
        "data.section.hierarchy", 
        "data.equation.metadata", 
        "data.table.metadata", 
        "nlp.references"
    ]
    provides = ["nlp.concepts"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.nlp = None
        if spacy is not None:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                from spacy import cli as spacy_cli
                spacy_cli.download("en_core_web_sm")
                self.nlp = spacy.load("en_core_web_sm")
                
        self.pipeline = ConceptExtractionPipeline(self.nlp)

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        if not self.nlp:
            print("[ConceptEnricher] Warning: spaCy not loaded. Extraction quality degraded.")
            return
            
        # 1. Collect all valid nodes
        nodes = list(context.index.node_by_id.values())
        
        # 2. Delegate to independent pipeline
        results = self.pipeline.process_document(nodes)
        
        # 3. Write outputs to Registry
        for res in results:
            registry.append(res["node_id"], res["record"])
