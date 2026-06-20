from typing import Dict, Any, List
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class ConceptNormalizationEnricher(BaseEnricher):
    """
    Normalizes scientific concepts extracted during Stage 3A.
    """
    name = "concept_normalization"
    version = "1.0.0"
    requires = ["nlp.concepts", "nlp.abbreviations"]
    provides = ["nlp.normalized_concepts"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        concept_ns = {}
        abbr_ns = {}
        if context.registry_manager:
            c_reg = context.registry_manager.get_namespace("concept_enricher")
            a_reg = context.registry_manager.get_namespace("abbreviation_resolution")
            concept_ns = c_reg.to_dict() if c_reg else {}
            abbr_ns = a_reg.to_dict() if a_reg else {}
            
        # Build abbreviation lookup
        abbreviations = {}
        for node_id, data_list in abbr_ns.items():
            for data in data_list:
                abbr = data.get("abbreviation")
                dfn = data.get("definition")
                if abbr and dfn:
                    abbreviations[abbr] = dfn

        for node_id, records in concept_ns.items():
            for rec in records:
                original_name = rec.get("canonical_name")
                aliases = rec.get("aliases", [])
                
                canonical_name = original_name
                
                # If the original name is an abbreviation, try to resolve it
                if original_name in abbreviations:
                    canonical_name = abbreviations[original_name]
                    if original_name not in aliases:
                        aliases.append(original_name)
                
                # Check if any alias can resolve it
                for alias in aliases:
                    if alias in abbreviations:
                        canonical_name = abbreviations[alias]
                        break
                        
                registry.append(node_id, {
                    "original_mention": original_name,
                    "canonical_name": canonical_name,
                    "aliases": list(set(aliases)),
                    "confidence": 0.9 if canonical_name != original_name else rec.get("confidence", 0.6),
                    "location": rec.get("location", {})
                })
