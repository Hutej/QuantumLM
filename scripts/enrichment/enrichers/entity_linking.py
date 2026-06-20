import uuid
from typing import Dict, Any, List
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class EntityLinkingEnricher(BaseEnricher):
    """
    Links repeated mentions of the same scientific entity throughout a document.
    """
    name = "entity_linking"
    version = "1.0.0"
    requires = ["nlp.normalized_concepts"]
    provides = ["nlp.entities"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        norm_ns = {}
        if context.registry_manager:
            n_reg = context.registry_manager.get_namespace("concept_normalization")
            norm_ns = n_reg.to_dict() if n_reg else {}
            
        entities = {}
        
        for node_id, records in norm_ns.items():
            for rec in records:
                canonical = rec.get("canonical_name")
                if not canonical:
                    continue
                    
                key = canonical.lower()
                
                if key not in entities:
                    entities[key] = {
                        "entity_id": str(uuid.uuid4()),
                        "canonical_name": canonical,
                        "mentions": [],
                        "sections": set(),
                        "nodes": set()
                    }
                    
                entities[key]["mentions"].append(rec.get("original_mention"))
                entities[key]["nodes"].add(node_id)
                
                sec_id = rec.get("location", {}).get("section_id")
                if sec_id:
                    entities[key]["sections"].add(sec_id)
                    
        for key, data in entities.items():
            # For entities, the registry key can be the entity_id or the document root
            # Using the first seen node_id to anchor it in the graph
            anchor_node = list(data["nodes"])[0] if data["nodes"] else "doc_root"
            
            registry.append(anchor_node, {
                "entity_id": data["entity_id"],
                "canonical_name": data["canonical_name"],
                "mentions": list(set(data["mentions"])),
                "referenced_nodes": list(data["nodes"]),
                "referenced_sections": list(data["sections"])
            })
