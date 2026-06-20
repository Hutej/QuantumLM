import json
import os
from typing import Dict, Any, List

class EnrichmentNamespace:
    """
    Represents an isolated registry namespace owned by a specific enricher.
    Maps Node IDs to enrichment data lists (to support multiple enrichments per node).
    """
    def __init__(self, name: str):
        self.name = name
        # Mapping from node_id to a list of enrichment objects (dicts for now)
        self._data: Dict[str, List[Dict[str, Any]]] = {}
        
    def append(self, node_id: str, data: Dict[str, Any]):
        if node_id not in self._data:
            self._data[node_id] = []
        self._data[node_id].append(data)
        
    def get(self, node_id: str) -> List[Dict[str, Any]]:
        return self._data.get(node_id, [])
        
    def to_dict(self) -> Dict[str, Any]:
        return self._data
        
    def load_dict(self, data: Dict[str, List[Dict[str, Any]]]):
        self._data = data

class RegistryManager:
    """
    Manages all enrichment namespaces for a document.
    Responsible for serializing the decoupled EnrichedIR format.
    """
    def __init__(self, document_id: str, source_ir_hash: str, source_ir_uri: str):
        self.document_id = document_id
        self.source_ir_hash = source_ir_hash
        self.source_ir_uri = source_ir_uri
        self.namespaces: Dict[str, EnrichmentNamespace] = {}
        
    def get_namespace(self, name: str) -> EnrichmentNamespace:
        """Retrieves or creates a namespace."""
        if name not in self.namespaces:
            self.namespaces[name] = EnrichmentNamespace(name)
        return self.namespaces[name]
        
    def save(self, output_path: str, pipeline_metadata: Dict[str, Any]):
        """
        Saves the EnrichedIR artifact.
        Currently defaults to JSON, but designed so that it can be swapped to Parquet/SQLite.
        """
        enriched_ir = {
            "document_id": self.document_id,
            "source_ir_hash": self.source_ir_hash,
            "source_ir_uri": self.source_ir_uri,
            "enrichment_metadata": pipeline_metadata,
            "registries": {
                name: ns.to_dict() for name, ns in self.namespaces.items()
            }
        }
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(enriched_ir, f, indent=2, sort_keys=True)
