import hashlib
import json
import os
from typing import Optional, Dict, Any

class CacheInterface:
    """
    Manages caching for enricher outputs.
    Caching is performed at the namespace/enricher level, based on data signature and module version.
    """
    def __init__(self, cache_dir: str = ".enrichment_cache"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def _compute_hash(self, document_id: str, enricher_name: str, module_version: str, config_hash: str) -> str:
        """Computes a deterministic hash for cache resolution."""
        key = f"{document_id}_{enricher_name}_{module_version}_{config_hash}"
        return hashlib.sha256(key.encode('utf-8')).hexdigest()
        
    def get_cache(self, document_id: str, enricher_name: str, module_version: str, config_hash: str) -> Optional[Dict[str, Any]]:
        """Retrieves cached enrichment data if it exists."""
        hash_key = self._compute_hash(document_id, enricher_name, module_version, config_hash)
        cache_path = os.path.join(self.cache_dir, f"{hash_key}.json")
        
        if os.path.exists(cache_path):
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
        
    def set_cache(self, document_id: str, enricher_name: str, module_version: str, config_hash: str, data: Dict[str, Any]):
        """Saves enrichment data to cache."""
        hash_key = self._compute_hash(document_id, enricher_name, module_version, config_hash)
        cache_path = os.path.join(self.cache_dir, f"{hash_key}.json")
        
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(data, f)
