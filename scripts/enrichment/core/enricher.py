from abc import ABC, abstractmethod
from typing import List, Dict, Any
from .context import EnrichmentContext
from .registry import EnrichmentNamespace

class BaseEnricher(ABC):
    """
    Abstract base class for all enrichers in the QuantumLM Stage 3 Pipeline.
    Enforces a strict contract for data dependencies and versioning.
    """
    
    # Class properties must be defined by implementations
    name: str = "base_enricher"
    version: str = "0.0.0"
    
    # Dependencies defined by data contract (e.g., ["data.equation.latex"])
    requires: List[str] = []
    
    # What data this enricher outputs (e.g., ["data.equation.verified_math"])
    provides: List[str] = []
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def validate_dependencies(self):
        """Optionally override to perform dynamic dependency checks."""
        pass
        
    def initialize(self):
        """Called once before execution across any documents."""
        pass

    @abstractmethod
    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        """
        The core enrichment logic. 
        Reads from `context` (immutable) and writes to `registry` (isolated namespace).
        """
        pass
        
    def finalize(self):
        """Called once after execution."""
        pass
