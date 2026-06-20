from typing import Dict, Any, Optional, List
from .indexer import DocumentIndex
from models.ir import IRDocument, IRNode

class VerificationContext:
    """
    A secure sandbox / bridge to the Math and Physics engine (SymPy, Qiskit, etc).
    This will be implemented in future phases to allow enrichers to verify equations safely.
    """
    def verify_equation(self, lhs: str, rhs: str) -> bool:
        # Placeholder for future SymPy verification hook
        raise NotImplementedError("Verification engine not yet linked.")

class EnrichmentContext:
    """
    A shared, read-only memory space passed to all enrichers.
    Provides O(1) indices and traversal graphs.
    """
    def __init__(self, raw_ir: IRDocument, document_index: DocumentIndex, registry_manager=None):
        self._raw_ir = raw_ir
        self.index = document_index
        self.math = VerificationContext()
        self.registry_manager = registry_manager
        
    @property
    def document_id(self) -> str:
        return self._raw_ir.document_id
        
    def get_node(self, node_id: str) -> Optional[IRNode]:
        return self.index.get_node(node_id)
        
    def get_nodes_by_type(self, node_type: str) -> List[IRNode]:
        node_ids = self.index.nodes_by_type.get(node_type, [])
        return [self.index.get_node(nid) for nid in node_ids if self.index.get_node(nid)]
