from typing import Dict, List, Any, Optional
from collections import defaultdict
from models.ir import IRDocument, IRNode

class DocumentIndex:
    """
    Pre-computed structural, semantic, and spatial indices over the IR.
    Provides O(1) lookups to avoid redundant tree traversals.
    """
    def __init__(self):
        self.node_by_id: Dict[str, IRNode] = {}
        self.nodes_by_type: Dict[str, List[str]] = defaultdict(list)
        self.parent_map: Dict[str, Optional[str]] = {}
        self.children_map: Dict[str, List[str]] = defaultdict(list)
        self.page_map: Dict[int, List[str]] = defaultdict(list)
        
        # In a full implementation, spatial_index would use an R-Tree (e.g. rtree package).
        # For now, we stub it.
        self.spatial_index = []

    def get_node(self, node_id: str) -> Optional[IRNode]:
        return self.node_by_id.get(node_id)
        
    def get_parent(self, node_id: str) -> Optional[IRNode]:
        parent_id = self.parent_map.get(node_id)
        if parent_id:
            return self.get_node(parent_id)
        return None

class DocumentIndexBuilder:
    """
    Constructs the DocumentIndex by walking the raw IR document dict exactly once.
    """
    def build(self, ir_document: IRDocument) -> DocumentIndex:
        index = DocumentIndex()
        
        # The IR document has 'furniture' and a 'root_node'
        furniture = getattr(ir_document, "furniture", [])
        for node in furniture:
            self._visit(node, None, index)
            
        root_node = getattr(ir_document, "root_node", None)
        if root_node:
            self._visit(root_node, None, index)
            
        return index
        
    def _visit(self, node: IRNode, parent_id: Optional[str], index: DocumentIndex):
        node_id = node.id
        if not node_id:
            return
            
        # Register node
        index.node_by_id[node_id] = node
        
        # Register type
        node_type = node.node_type or "unknown"
        index.nodes_by_type[node_type].append(node_id)
        
        # Register page
        page_num = node.page_number
        if page_num is not None:
            index.page_map[page_num].append(node_id)
            
        # Topology
        if parent_id:
            index.parent_map[node_id] = parent_id
            index.children_map[parent_id].append(node_id)
            
        # Recurse children
        for child in node.children:
            self._visit(child, node_id, index)
