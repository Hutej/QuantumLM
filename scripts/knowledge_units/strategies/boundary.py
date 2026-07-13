from typing import Dict, Any, List, Set, Tuple

class BaseBoundaryStrategy:
    def traverse(self, anchor_id: str, graph: List[Dict[str, Any]], max_depth: int = 2) -> List[Dict[str, Any]]:
        raise NotImplementedError

class ConfidenceBoundaryStrategy(BaseBoundaryStrategy):
    def __init__(self, min_confidence: float = 0.5, max_depth: int = 2, max_nodes: int = 50):
        self.min_confidence = min_confidence
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        
    def traverse(self, anchor_id: str, graph: List[Dict[str, Any]], max_depth: int = 2) -> List[Dict[str, Any]]:
        """
        Traverses the graph starting from the anchor_id, propagating confidence.
        Returns a list of edge objects that belong to the KU's boundary.
        """
        # Build adjacency
        adj: Dict[str, List[Dict[str, Any]]] = {}
        for edge in graph:
            src = edge.get("source_node_id")
            if src not in adj:
                adj[src] = []
            adj[src].append(edge)
            
            # Since edges are directed in our schema but represent mutual links, we can traverse bidirectionally
            tgt = edge.get("target_node_id")
            if tgt not in adj:
                adj[tgt] = []
            
            # Add implicit reverse edge for traversal
            rev_edge = dict(edge)
            rev_edge["source_node_id"] = tgt
            rev_edge["target_node_id"] = src
            # Swap types
            rev_edge["source_type"] = edge.get("target_type")
            rev_edge["target_type"] = edge.get("source_type")
            adj[tgt].append(rev_edge)

        # Context-aware decay priorities
        decay_map = {
            "Definition": 0.98,
            "Claim": 0.95,
            "Equation": 0.90,
            "Figure": 0.85,
            "Table": 0.85,
            "Citation": 0.80,
            "Concept": 0.95
        }

        visited: Set[str] = set([anchor_id])
        included_edges: List[Dict[str, Any]] = []
        
        # Queue stores: (current_node, current_depth, path_confidence)
        queue = [(anchor_id, 0, 1.0)]
        
        while queue and len(visited) < self.max_nodes:
            current, depth, path_conf = queue.pop(0)
            
            if depth >= self.max_depth:
                continue
                
            neighbors = adj.get(current, [])
            for edge in neighbors:
                tgt = edge["target_node_id"]
                tgt_type = edge.get("target_type", "Unknown")
                edge_conf = edge.get("confidence", 1.0)
                
                # Context aware decay
                decay = decay_map.get(tgt_type, 0.7)
                new_conf = path_conf * edge_conf * decay
                
                if new_conf < self.min_confidence:
                    continue
                    
                if tgt not in visited:
                    visited.add(tgt)
                    queue.append((tgt, depth + 1, new_conf))
                    
                    # We only want to save the original directional edges that are in this connected component
                    # But we can just collect them all at the end by iterating over original graph
        
        # Collect original edges that connect any two visited nodes
        final_edges = []
        for edge in graph:
            if edge.get("source_node_id") in visited and edge.get("target_node_id") in visited:
                final_edges.append(edge)
                
        return final_edges
