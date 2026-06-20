import re
from typing import Dict, Any, List, Optional
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class CaptionEnricher(BaseEnricher):
    """
    Detects and structures caption metadata.
    Extracts type (Figure, Table, etc), number, and attempts to link to the
    associated object node (picture, table, formula) via structural proximity.
    """
    name = "caption_enricher"
    version = "1.0.0"
    requires = []
    provides = ["data.vision.captions", "data.table.captions"]

    # Precompile regex to extract caption type and number
    # Matches "Figure 1:", "Fig. 2.", "Table I", "Algorithm 1", "Appendix Figure A"
    CAPTION_PATTERN = re.compile(
        r'(?i)^\s*(Figure|Fig\.|Table|Tab\.|Algorithm|Listing|Appendix Figure)\s*([A-Z0-9\.]+)?[:\.\s]'
    )

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def _parse_caption_metadata(self, text: str) -> dict:
        text_clean = text.strip()
        match = self.CAPTION_PATTERN.search(text_clean)
        if match:
            cap_type = match.group(1).lower()
            if cap_type in ("fig.", "figure", "appendix figure"):
                cap_type = "figure"
            elif cap_type in ("tab.", "table"):
                cap_type = "table"
            
            cap_number = match.group(2) if match.group(2) else None
            # Strip trailing dot from number if present (e.g. "2." -> "2")
            if cap_number and cap_number.endswith('.'):
                cap_number = cap_number[:-1]
                
            return {
                "type": cap_type,
                "number": cap_number,
                "confidence": 0.9
            }
        
        # Fallback for orphan/unstructured captions
        return {
            "type": "unknown",
            "number": None,
            "confidence": 0.5
        }

    def _find_linked_object(self, context: EnrichmentContext, caption_node_id: str, cap_type: str) -> Optional[str]:
        """
        Attempts to link the caption to a nearby object (picture or table).
        Uses structural siblings.
        """
        parent = context.index.get_parent(caption_node_id)
        if not parent:
            return None
            
        siblings = context.index.children_map.get(parent.id, [])
        try:
            idx = siblings.index(caption_node_id)
        except ValueError:
            return None
            
        target_types = []
        if cap_type == "figure":
            target_types = ["picture"]
        elif cap_type == "table":
            target_types = ["table"]
        elif cap_type == "algorithm" or cap_type == "listing":
            target_types = ["code", "text"]
        else:
            target_types = ["picture", "table", "formula", "code"]
            
        # Check adjacent siblings (immediately before or after)
        if idx > 0:
            prev_id = siblings[idx - 1]
            prev_node = context.index.get_node(prev_id)
            if prev_node and prev_node.node_type in target_types:
                return prev_id
                
        if idx < len(siblings) - 1:
            next_id = siblings[idx + 1]
            next_node = context.index.get_node(next_id)
            if next_node and next_node.node_type in target_types:
                return next_id
                
        return None

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        # Get all nodes typed as 'caption'
        captions = context.get_nodes_by_type("caption")
        
        for caption in captions:
            node_id = caption.id
            if not node_id:
                continue
                
            text = caption.text or caption.orig_text
            if not text:
                continue
                
            metadata = self._parse_caption_metadata(text)
            linked_node_id = self._find_linked_object(context, node_id, metadata["type"])
            
            # Neighborhood
            parent = context.index.get_parent(node_id)
            parent_id = parent.id if parent else None
            
            curr = parent
            section_id = None
            while curr:
                if curr.node_type and "section" in curr.node_type.lower():
                    section_id = curr.id
                    break
                curr = context.index.get_parent(curr.id)
            
            data = {
                "caption_text": text,
                "caption_type": metadata["type"],
                "caption_number": metadata["number"],
                "linked_object_id": linked_node_id,
                "page_number": caption.page_number,
                "parent_id": parent_id,
                "section_id": section_id,
                "confidence": metadata["confidence"]
            }
            
            registry.append(node_id, data)
