from typing import Dict, Any, List, Optional
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class TableEnricher(BaseEnricher):
    """
    Enriches table nodes by associating them with upstream captions and references,
    and extracting structural properties like row/column counts if available in the IR.
    """
    name = "table_enricher"
    version = "1.0.0"
    # Consumes upstream metadata to establish a fully linked graph
    requires = ["data.vision.captions", "data.table.captions", "nlp.references"]
    provides = ["data.table.metadata"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def _get_parent_section(self, context: EnrichmentContext, node_id: str) -> Optional[str]:
        curr = context.index.get_parent(node_id)
        while curr:
            if curr.node_type and "section" in curr.node_type.lower():
                return curr.id
            curr = context.index.get_parent(curr.id)
        return None

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        tables = context.get_nodes_by_type("table")
        
        # Build reverse lookups from dependencies
        caption_ns = {}
        ref_ns = {}
        if context.registry_manager:
            caption_reg = context.registry_manager.get_namespace("caption_enricher")
            ref_reg = context.registry_manager.get_namespace("reference_enricher")
            caption_ns = caption_reg.to_dict() if caption_reg else {}
            ref_ns = ref_reg.to_dict() if ref_reg else {}
        
        # 1. Map table_node_id -> caption data
        table_to_caption = {}
        for cap_node_id, cap_data_list in caption_ns.items():
            for cap_data in cap_data_list:
                if cap_data.get("caption_type") == "table":
                    linked_id = cap_data.get("linked_object_id")
                    if linked_id:
                        table_to_caption[linked_id] = {
                            "caption_id": cap_node_id,
                            "caption_text": cap_data.get("caption_text"),
                            "table_number": cap_data.get("caption_number")
                        }
                        
        # 2. Map target_node_id (caption or table) -> list of reference node IDs
        target_to_refs = {}
        for text_node_id, ref_data_list in ref_ns.items():
            for ref_data in ref_data_list:
                for ref in ref_data.get("references", []):
                    if ref.get("reference_type") == "table" and ref.get("resolved"):
                        target_id = ref.get("target_node_id")
                        if target_id not in target_to_refs:
                            target_to_refs[target_id] = []
                        target_to_refs[target_id].append(text_node_id)

        for table in tables:
            node_id = table.id
            if not node_id:
                continue
                
            # Best-effort structural info (if extraction engine provides rows as children)
            children = table.children
            row_count = len(children) if children else None
            # If there's a row, check its children for col_count
            col_count = len(children[0].children) if row_count and children[0].children else None
            
            # Lookup caption
            caption_info = table_to_caption.get(node_id, {})
            caption_id = caption_info.get("caption_id")
            
            # Lookup references linking either to the table or to its caption
            linked_ref_ids = set()
            if node_id in target_to_refs:
                linked_ref_ids.update(target_to_refs[node_id])
            if caption_id and caption_id in target_to_refs:
                linked_ref_ids.update(target_to_refs[caption_id])
                
            data = {
                "table_number": caption_info.get("table_number"),
                "caption_id": caption_id,
                "caption_text": caption_info.get("caption_text"),
                "parent_section": self._get_parent_section(context, node_id),
                "page_number": table.page_number,
                "row_count": row_count,
                "column_count": col_count,
                "table_title": caption_info.get("caption_text"), # Captions often serve as titles in papers
                "linked_reference_ids": sorted(list(linked_ref_ids)),
                "confidence": 0.9 if caption_info else 0.5
            }
            
            registry.append(node_id, data)
