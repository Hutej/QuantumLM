from typing import Dict, Any
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class ImageEnricher(BaseEnricher):
    """
    Structural enrichment of image/picture nodes.
    Establishes linkages with captions, sections, and references without OCR or LLM vision passes.
    """
    name = "image_enricher"
    version = "1.0.0"
    requires = ["data.vision.captions", "data.section.hierarchy", "nlp.references"]
    provides = ["data.vision.metadata"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        pictures = context.get_nodes_by_type("picture")
        
        # Build reverse lookups from dependencies
        caption_ns = {}
        section_ns = {}
        ref_ns = {}
        if context.registry_manager:
            cap_reg = context.registry_manager.get_namespace("caption_enricher")
            sec_reg = context.registry_manager.get_namespace("section_enricher")
            ref_reg = context.registry_manager.get_namespace("reference_enricher")
            
            caption_ns = cap_reg.to_dict() if cap_reg else {}
            section_ns = sec_reg.to_dict() if sec_reg else {}
            ref_ns = ref_reg.to_dict() if ref_reg else {}
            
        # 1. Map linked_object_id -> caption info
        image_to_caption = {}
        for cap_node_id, cap_data_list in caption_ns.items():
            for cap_data in cap_data_list:
                if cap_data.get("caption_type") == "figure":
                    linked_id = cap_data.get("linked_object_id")
                    if linked_id:
                        image_to_caption[linked_id] = {
                            "caption_id": cap_node_id,
                            "caption_text": cap_data.get("caption_text"),
                            "image_number": cap_data.get("caption_number")
                        }
                        
        # 2. Map target_node_id -> list of referencing text nodes
        target_to_refs = {}
        for text_node_id, ref_data_list in ref_ns.items():
            for ref_data in ref_data_list:
                for ref in ref_data.get("references", []):
                    if ref.get("reference_type") == "figure" and ref.get("resolved"):
                        target_id = ref.get("target_node_id")
                        if target_id not in target_to_refs:
                            target_to_refs[target_id] = []
                        target_to_refs[target_id].append(text_node_id)
                        
        for pic in pictures:
            node_id = pic.id
            if not node_id:
                continue
                
            # Get parent section ID directly from index to map into section_ns
            parent_sec_id = None
            curr = context.index.get_parent(node_id)
            while curr:
                if curr.node_type and "section" in curr.node_type.lower():
                    parent_sec_id = curr.id
                    break
                curr = context.index.get_parent(curr.id)
                
            section_path = []
            if parent_sec_id and parent_sec_id in section_ns:
                sec_data = section_ns.get(parent_sec_id, [{}])[0]
                section_path = sec_data.get("section_path", [])
                
            caption_info = image_to_caption.get(node_id, {})
            caption_id = caption_info.get("caption_id")
            
            # Combine references to the image and references to its caption
            linked_ref_ids = set()
            if node_id in target_to_refs:
                linked_ref_ids.update(target_to_refs[node_id])
            if caption_id and caption_id in target_to_refs:
                linked_ref_ids.update(target_to_refs[caption_id])
                
            data = {
                "image_number": caption_info.get("image_number"),
                "caption_id": caption_id,
                "caption_text": caption_info.get("caption_text"),
                "parent_section": parent_sec_id,
                "section_path": section_path,
                "page_number": pic.page_number,
                "bbox": pic.bbox,
                "parser_provenance": pic.parser_provenance,
                "linked_reference_ids": sorted(list(linked_ref_ids)),
                "confidence": 0.9 if caption_info else 0.5
            }
            
            registry.append(node_id, data)
