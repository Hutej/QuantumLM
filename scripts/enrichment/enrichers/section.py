import re
from typing import Dict, Any, List, Optional
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class SectionEnricher(BaseEnricher):
    """
    Establishes the semantic document hierarchy.
    Generates structured metadata for sections, counting and organizing
    descendant elements (tables, figures, equations) for future retrieval phases.
    """
    name = "section_enricher"
    version = "1.0.0"
    requires = ["nlp.references"] 
    provides = ["data.section.hierarchy"]

    NORMALIZATION_MAP = {
        r'(?i)^intro(?:duction)?\b': "Introduction",
        r'(?i)^(?:experimental\s+setup|method(?:ology|s)?|procedure)\b': "Methods",
        r'(?i)^(?:summary|conclusion(?:s)?)\b': "Conclusion",
        r'(?i)^(?:supplementary(?: material)?|appendix)\b': "Appendix",
        r'(?i)^related\s+work\b': "Related Work",
        r'(?i)^result(?:s)?\b': "Results",
        r'(?i)^discussion\b': "Discussion",
    }

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def _normalize_title(self, title: str) -> str:
        if not title or title == "Unknown":
            return "Unknown"
        for pattern, norm in self.NORMALIZATION_MAP.items():
            if re.search(pattern, title.strip()):
                return norm
        return title

    def _get_title(self, context: EnrichmentContext, section_id: str) -> str:
        section_node = context.index.get_node(section_id)
        if not section_node:
            return "Unknown"
            
        title = section_node.text
        if title:
            return title
        
        # Check immediate children for a section_header
        for child_id in context.index.children_map.get(section_id, []):
            child = context.index.get_node(child_id)
            if child and child.node_type == "section_header":
                return child.text or child.orig_text or "Unknown"
                
        return "Unknown"

    def _get_descendants(self, context: EnrichmentContext, node_id: str) -> List[str]:
        descendants = []
        # Breadth-first or depth-first is fine. We just want a list.
        stack = list(context.index.children_map.get(node_id, []))
        while stack:
            curr = stack.pop()
            descendants.append(curr)
            stack.extend(context.index.children_map.get(curr, []))
        return descendants

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        sections = context.get_nodes_by_type("section") + context.get_nodes_by_type("section_header")
        
        # Build reference lookup
        ref_ns = {}
        if context.registry_manager:
            ref_reg = context.registry_manager.get_namespace("reference_enricher")
            ref_ns = ref_reg.to_dict() if ref_reg else {}
            
        for sec in sections:
            sec_id = sec.id
            if not sec_id:
                continue
                
            title = self._get_title(context, sec_id)
            normalized_title = self._normalize_title(title)
            
            # Trace ancestors to find parent section and build path
            parent_sec_id = None
            path = [title]
            
            curr_parent_node = context.index.get_parent(sec_id)
            while curr_parent_node:
                if curr_parent_node.node_type and "section" in curr_parent_node.node_type.lower():
                    if not parent_sec_id:
                        parent_sec_id = curr_parent_node.id
                    p_title = self._get_title(context, curr_parent_node.id)
                    path.append(p_title)
                curr_parent_node = context.index.get_parent(curr_parent_node.id)
            
            path.reverse()
            
            # Identify child sections
            child_sections = []
            for child_id in context.index.children_map.get(sec_id, []):
                child = context.index.get_node(child_id)
                if child and child.node_type and "section" in child.node_type.lower():
                    child_sections.append(child_id)
                    
            # Descendant processing
            descendants = self._get_descendants(context, sec_id)
            
            equations = []
            tables = []
            figures = []
            references = []
            pages = set()
            paragraph_count = 0
            word_count = 0
            
            # Include the section itself in pages
            sec_page = sec.page_number
            if sec_page is not None:
                pages.add(sec_page)
                
            for desc_id in descendants:
                desc = context.index.get_node(desc_id)
                if not desc:
                    continue
                    
                node_type = desc.node_type or "unknown"
                if node_type == "formula":
                    equations.append(desc_id)
                elif node_type == "table":
                    tables.append(desc_id)
                elif node_type == "picture":
                    figures.append(desc_id)
                elif node_type == "text":
                    paragraph_count += 1
                    text = desc.text or desc.orig_text or ""
                    word_count += len(text.split())
                    
                p = desc.page_number
                if p is not None:
                    pages.add(p)
                    
                if desc_id in ref_ns:
                    references.append(desc_id)
                    
            page_range = [min(pages), max(pages)] if pages else []
            
            data = {
                "section_id": sec_id,
                "title": title,
                "normalized_title": normalized_title,
                "section_level": len(path),
                "parent_section": parent_sec_id,
                "child_sections": child_sections,
                "page_range": page_range,
                "contained_node_ids": descendants,
                "contained_equations": equations,
                "contained_tables": tables,
                "contained_figures": figures,
                "contained_references": references,
                "paragraph_count": paragraph_count,
                "word_count": word_count,
                "section_path": path
            }
            
            registry.append(sec_id, data)
