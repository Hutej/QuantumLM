import re
from typing import Dict, Any, List
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class ReferenceEnricher(BaseEnricher):
    """
    Detects and resolves references such as 'Figure 1', 'Eq. (4)', 'Table I'.
    If a reference cannot be resolved to a specific node_id, it is recorded as unresolved.
    """
    name = "reference_enricher"
    version = "1.0.0"
    
    # Explicitly require captions and equation metadata to resolve targets correctly
    requires = ["data.vision.captions", "data.table.captions", "data.equation.metadata"] 
    provides = ["nlp.references"]

    # Precompile regex patterns
    REF_PATTERNS = [
        ("figure", re.compile(r'(?i)\b(?:Fig\.|Figure|Figs\.)\s+(\d+[a-zA-Z]?)')),
        ("table", re.compile(r'(?i)\b(?:Tab\.|Table|Tables)\s+([IVXLCDM\d]+)')),
        ("equation", re.compile(r'(?i)\b(?:Eq\.|Equation|Eqs\.)\s*\(?(\d+[a-zA-Z]*)\)?')),
        ("section", re.compile(r'(?i)\b(?:Sec\.|Section)\s+(\d+(?:\.\d+)*)')),
        ("appendix", re.compile(r'(?i)\b(?:App\.|Appendix)\s+([A-Z])'))
    ]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.resolution_index: Dict[str, Dict[str, str]] = {
            "figure": {},
            "table": {},
            "equation": {},
            "section": {},
            "appendix": {}
        }

    def initialize(self):
        """Reset the internal resolution index before running on a new document."""
        for k in self.resolution_index:
            self.resolution_index[k].clear()

    def _build_resolution_index(self, context: EnrichmentContext):
        """
        Builds the target index from upstream enrichers directly from the registry manager.
        """
        if context.registry_manager:
            caption_ns = context.registry_manager.get_namespace("caption_enricher")
            equation_ns = context.registry_manager.get_namespace("equation_enricher")
            
            # Ingest caption targets
            for target_id, data_list in caption_ns.to_dict().items():
                for data in data_list:
                    cap_type = data.get("caption_type")
                    cap_num = data.get("caption_number")
                    if cap_type and cap_num:
                        if cap_type not in self.resolution_index:
                            self.resolution_index[cap_type] = {}
                        self.resolution_index[cap_type][str(cap_num).lower()] = target_id
                        
            # Ingest equation targets
            for target_id, data_list in equation_ns.to_dict().items():
                for data in data_list:
                    eq_num = data.get("equation_number")
                    if eq_num:
                        self.resolution_index["equation"][str(eq_num).lower()] = target_id

        # Fallback structural scanning for sections and appendix (until SectionEnricher exists)
        for node in context.index.node_by_id.values():
            text = node.text or node.orig_text
            if not text:
                continue
                
            node_type = node.node_type or "unknown"
            text_clean = text.strip()
            
            if node_type == "section_header":
                sec_match = re.match(r'^(\d+(?:\.\d+)*)\.?\s+', text_clean)
                if sec_match:
                    self.resolution_index["section"][sec_match.group(1)] = node.id
                    
                app_match = re.match(r'(?i)^Appendix\s+([A-Z])', text_clean)
                if app_match:
                    self.resolution_index["appendix"][app_match.group(1).upper()] = node.id

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        """
        Traverses text nodes, matches reference patterns, attempts resolution,
        and writes records to the registry namespace.
        """
        self._build_resolution_index(context)
        
        for node_id, node in context.index.node_by_id.items():
            text = node.text or node.orig_text
            if not text:
                continue
                
            found_refs = []
            
            for ref_type, pattern in self.REF_PATTERNS:
                for match in pattern.finditer(text):
                    ref_label = match.group(1)
                    mention_text = match.group(0)
                    
                    # Normalize label for lookup
                    lookup_label = ref_label.lower() if ref_type in ("figure", "table", "equation") else (ref_label.upper() if ref_type == "appendix" else ref_label)
                    
                    target_node_id = None
                    if ref_type in self.resolution_index:
                        target_node_id = self.resolution_index[ref_type].get(lookup_label)
                    
                    found_refs.append({
                        "reference_type": ref_type,
                        "mention_text": mention_text,
                        "label": ref_label,
                        "resolved": target_node_id is not None,
                        "target_node_id": target_node_id
                    })
            
            if found_refs:
                # Store all found references for this node
                registry.append(node_id, {
                    "references": found_refs
                })
