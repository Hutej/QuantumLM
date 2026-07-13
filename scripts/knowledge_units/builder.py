import uuid
from typing import Dict, Any, List

from .knowledge_unit import KnowledgeUnit
from .strategies import (
    ConfidenceBoundaryStrategy,
    QualityScorer,
    SummaryBuilder,
    RelationshipResolver,
    ProvenanceCollector,
    AbbreviationResolver
)

class KnowledgeUnitAssembler:
    def __init__(self):
        self.boundary_strategy = ConfidenceBoundaryStrategy()
        self.quality_scorer = QualityScorer()
        self.summary_builder = SummaryBuilder()
        self.resolver = RelationshipResolver()
        self.provenance = ProvenanceCollector()
        self.abbrev_resolver = AbbreviationResolver()

    def assemble(self, anchor_name: str, anchor_type: str, anchor_registry: str, context: Any, registries: Dict[str, Any]) -> KnowledgeUnit:
        doc_id = getattr(context, "document_id", "document_root")
        
        # Abbreviation expansion
        canonical_name, aliases = self.abbrev_resolver.resolve_canonical_name(anchor_name, registries)
        
        ku_id = str(uuid.uuid5(uuid.NAMESPACE_URL, canonical_name))
        
        # 1. Fetch entire cross_artifact_links graph for this doc
        graph = []
        links_ns = registries.get("cross_artifact_links", {})
        for recs in links_ns.values():
            for rec in recs:
                graph.extend(rec.get("edges", []))
                
        # 1b. Inject IS-A edges from semantic_refined (Stage 3B.5)
        is_a_edges = registries.get("is_a_edges", [])
        graph.extend(is_a_edges)
                
        # 2. Traverse Graph
        subgraph = self.boundary_strategy.traverse(anchor_name, graph)
        
        # 3. Create initial KU
        ku = KnowledgeUnit(
            ku_id=ku_id,
            ku_type=anchor_type,
            canonical_name=canonical_name,
            aliases=aliases
        )
        ku.metadata["anchor_source"] = anchor_registry
        
        # 4. Collect Provenance
        for edge in subgraph:
            src_id = edge.get("source_node_id")
            tgt_id = edge.get("target_node_id")
            src_type = edge.get("source_type")
            tgt_type = edge.get("target_type")
            
            # If the target is the anchor, collect the source
            if tgt_id == anchor_name:
                item = self.provenance.collect(src_id, src_type, registries, doc_id, context)
                self._add_to_ku(ku, item)
            
            # If the source is the anchor, collect the target
            elif src_id == anchor_name:
                item = self.provenance.collect(tgt_id, tgt_type, registries, doc_id, context)
                self._add_to_ku(ku, item)
                
            # If neither is the anchor (depth 2+), collect both
            else:
                item1 = self.provenance.collect(src_id, src_type, registries, doc_id, context)
                self._add_to_ku(ku, item1)
                item2 = self.provenance.collect(tgt_id, tgt_type, registries, doc_id, context)
                self._add_to_ku(ku, item2)
        
        # Deduplicate items
        self._dedup_items(ku)
        
        # 5. Build Summary
        ku.summary = self.summary_builder.build(ku)
        
        # 6. Resolve Dependencies
        ku.dependencies = self.resolver.resolve_dependencies(ku_id, subgraph)
        
        # 7. Score Quality
        ku.quality = self.quality_scorer.score(ku, subgraph)
        
        # 8. Set overall confidence
        ku.confidence = ku.quality.confidence_score
        
        return ku
        
    def _add_to_ku(self, ku: KnowledgeUnit, item: Any):
        if not item.text_content: return # Invalid or missing
        
        if item.item_type == "Definition":
            ku.definitions.append(item)
        elif item.item_type == "Claim":
            ku.claims.append(item)
        elif item.item_type == "Equation":
            ku.equations.append(item)
        elif item.item_type == "Figure":
            ku.figures.append(item)
        elif item.item_type == "Table":
            ku.tables.append(item)
            
    def _dedup_items(self, ku: KnowledgeUnit):
        def dedup(lst):
            seen = set()
            out = []
            for item in lst:
                key = f"{item.source.document_id}-{item.source.node_id}"
                if key not in seen:
                    seen.add(key)
                    out.append(item)
            return out
            
        ku.definitions = dedup(ku.definitions)
        ku.claims = dedup(ku.claims)
        ku.equations = dedup(ku.equations)
        ku.figures = dedup(ku.figures)
        ku.tables = dedup(ku.tables)
