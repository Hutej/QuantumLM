from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import uuid

@dataclass
# Provenance tracking element
class ProvenancePointer:
    document_id: str
    node_id: str
    registry: str
    confidence: float

@dataclass
class ProvenanceItem:
    text_content: str
    item_type: str  # e.g., "equation", "definition", "claim", "table", "figure"
    source: ProvenancePointer
    additional_metadata: Dict[str, Any] = field(default_factory=dict)
    
@dataclass
class KnowledgeUnitQuality:
    coverage_score: float = 0.0
    confidence_score: float = 0.0
    completeness_score: float = 0.0
    definition_coverage: float = 0.0
    equation_coverage: float = 0.0
    figure_coverage: float = 0.0
    table_coverage: float = 0.0
    claim_coverage: float = 0.0
    citation_coverage: float = 0.0
    artifact_diversity: float = 0.0
    relationship_density: float = 0.0
    evidence_count: int = 0
    document_count: int = 0
    artifact_count: int = 0
    relationship_count: int = 0

@dataclass
class KnowledgeUnit:
    ku_id: str
    ku_type: str
    canonical_name: str
    schema_version: str = "1.0"
    aliases: List[str] = field(default_factory=list)
    summary: str = ""
    
    definitions: List[ProvenanceItem] = field(default_factory=list)
    claims: List[ProvenanceItem] = field(default_factory=list)
    equations: List[ProvenanceItem] = field(default_factory=list)
    tables: List[ProvenanceItem] = field(default_factory=list)
    figures: List[ProvenanceItem] = field(default_factory=list)
    
    citations: List[Dict[str, Any]] = field(default_factory=list)
    references: List[Dict[str, Any]] = field(default_factory=list)
    
    dependencies: List[str] = field(default_factory=list)
    related_units: List[str] = field(default_factory=list)
    
    confidence: float = 0.0
    quality: KnowledgeUnitQuality = field(default_factory=KnowledgeUnitQuality)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "ku_id": self.ku_id,
            "ku_type": self.ku_type,
            "canonical_name": self.canonical_name,
            "aliases": self.aliases,
            "summary": self.summary,
            "definitions": [self._item_to_dict(i) for i in self.definitions],
            "claims": [self._item_to_dict(i) for i in self.claims],
            "equations": [self._item_to_dict(i) for i in self.equations],
            "tables": [self._item_to_dict(i) for i in self.tables],
            "figures": [self._item_to_dict(i) for i in self.figures],
            "citations": self.citations,
            "references": self.references,
            "dependencies": self.dependencies,
            "related_units": self.related_units,
            "confidence": round(self.confidence, 4),
            "quality": self.quality.__dict__,
            "metadata": self.metadata,
            "schema_version": self.schema_version
        }
        
    def _item_to_dict(self, item: ProvenanceItem) -> Dict[str, Any]:
        return {
            "text_content": item.text_content,
            "item_type": item.item_type,
            "source": item.source.__dict__,
            "additional_metadata": item.additional_metadata
        }
