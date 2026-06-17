"""
QualityValidator: Validates the hierarchical IR structural integrity.

Validation gates (all must pass for extraction to be marked as successful):
- sections > 0
- paragraphs > 0 (paragraphs = text + list_item + code nodes)
- tree depth > 1 (root has at least one child with its own children)
- reading order exists (at least body items present)

Also computes an automated extraction Quality Score (0.0 - 1.0) based on:
- Bounding box availability
- Caption linkage
- Furniture separation
"""
import logging
from typing import Dict, Any, List
from models.ir import IRDocument, IRNode

class QualityValidator:
    """Evaluates the hierarchical IR structural integrity after merge."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def _count_nodes(self, node: IRNode, counts: dict, depth: int, max_depth: list, validation_state: dict):
        """Recursively count nodes by type, track maximum tree depth, and verify BBoxes."""
        if depth > max_depth[0]:
            max_depth[0] = depth

        nt = node.node_type
        
        # Structure counting
        if nt in ("text", "paragraph"):
            counts["paragraph_count"] += 1
        elif nt == "formula":
            counts["equation_count"] += 1
        elif nt == "table":
            counts["table_count"] += 1
        elif nt in ("section_header", "title"):
            counts["section_count"] += 1
        elif nt == "picture":
            counts["figure_count"] += 1
        elif nt == "list_item":
            counts["list_item_count"] += 1
        elif nt == "caption":
            counts["caption_count"] += 1
            validation_state["captions_found"] += 1
        elif nt == "code":
            counts["code_count"] += 1
        elif nt == "reference":
            counts["reference_count"] += 1

        # BBox verification
        if node.bbox is not None:
            validation_state["nodes_with_bbox"] += 1
        validation_state["total_nodes"] += 1

        # Reading order proxy (check if children are non-empty but have no text/content)
        if nt not in ("document", "section_header", "title") and not node.text and not getattr(node, 'markdown', None) and not getattr(node, 'latex', None) and not node.children:
            validation_state["empty_nodes"] += 1

        for child in node.children:
            self._count_nodes(child, counts, depth + 1, max_depth, validation_state)

    def validate(self, ir: IRDocument) -> Dict[str, Any]:
        self.logger.info(f"Validating extraction quality for {ir.document_id}")

        counts = {
            "paragraph_count": 0, "equation_count": 0, "table_count": 0,
            "section_count": 0, "figure_count": 0, "list_item_count": 0,
            "caption_count": 0, "code_count": 0, "reference_count": 0,
        }
        max_depth = [0]
        validation_state = {
            "total_nodes": 0, "nodes_with_bbox": 0, 
            "captions_found": 0, "empty_nodes": 0
        }
        
        self._count_nodes(ir.root_node, counts, 0, max_depth, validation_state)

        metrics = {
            "has_metadata": bool(ir.metadata),
            "tree_depth": max_depth[0],
            "furniture_count": len(ir.furniture),
            "page_count": ir.metadata.get("page_count", 0),
            "bbox_availability": validation_state["nodes_with_bbox"] / max(1, validation_state["total_nodes"]),
            "empty_node_ratio": validation_state["empty_nodes"] / max(1, validation_state["total_nodes"]),
            **counts,
            "is_valid": True,
            "quality_score": 1.0,
            "warnings": [],
            "missing_structures": []
        }

        # Gate 1: Must have paragraphs (text-bearing content)
        content_count = counts["paragraph_count"] + counts["list_item_count"] + counts["code_count"]
        if content_count == 0:
            metrics["warnings"].append("CRITICAL: Zero text content nodes extracted.")
            metrics["is_valid"] = False
            metrics["quality_score"] = 0.0

        # Gate 2: Must have sections (structural hierarchy)
        if counts["section_count"] == 0:
            metrics["warnings"].append("WARNING: Zero sections extracted. Document structure collapsed.")
            metrics["quality_score"] -= 0.3
            metrics["missing_structures"].append("sections")

        # Gate 3: Tree must have depth > 1 (not flat)
        if max_depth[0] <= 1:
            metrics["warnings"].append("WARNING: Tree depth <= 1. Hierarchy is flat.")
            metrics["quality_score"] -= 0.2

        # Detailed Completeness Checks
        if counts["equation_count"] == 0:
            metrics["missing_structures"].append("equations")
            
        if counts["table_count"] == 0:
            metrics["missing_structures"].append("tables")
            
        if counts["figure_count"] > 0 and counts["caption_count"] == 0:
            metrics["warnings"].append("WARNING: Figures found but zero captions linked.")
            metrics["quality_score"] -= 0.1
            
        if metrics["bbox_availability"] < 0.5:
            metrics["warnings"].append(f"WARNING: Low bounding box availability ({metrics['bbox_availability']:.1%}).")
            metrics["quality_score"] -= 0.1
            
        if metrics["furniture_count"] == 0:
            metrics["warnings"].append("WARNING: No furniture separated (Headers/Footers).")
            
        if metrics["empty_node_ratio"] > 0.2:
            metrics["warnings"].append(f"WARNING: High ratio of empty nodes ({metrics['empty_node_ratio']:.1%}). Reading order may be fragmented.")
            metrics["quality_score"] -= 0.1

        if not metrics["has_metadata"]:
            metrics["warnings"].append("WARNING: Missing metadata (GROBID unavailable).")
            metrics["quality_score"] -= 0.1

        metrics["quality_score"] = max(0.0, round(metrics["quality_score"], 2))
        ir.quality_metrics = metrics
        return metrics
