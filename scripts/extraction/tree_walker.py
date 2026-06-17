"""
DoclingTreeWalker: Traverses the native DoclingDocument using iterate_items()
to build a hierarchical IRNode tree.

Uses verified Docling 2.102.1 APIs only:
- DocItemLabel enum for label comparison (never plain strings)
- iterate_items(root=...) for body and furniture traversal
- item.prov[0].bbox / item.prov[0].page_no for provenance
- item.text / item.orig for content
- item.export_to_markdown() on TableItem for structured table output
- isinstance() checks against concrete item types
"""
import uuid
import logging
from typing import Tuple, List

from docling_core.types.doc.labels import DocItemLabel
from docling_core.types.doc.document import (
    SectionHeaderItem,
    TextItem,
    TableItem,
    PictureItem,
    FormulaItem,
    ListItem,
    TitleItem,
    CodeItem,
)

from models.ir import IRNode


class DoclingTreeWalker:
    """Traverses the native DoclingDocument object model to build a hierarchical IR."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self._id_counter = 0

    def _generate_id(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}_{self._id_counter}_{uuid.uuid4().hex[:6]}"

    def _extract_bbox(self, item) -> list:
        """Extract bounding box from Docling provenance. Returns None if unavailable."""
        try:
            prov = getattr(item, 'prov', None)
            if prov and len(prov) > 0:
                bbox = prov[0].bbox
                if bbox is not None:
                    return [bbox.l, bbox.t, bbox.r, bbox.b]
        except (AttributeError, IndexError):
            pass
        return None

    def _extract_page(self, item) -> int:
        """Extract page number from Docling provenance. Returns None if unavailable."""
        try:
            prov = getattr(item, 'prov', None)
            if prov and len(prov) > 0:
                return prov[0].page_no
        except (AttributeError, IndexError):
            pass
        return None

    def _classify_node(self, item, label: DocItemLabel) -> str:
        """Map Docling label enum to normalized IR node_type string.
        Uses the enum's .value which is a lowercase string like 'section_header', 'formula', etc."""
        return str(label.value)

    def _build_node(self, item, level: int) -> IRNode:
        """Construct an IRNode from a Docling item using only verified APIs."""
        label = getattr(item, 'label', None)
        label_value = label.value if label else "unknown"
        node_type = self._classify_node(item, label) if label else "unknown"

        text = getattr(item, 'text', None)
        orig = getattr(item, 'orig', None)
        page = self._extract_page(item)
        bbox = self._extract_bbox(item)

        node = IRNode(
            id=self._generate_id("node"),
            node_type=node_type,
            parser_provenance="docling",
            page_number=page,
            bbox=bbox,
            text=text if text else None,
            orig_text=orig if orig else None,
            docling_label=label_value,
            level=level,
        )

        # Specialized handling by type
        if isinstance(item, FormulaItem):
            node.latex = text  # Docling stores LaTeX in .text for FormulaItem
            node.text = None   # Avoid duplicating LaTeX as plain text

        elif isinstance(item, TableItem):
            try:
                node.markdown = item.export_to_markdown()
            except Exception as e:
                self.logger.warning(f"Table markdown export failed: {e}")
                node.markdown = None
            node.text = None  # Tables are represented as markdown, not plain text

        elif isinstance(item, ListItem):
            marker = getattr(item, 'marker', None)
            enumerated = getattr(item, 'enumerated', None)
            if marker or enumerated is not None:
                node.metadata["marker"] = marker
                node.metadata["enumerated"] = enumerated

        return node

    def walk(self, docling_doc) -> Tuple[IRNode, List[IRNode]]:
        """Walk the DoclingDocument and produce (root_node, furniture_nodes).

        Uses iterate_items() for body traversal (reading order, hierarchy).
        Uses iterate_items(root=doc.furniture) for furniture traversal.
        """
        self.logger.info("Walking Docling native document tree...")
        self._id_counter = 0

        root = IRNode(id="root", node_type="document", parser_provenance="docling")
        furniture = []

        # --- Body traversal ---
        # iterate_items() yields (item, level) in reading order.
        # level indicates hierarchical depth. We use a stack to reconstruct
        # the parent-child tree: when a SectionHeader/Title appears, we pop
        # the stack back to the appropriate depth, then push the new section.

        stack = [root]  # stack[-1] is always the current parent

        try:
            body_items = list(docling_doc.iterate_items())
        except Exception as e:
            self.logger.error(f"iterate_items() failed: {e}")
            return root, furniture

        for item, level in body_items:
            label = getattr(item, 'label', None)
            if label is None:
                continue

            node = self._build_node(item, level)

            # Section headers and titles create new hierarchy levels
            if label in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE):
                # Pop stack until we find a parent at a shallower level
                while len(stack) > 1 and (stack[-1].level is not None and stack[-1].level >= level):
                    stack.pop()
                stack[-1].children.append(node)
                stack.append(node)
            else:
                # All other content attaches to the current deepest section
                stack[-1].children.append(node)

        # --- Furniture traversal ---
        try:
            furniture_items = list(docling_doc.iterate_items(root=docling_doc.furniture))
            for item, level in furniture_items:
                node = self._build_node(item, level)
                furniture.append(node)
        except Exception as e:
            self.logger.warning(f"Furniture traversal failed (non-critical): {e}")

        body_count = self._count_nodes(root)
        self.logger.info(f"Tree walk complete: {body_count} body nodes, {len(furniture)} furniture nodes")

        return root, furniture

    def _count_nodes(self, node: IRNode) -> int:
        """Recursively count all nodes in the tree."""
        count = len(node.children)
        for child in node.children:
            count += self._count_nodes(child)
        return count
