#!/usr/bin/env python3
"""
QuantumLM Chunk Merge Utility

Responsible for seamlessly merging multiple DoclingDocument outputs 
(from chunked extraction) into one unified, logical document.

This preserves the reading order, hierarchy, and native Pydantic structures
while dynamically rewriting `cref` internal references to avoid collisions.
"""

from copy import deepcopy
from typing import List, Optional
import logging

from docling_core.types.doc.document import DoclingDocument, RefItem

def merge_docling_documents(docs: List[DoclingDocument]) -> Optional[DoclingDocument]:
    """
    Merges a list of sequential DoclingDocument chunks into a single document.
    """
    if not docs:
        return None
        
    if len(docs) == 1:
        return docs[0]
        
    logging.info(f"Merging {len(docs)} document chunks...")
    
    # Base document is a deepcopy of the first chunk
    merged = deepcopy(docs[0])
    
    for doc in docs[1:]:
        # 1. Establish index offsets for all arrays
        text_off = len(merged.texts)
        pic_off = len(merged.pictures)
        tab_off = len(merged.tables)
        grp_off = len(merged.groups)
        kv_off = len(merged.key_value_items)
        form_off = len(merged.form_items)
        field_reg_off = len(merged.field_regions)
        field_item_off = len(merged.field_items)
        
        # 2. Merge pages (page numbers should naturally remain distinct assuming 
        # chunks processed different page ranges)
        merged.pages.update(deepcopy(doc.pages))
        
        # 3. Helper function to rewrite an internal URI reference
        def rewrite_ref(ref: RefItem) -> RefItem:
            s = ref.cref
            if s.startswith("#/texts/"):
                idx = int(s.split("/")[-1])
                return RefItem(cref=f"#/texts/{idx + text_off}")
            if s.startswith("#/pictures/"):
                idx = int(s.split("/")[-1])
                return RefItem(cref=f"#/pictures/{idx + pic_off}")
            if s.startswith("#/tables/"):
                idx = int(s.split("/")[-1])
                return RefItem(cref=f"#/tables/{idx + tab_off}")
            if s.startswith("#/groups/"):
                idx = int(s.split("/")[-1])
                return RefItem(cref=f"#/groups/{idx + grp_off}")
            if s.startswith("#/key_value_items/"):
                idx = int(s.split("/")[-1])
                return RefItem(cref=f"#/key_value_items/{idx + kv_off}")
            if s.startswith("#/form_items/"):
                idx = int(s.split("/")[-1])
                return RefItem(cref=f"#/form_items/{idx + form_off}")
            if s.startswith("#/field_regions/"):
                idx = int(s.split("/")[-1])
                return RefItem(cref=f"#/field_regions/{idx + field_reg_off}")
            if s.startswith("#/field_items/"):
                idx = int(s.split("/")[-1])
                return RefItem(cref=f"#/field_items/{idx + field_item_off}")
            return ref
            
        # 4. Helper function to recursively fix nodes
        def fix_node(node):
            if hasattr(node, "self_ref"):
                s = getattr(node, "self_ref")
                if isinstance(s, str):
                    if s.startswith("#/texts/"):
                        idx = int(s.split("/")[-1])
                        node.self_ref = f"#/texts/{idx + text_off}"
                    elif s.startswith("#/pictures/"):
                        idx = int(s.split("/")[-1])
                        node.self_ref = f"#/pictures/{idx + pic_off}"
                    elif s.startswith("#/tables/"):
                        idx = int(s.split("/")[-1])
                        node.self_ref = f"#/tables/{idx + tab_off}"
                    elif s.startswith("#/groups/"):
                        idx = int(s.split("/")[-1])
                        node.self_ref = f"#/groups/{idx + grp_off}"
                        
            # Fix nested children (could be RefItem or full NodeItem)
            if hasattr(node, "children"):
                for i, child in enumerate(node.children):
                    if isinstance(child, RefItem):
                        node.children[i] = rewrite_ref(child)
                    else:
                        fix_node(child)
                        
            # Fix table cell references
            if hasattr(node, "table_cells"):
                for cell in node.table_cells:
                    if hasattr(cell, "ref") and cell.ref:
                        cell.ref = rewrite_ref(cell.ref)
                        
            # Fix parent references
            if hasattr(node, "parent") and node.parent is not None:
                if isinstance(node.parent, RefItem):
                    node.parent = rewrite_ref(node.parent)

        # 5. Deepcopy incoming lists
        new_texts = deepcopy(doc.texts)
        new_pics = deepcopy(doc.pictures)
        new_tabs = deepcopy(doc.tables)
        new_grps = deepcopy(doc.groups)
        new_kvs = deepcopy(doc.key_value_items)
        new_forms = deepcopy(doc.form_items)
        new_f_regs = deepcopy(doc.field_regions)
        new_f_items = deepcopy(doc.field_items)
        
        new_body_children = deepcopy(doc.body.children)
        new_furniture_children = deepcopy(doc.furniture.children)
        
        # 6. Apply fixes to incoming elements
        for lst in [new_texts, new_pics, new_tabs, new_grps, new_kvs, new_forms, new_f_regs, new_f_items]:
            for item in lst:
                fix_node(item)
                
        for i, child in enumerate(new_body_children):
            if isinstance(child, RefItem):
                new_body_children[i] = rewrite_ref(child)
            else:
                fix_node(child)
                
        for i, child in enumerate(new_furniture_children):
            if isinstance(child, RefItem):
                new_furniture_children[i] = rewrite_ref(child)
            else:
                fix_node(child)
                
        # 7. Append fixed elements to the base document
        merged.texts.extend(new_texts)
        merged.pictures.extend(new_pics)
        merged.tables.extend(new_tabs)
        merged.groups.extend(new_grps)
        merged.key_value_items.extend(new_kvs)
        merged.form_items.extend(new_forms)
        merged.field_regions.extend(new_f_regs)
        merged.field_items.extend(new_f_items)
        
        merged.body.children.extend(new_body_children)
        merged.furniture.children.extend(new_furniture_children)
        
    logging.info("Document chunk merge completed successfully.")
    return merged
