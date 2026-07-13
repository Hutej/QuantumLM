from typing import List
from ..knowledge_unit import KnowledgeUnit

class SummaryBuilder:
    def build(self, ku: KnowledgeUnit) -> str:
        summary_parts = []
        
        # 1. Concept Name
        summary_parts.append(f"Concept: {ku.canonical_name}")
        
        # 2. Short Definition
        if ku.definitions:
            summary_parts.append(f"Definition: {ku.definitions[0].text_content}")
            
        # 3. Key Scientific Claims
        if ku.claims:
            claims_text = "\n".join([f"  - {c.text_content}" for c in ku.claims[:3]])
            summary_parts.append(f"Key Scientific Claims:\n{claims_text}")
            
        # 4. Important Equations
        if ku.equations:
            summary_parts.append(f"Important Equations: {len(ku.equations)} canonical equation(s)")
            
        # 5. Supporting Figures & Tables
        if ku.figures or ku.tables:
            f_str = f"{len(ku.figures)} Figure(s)" if ku.figures else ""
            t_str = f"{len(ku.tables)} Table(s)" if ku.tables else ""
            jf = " and ".join(filter(bool, [f_str, t_str]))
            summary_parts.append(f"Supporting Evidence: {jf}")
            
        # 6. Applications / Known Limitations (placeholder for future expansion based on claims context)
        
        return "\n\n".join(summary_parts)
