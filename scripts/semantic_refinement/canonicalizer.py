"""
Canonical Name Resolver for Stage 3B.5.

Simple format normalization (whitespace, casing).
No deduplication — that's DuplicateResolver's job.

Pipeline:
1. Strip extra whitespace
2. Title case all-lowercase names (preserves CamelCase/acronyms)

Complexity: O(C) where C = number of concepts.
"""

import string
from typing import Dict, Any, List


class CanonicalNameResolver:
    
    def resolve(self, concepts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for c in concepts:
            original = c.get("canonical_name", "")
            if not original:
                continue
                
            # Whitespace normalization
            cleaned = " ".join(original.split())
            
            # Title case only if entirely lowercase
            if cleaned.islower():
                cleaned = string.capwords(cleaned)
                
            if cleaned != original:
                c["canonical_name"] = cleaned
                c.setdefault("aliases", [])
                if original not in c["aliases"]:
                    c["aliases"].append(original)
                    
                prov = c.get("refinement_provenance", [])
                prov.append({
                    "step": "CanonicalNameResolver",
                    "original": original,
                    "transformation": cleaned,
                    "reason": "Format normalization",
                    "confidence": 1.0
                })
                c["refinement_provenance"] = prov[-10:]
                
        return concepts
