import re
from typing import Dict, Any, List, Set, Optional
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class EquationEnricher(BaseEnricher):
    """
    Enriches formula nodes by extracting equation identifiers, nearby context,
    and a heuristically parsed list of mathematical variables.
    Outputs structured metadata suitable for future Math Verification passes.
    """
    name = "equation_enricher"
    version = "1.0.0"
    requires = []
    provides = ["data.equation.metadata", "data.equation.variables"]

    GREEK_LETTERS = {
        "\\alpha", "\\beta", "\\gamma", "\\delta", "\\epsilon", "\\varepsilon", 
        "\\zeta", "\\eta", "\\theta", "\\vartheta", "\\iota", "\\kappa", 
        "\\lambda", "\\mu", "\\nu", "\\xi", "\\pi", "\\rho", "\\sigma", 
        "\\tau", "\\upsilon", "\\phi", "\\varphi", "\\chi", "\\psi", "\\omega", 
        "\\Gamma", "\\Delta", "\\Theta", "\\Lambda", "\\Xi", "\\Pi", 
        "\\Sigma", "\\Upsilon", "\\Phi", "\\Psi", "\\Omega"
    }

    KNOWN_FUNCTIONS = {
        "\\sin", "\\cos", "\\tan", "\\exp", "\\log", "\\ln", "\\det", 
        "\\lim", "\\min", "\\max", "\\sup", "\\inf", "\\arcsin", "\\arccos", 
        "\\arctan", "\\sinh", "\\cosh", "\\tanh"
    }

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)

    def _extract_number(self, text: str, latex: str) -> Optional[str]:
        # Try finding \tag{...} in LaTeX
        if latex:
            tag_match = re.search(r'\\tag\{([^}]+)\}', latex)
            if tag_match:
                return tag_match.group(1).strip()
        
        # Try finding (...) at the end of the text representation
        if text:
            text_clean = text.strip()
            num_match = re.search(r'\(([\d\.]+[a-zA-Z]*)\)$', text_clean)
            if num_match:
                return num_match.group(1).strip()
                
        return None

    def _extract_variables(self, latex: str) -> List[str]:
        if not latex:
            return []
            
        variables: Set[str] = set()
        
        # Remove known math functions
        for func in self.KNOWN_FUNCTIONS:
            latex = latex.replace(func, "")
            
        # Match greek letters with optional subscript/superscript
        # e.g., \alpha_i or \beta^2
        greek_pattern = r'(\\[a-zA-Z]+)(?:_([a-zA-Z0-9]+))?(?:\^([a-zA-Z0-9]+))?'
        for match in re.finditer(greek_pattern, latex):
            base = match.group(1)
            if base in self.GREEK_LETTERS:
                var = base
                if match.group(2): # Subscript
                    var += "_" + match.group(2)
                # We usually ignore superscript numbers for variable naming, but capture letters
                if match.group(3) and not match.group(3).isdigit():
                    var += "^" + match.group(3)
                variables.add(var)
                
        # Match latin letters with optional subscripts
        # e.g., x_i, E, m, c^2
        # Avoid matching letters inside commands like \frac{}{} or \text{}
        # We'll use a simple heuristic: remove all remaining commands first
        clean_latex = re.sub(r'\\[a-zA-Z]+', ' ', latex) 
        
        latin_pattern = r'\b([a-zA-Z])(?:_([a-zA-Z0-9]+))?\b'
        for match in re.finditer(latin_pattern, clean_latex):
            var = match.group(1)
            if match.group(2):
                var += "_" + match.group(2)
            variables.add(var)
            
        return sorted(list(variables))

    def _get_neighbors(self, context: EnrichmentContext, node_id: str) -> dict:
        prev_id, next_id = None, None
        parent = context.index.get_parent(node_id)
        if parent:
            parent_id = parent.id
            siblings = context.index.children_map.get(parent_id, [])
            try:
                idx = siblings.index(node_id)
                if idx > 0:
                    prev_id = siblings[idx - 1]
                if idx < len(siblings) - 1:
                    next_id = siblings[idx + 1]
            except ValueError:
                pass
        return {"prev": prev_id, "next": next_id, "parent": parent.id if parent else None}
        
    def _find_section(self, context: EnrichmentContext, node_id: str) -> Optional[str]:
        # Walk up to find something that looks like a section
        curr = context.index.get_parent(node_id)
        while curr:
            if curr.node_type and "section" in curr.node_type.lower():
                return curr.id
            curr = context.index.get_parent(curr.id)
        return None

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        formulas = context.get_nodes_by_type("formula")
        
        for formula in formulas:
            node_id = formula.id
            if not node_id:
                continue
                
            text = formula.text or formula.orig_text or ""
            latex = formula.latex or ""
            
            eq_number = self._extract_number(text, latex)
            variables = self._extract_variables(latex)
            
            neighbors = self._get_neighbors(context, node_id)
            section_id = self._find_section(context, node_id)
            
            # Formulate structured output
            data = {
                "equation_number": eq_number,
                "has_latex": bool(latex),
                "variables": variables,
                "context": {
                    "page_number": formula.page_number,
                    "prev_node_id": neighbors["prev"],
                    "next_node_id": neighbors["next"],
                    "parent_id": neighbors["parent"],
                    "section_id": section_id
                }
            }
            
            registry.append(node_id, data)
