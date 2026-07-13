import uuid
import re
from abc import ABC, abstractmethod
from typing import Dict, Any, List

from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class BaseEquationParser(ABC):
    @abstractmethod
    def parse(self, latex: str) -> Dict[str, Any]:
        pass

class SymPyEquationParser(BaseEquationParser):
    def parse(self, latex: str) -> Dict[str, Any]:
        result = {
            "parsed_symbols": [],
            "variable_metadata": {},
            "canonical_expression": latex.replace(" ", "").strip(),
            "ast_available": False,
            "parser_status": "PENDING",
            "parser_confidence": 0.0,
            "error_reason": None
        }
        
        try:
            import sympy
            from sympy.parsing.latex import parse_latex
            
            # Attempt to parse with sympy
            try:
                expr = parse_latex(latex)
                
                # Extract FreeSymbols
                symbols = list(expr.free_symbols)
                result["parsed_symbols"] = [str(s) for s in symbols]
                
                # Assign variable metadata
                for s in symbols:
                    result["variable_metadata"][str(s)] = {"assumptions": s.assumptions0}
                    
                result["canonical_expression"] = str(expr)
                result["ast_available"] = True
                result["parser_status"] = "SUCCESS"
                result["parser_confidence"] = 1.0
                return result
                
            except Exception as parse_e:
                result["parser_status"] = "ERROR"
                result["parser_confidence"] = 0.0
                result["error_reason"] = f"SymPy Parse Error: {str(parse_e)}"
                
        except ImportError:
            result["parser_status"] = "ERROR"
            result["parser_confidence"] = 0.0
            result["error_reason"] = "SymPy not installed"
            
        # Regex Fallback
        symbols = set()
        greek_letters = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta', 'iota', 'kappa', 'lambda', 'mu', 'nu', 'xi', 'omicron', 'pi', 'rho', 'sigma', 'tau', 'upsilon', 'phi', 'chi', 'psi', 'omega']
        
        for match in re.finditer(r'\b([a-zA-Z])\b(?!\\)', latex):
            symbols.add(match.group(1))
        for g in greek_letters:
            if f"\\{g}" in latex:
                symbols.add(f"\\{g}")
                
        result["parsed_symbols"] = list(symbols)
        if "=" in latex or "\\approx" in latex or "\\leq" in latex or "\\geq" in latex:
            result["parser_status"] = "PARTIAL"
            result["parser_confidence"] = 0.6
        else:
            result["parser_status"] = "PARTIAL"
            result["parser_confidence"] = 0.4
            
        return result

class MathSemanticsEnricher(BaseEnricher):
    """
    Stage 3C: Analyzes mathematical semantics of equations.
    """
    name = "math_semantics"
    version = "1.0.0"
    requires = ["data.equation.metadata"]
    provides = ["nlp.math_semantics"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.parser: BaseEquationParser = SymPyEquationParser()

    def classify_equation(self, latex: str, context_text: str) -> Dict[str, Any]:
        t = context_text.lower()
        l = latex.lower()
        
        # Advanced classifications
        if "hamiltonian" in t or "H = " in latex or "\\mathcal{h}" in l:
            return {"type": "Hamiltonian", "confidence": 0.9}
        if "schrödinger" in t or "schrodinger" in t or "\\psi" in l:
            return {"type": "Schrödinger Equation", "confidence": 0.8}
        if "maxwell" in t or "\\nabla \\times" in l:
            return {"type": "Maxwell Equation", "confidence": 0.8}
        if "wave equation" in t or "\\nabla^2" in l:
            return {"type": "Wave Equation", "confidence": 0.7}
        
        if "probability" in t or "distribution" in t or "p(" in l or "\\pr(" in l:
            return {"type": "Probability Distribution", "confidence": 0.8}
        if "loss" in t or "objective" in t or "cost" in t or "\\mathcal{l}" in l:
            if "cost" in t: return {"type": "Cost Function", "confidence": 0.8}
            if "objective" in t: return {"type": "Objective Function", "confidence": 0.8}
            return {"type": "Loss Function", "confidence": 0.8}
        
        if "update rule" in t or "gradient descent" in t or "t+1" in l:
            return {"type": "Update Rule", "confidence": 0.8}
        if "transition" in t or "markov" in t:
            return {"type": "Transition Function", "confidence": 0.7}
        if "recurrence" in t or "recursive" in t:
            return {"type": "Recurrence Relation", "confidence": 0.8}
            
        if "eigenvalue" in t or "eigenvector" in t or "ax=\\lambda x" in l:
            return {"type": "Eigenvalue Equation", "confidence": 0.9}
        if "matrix" in t and ("=" in l or "\\approx" in l):
            return {"type": "Matrix Equation", "confidence": 0.6}
        if "integral" in t or "\\int" in l:
            return {"type": "Integral Equation", "confidence": 0.7}
        if "differential" in t or "d/dx" in l or "\\partial" in l or "dt" in l:
            return {"type": "Differential Equation", "confidence": 0.7}
            
        if "constraint" in t or "subject to" in t or "\\leq" in l or "\\geq" in l or "<" in l or ">" in l:
            return {"type": "Constraint", "confidence": 0.8}
        if "identity" in t or "\\equiv" in l:
            return {"type": "Identity", "confidence": 0.8}
        if "define" in t or "definition" in t or ":=" in l:
            return {"type": "Definition", "confidence": 0.7}
            
        return {"type": "Unknown", "confidence": 0.3}

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        eq_ns = {}
        if context.registry_manager:
            e_reg = context.registry_manager.get_namespace("equation_enricher")
            eq_ns = e_reg.to_dict() if e_reg else {}
            
        for node_id, records in eq_ns.items():
            node = context.index.get_node(node_id)
            if not node: continue
            
            for rec in records:
                latex = node.latex or node.text or node.orig_text or ""
                if not latex: continue
                
                parent = context.index.get_parent(node_id)
                context_text = ""
                if parent:
                    siblings = context.index.children_map.get(parent.id, [])
                    for sib_id in siblings:
                        sib_node = context.index.get_node(sib_id)
                        if sib_node and (sib_node.text or sib_node.orig_text):
                            context_text += (sib_node.text or sib_node.orig_text) + " "
                            
                classification = self.classify_equation(latex, context_text)
                parse_result = self.parser.parse(latex)
                
                # Deterministic dependency extraction (heuristic placeholder)
                dependency_ids = []
                
                # Check for explicit equation number
                eq_number = rec.get("equation_number")
                
                existing_vars = rec.get("variables", [])
                all_symbols = list(set(parse_result["parsed_symbols"] + existing_vars))
                
                registry.append(node_id, {
                    "schema_version": "1.0",
                    "source_node_id": node_id,
                    "equation_number": eq_number,
                    "equation_type": classification["type"],
                    "symbols": all_symbols,
                    "variable_metadata": parse_result.get("variable_metadata", {}),
                    "parser_status": parse_result["parser_status"],
                    "parser_confidence": parse_result["parser_confidence"],
                    "canonical_expression": parse_result["canonical_expression"],
                    "ast_available": parse_result.get("ast_available", False),
                    "dependency_ids": dependency_ids,
                    "confidence": classification["confidence"]
                })
