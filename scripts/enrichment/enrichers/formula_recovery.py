import re
from typing import Dict, Any, List, Optional
from ..core.enricher import BaseEnricher
from ..core.context import EnrichmentContext
from ..core.registry import EnrichmentNamespace

class BaseFormulaRecoveryStrategy:
    def recover(self, expression: str, math_semantics_rec: dict) -> Dict[str, Any]:
        raise NotImplementedError

class HeuristicFormulaRecoveryStrategy(BaseFormulaRecoveryStrategy):
    def __init__(self):
        self.greek_map = {
            r'\balpha\b': r'\alpha',
            r'\bbeta\b': r'\beta',
            r'\bgamma\b': r'\gamma',
            r'\bdelta\b': r'\delta',
            r'\bepsilon\b': r'\epsilon',
            r'\bzeta\b': r'\zeta',
            r'\beta\b': r'\eta',
            r'\btheta\b': r'\theta',
            r'\biota\b': r'\iota',
            r'\bkappa\b': r'\kappa',
            r'\blambda\b': r'\lambda',
            r'\bmu\b': r'\mu',
            r'\bnu\b': r'\nu',
            r'\bxi\b': r'\xi',
            r'\bpi\b': r'\pi',
            r'\brho\b': r'\rho',
            r'\bsigma\b': r'\sigma',
            r'\btau\b': r'\tau',
            r'\bupsilon\b': r'\upsilon',
            r'\bphi\b': r'\phi',
            r'\bchi\b': r'\chi',
            r'\bpsi\b': r'\psi',
            r'\bomega\b': r'\omega',
            r'\bGamma\b': r'\Gamma',
            r'\bDelta\b': r'\Delta',
            r'\bTheta\b': r'\Theta',
            r'\bLambda\b': r'\Lambda',
            r'\bXi\b': r'\Xi',
            r'\bPi\b': r'\Pi',
            r'\bSigma\b': r'\Sigma',
            r'\bUpsilon\b': r'\Upsilon',
            r'\bPhi\b': r'\Phi',
            r'\bPsi\b': r'\Psi',
            r'\bOmega\b': r'\Omega',
        }
        
        self.unicode_map = {
            'α': r'\alpha', 'β': r'\beta', 'γ': r'\gamma', 'δ': r'\delta',
            'ε': r'\epsilon', 'θ': r'\theta', 'λ': r'\lambda', 'μ': r'\mu',
            'π': r'\pi', 'σ': r'\sigma', 'τ': r'\tau', 'φ': r'\phi',
            'ψ': r'\psi', 'ω': r'\omega', 'Δ': r'\Delta', 'Σ': r'\Sigma',
            'Ω': r'\Omega', '±': r'\pm', '×': r'\times', '÷': r'\div',
            '≈': r'\approx', '≠': r'\neq', '≤': r'\leq', '≥': r'\geq',
            '∞': r'\infty', '∫': r'\int', '∂': r'\partial', '∇': r'\nabla'
        }
        
    def recover(self, expression: str, math_semantics_rec: dict) -> Dict[str, Any]:
        actions = []
        original = expression
        current = expression
        
        if not current:
            return {
                "recovered_expression": "",
                "recovery_actions": [],
                "unresolved_tokens": [],
                "symbol_mapping": {},
                "confidence": 0.0
            }
            
        # 1. Unicode Normalization
        for uni, latex in self.unicode_map.items():
            if uni in current:
                current = current.replace(uni, latex)
                actions.append(f"Replaced unicode '{uni}' with '{latex}'")
                
        # 2. Greek Text Normalization (only if not preceded by backslash)
        for text, latex in self.greek_map.items():
            # regex substitution
            pattern = r'(?<!\\)' + text
            new_expr, count = re.subn(pattern, lambda m: latex, current)
            if count > 0:
                current = new_expr
                actions.append(f"Replaced textual greek {text.replace(r'\\b', '')} with {latex}")
                
        # 3. Bracket Balancing
        open_b, close_b = current.count('{'), current.count('}')
        if open_b > close_b:
            current += '}' * (open_b - close_b)
            actions.append("Balanced missing closing brackets '}'")
            
        # 4. Spacing Normalization
        if "  " in current:
            current = re.sub(r' +', ' ', current).strip()
            actions.append("Normalized internal whitespace")
            
        # 5. Macro Normalization
        if r"\left" in current and r"\right" not in current:
            actions.append("Detected unmatched \\left macro (unresolved)")
            
        # OCR Fixes (heuristics: e.g., '0' instead of 'O' in math mode if surrounded by numbers)
        # Not overly aggressive to prevent destroying legitimate equations
        
        # Calculate confidence
        conf = 0.9 if not actions else 0.7
        
        return {
            "recovered_expression": current,
            "recovery_actions": actions,
            "unresolved_tokens": [],
            "symbol_mapping": {},
            "confidence": conf
        }

class FormulaRecoveryEnricher(BaseEnricher):
    """
    Recovers degraded mathematical expressions into clean LaTeX/canonical forms.
    """
    name = "formula_recovery"
    version = "1.0.0"
    requires = ["equation_enricher", "math_semantics", "concept_normalization", "scientific_claims", "section_enricher"]
    provides = ["formula_recovery"]

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.strategy = HeuristicFormulaRecoveryStrategy()

    def execute(self, context: EnrichmentContext, registry: EnrichmentNamespace) -> None:
        eq_ns = {}
        math_ns = {}
        
        if context.registry_manager:
            e_reg = context.registry_manager.get_namespace("equation_enricher")
            m_reg = context.registry_manager.get_namespace("math_semantics")
            eq_ns = e_reg.to_dict() if e_reg else {}
            math_ns = m_reg.to_dict() if m_reg else {}

        for node_id, records in eq_ns.items():
            node = context.index.get_node(node_id)
            if not node: continue
            
            raw_expr = node.latex or node.text or node.orig_text or ""
            
            # Lookup math_semantics context
            m_recs = math_ns.get(node_id, [])
            m_rec = m_recs[0] if m_recs else {}
            
            # Use canonical expression if available, else fallback to raw
            original_expr = m_rec.get("canonical_expression") or raw_expr
            
            recovery = self.strategy.recover(original_expr, m_rec)
            
            registry.append(node_id, {
                "schema_version": "1.0",
                "source_node_id": node_id,
                "original_expression": original_expr,
                "recovered_expression": recovery["recovered_expression"],
                "recovery_actions": recovery["recovery_actions"],
                "confidence": recovery["confidence"],
                "parser_notes": m_rec.get("parser_status", "UNKNOWN"),
                "unresolved_tokens": recovery["unresolved_tokens"],
                "symbol_mapping": recovery["symbol_mapping"],
                "recovery_strategy": "HeuristicFormulaRecoveryStrategy"
            })
