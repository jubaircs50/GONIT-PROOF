"""GONIT-PROOF v2.1: Precision-Hardened Neuro-Symbolic Verifier for Bengali Math.

Upgrades from v2 -> v2.1 (driven by systematic error audit on Bangla-Math):
1. Clause splitting before '=' extraction: splits on ',', ';', '\implies', 'and',
   'to', 'remainder', etc., eliminating prose-gap implicit multiplication bugs.
2. Native LaTeX function support: \lfloor...\rfloor -> floor(...),
   \lceil...\rceil -> ceiling(...), \binom{n}{k} -> binomial(n, k).
3. Multi-variable definitions (e.g., n = a^2 - b^2) classified as
   TRACKED_DEFINITION instead of false ALGEBRAIC_IDENTITY_ERROR.
4. Solution-set disjointness check: only flags ALGEBRAIC_STEP_DRIFT when
   prev_sols.isdisjoint(curr_sols), fixing valid implications like p=5 -> p^2=25.
5. Subscript/sequence guard (a_n, h_1, AB) to prevent corrupted variable parsing.
6. Built-in 3-way ablation (v1 vs v2 vs v2.1), Kaggle GPU LLM-as-a-Judge &
   Best-of-N experiment runner, and LaTeX table exporter.
"""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
BANGLA_VAR_MAP = {"ক": "k", "খ": "m", "গ": "g", "ঘ": "h"}

ALLOWED_SYMBOLS = {
    name: sp.Symbol(name, real=True)
    for name in ["x", "y", "z", "b", "c", "n", "m", "p", "q", "r", "t", "k", "g", "h", "u", "v", "w"]
}
# Note: 'a' is included only when not used as an English article (guarded during extraction)
ALLOWED_SYMBOLS["a"] = sp.Symbol("a", real=True)

SAFE_SYMPY_LOCALS = {
    **ALLOWED_SYMBOLS,
    "sqrt": sp.sqrt,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "binomial": sp.binomial,
    "Rational": sp.Rational,
    "pi": sp.pi,
    "abs": sp.Abs,
}
SYMPY_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

# Prose words that act as hard boundaries so numbers/vars never glue across them
CLAUSE_SPLIT_PATTERN = re.compile(
    r"(?:,|;|\\implies|\\Rightarrow|\\iff|\\rightarrow|\\therefore|=>|->|"
    r"\b(?:and|or|to|from|where|with|remainder|rem|mod|for|is|are|was|were|be|that|then|thus|so|hence|gives|giving|since|when|if|the|this|each|per)\b|"
    r"(?:এবং|ও|বা|অতএব|সুতরাং|তাই|অর্থাৎ|হলে|থেকে|পর্যন্ত|ভাগশেষ))",
    flags=re.IGNORECASE,
)


def normalize_math_text(value: Any) -> str:
    """Normalize Bengali digits, isolated Bengali variables, and LaTeX constructs."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).translate(BANGLA_DIGITS)
    replacements = {
        "×": "*", "✕": "*", "·": "*", "⋅": "*", "÷": "/",
        "−": "-", "–": "-", "—": "-", "﹣": "-",
        "＝": "=", "≡": "=",
        "\u00a0": " ", "٫": ".",
        "²": "**2", "³": "**3", "⁴": "**4",
        "√": "sqrt",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Do not treat approximate equality '≈' as exact equality
    text = text.replace("≈", " __APPROX__ ")

    # LaTeX operators & spacing
    text = re.sub(r"\\(?:times|cdot|ast)", "*", text)
    text = re.sub(r"\\(?:div)", "/", text)
    text = re.sub(r"\\(?:left|right|displaystyle)\b", "", text)
    text = re.sub(r"\\(?:,|;|!|quad|qquad)", " ", text)
    text = re.sub(r"\\text\{([^{}]*)\}", r" \1 ", text)
    text = text.replace(r"\[", " ").replace(r"\]", " ")
    text = text.replace(r"\(", " ").replace(r"\)", " ")
    text = text.replace("$", " ")

    # LaTeX floor, ceiling, binomial, sqrt, frac
    text = re.sub(r"\\lfloor(.*?)\\rfloor", r"floor(\1)", text)
    text = re.sub(r"\\lceil(.*?)\\rceil", r"ceiling(\1)", text)

    binom_pat = re.compile(r"\\(?:binom|dbinom|tbinom)\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    sqrt_pat = re.compile(r"\\sqrt\s*\{([^{}]+)\}")
    frac_pat = re.compile(r"\\(?:frac|dfrac|tfrac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    for _ in range(8):
        new_text = binom_pat.sub(r"binomial(\1, \2)", text)
        new_text = sqrt_pat.sub(r"sqrt(\1)", new_text)
        new_text = frac_pat.sub(r"(\1)/(\2)", new_text)
        if new_text == text:
            break
        text = new_text

    text = re.sub(r"sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", text)

    for bn_var, ascii_var in BANGLA_VAR_MAP.items():
        text = re.sub(rf"(?<![\u0980-\u09FF]){bn_var}(?![\u0980-\u09FF])", ascii_var, text)

    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|শতাংশ)", r"(\1/100)", text)
    text = re.sub(r"([\d)])\s*এর\s*([\d(])", r"\1 * \2", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", r"(\1/\2)", text)
    return text


# ---------------------------------------------------------------------------
# v1 Baseline (AST Arithmetic Only)
# ---------------------------------------------------------------------------
class UnsafeExpression(ValueError):
    pass


class _SafeArithmetic(ast.NodeVisitor):
    MAX_POWER = 12
    MAX_ABS_VALUE = 10**18

    def visit_Expression(self, node: ast.Expression) -> Fraction:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Fraction:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpression("Only numeric constants allowed")
        return Fraction(Decimal(str(node.value)))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Fraction:
        v = self.visit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.USub):
            return -v
        raise UnsafeExpression("Unsupported unary op")

    def visit_BinOp(self, node: ast.BinOp) -> Fraction:
        left, right = self.visit(node.left), self.visit(node.right)
        if isinstance(node.op, ast.Add):
            out = left + right
        elif isinstance(node.op, ast.Sub):
            out = left - right
        elif isinstance(node.op, ast.Mult):
            out = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero")
            out = left / right
        elif isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > self.MAX_POWER:
                raise UnsafeExpression("Exponent out of range")
            if left == 0 and right < 0:
                raise ZeroDivisionError("Zero to negative power")
            out = left ** right.numerator
        elif isinstance(node.op, ast.Mod):
            if left.denominator != 1 or right.denominator != 1 or right == 0:
                raise UnsafeExpression("Invalid modulo")
            out = Fraction(left.numerator % right.numerator, 1)
        else:
            raise UnsafeExpression("Unsupported binary op")
        if abs(out) > self.MAX_ABS_VALUE:
            raise UnsafeExpression("Result exceeds limit")
        return out

    def generic_visit(self, node: ast.AST) -> Any:
        raise UnsafeExpression(f"Unsupported syntax: {type(node).__name__}")


def evaluate_arithmetic_v1(expression: str) -> Fraction:
    expr = normalize_math_text(expression).strip().replace("^", "**")
    expr = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", expr)
    expr = re.sub(r"(?<=\d)\s*\(", "*(", expr)
    expr = re.sub(r"\)\s*(?=\d)", ")*", expr)
    expr = re.sub(r"\)\s*(?=\()", ")*", expr)
    expr = expr.strip().rstrip(".,;:")
    if not expr or not re.fullmatch(r"[0-9\s()+\-*/%.]*", expr):
        raise UnsafeExpression("Unsupported chars for v1")
    tree = ast.parse(expr, mode="eval")
    return _SafeArithmetic().visit(tree)


def verify_solution_v1(solution_text: Any) -> dict[str, Any]:
    text = normalize_math_text(solution_text)
    lines = re.split(r"[\n\r]+|(?<=[।;])\s*", text)
    num_pat = re.compile(r"[0-9(][0-9\s.,+\-*/^()]*")
    correct = incorrect = 0
    for raw_line in lines:
        line = raw_line.strip()
        for eq_match in re.finditer(r"(?<![<>=!])=(?!=)", line):
            l_clean = re.sub(r"[^0-9\s()+\-*/^.,]", " ", line[:eq_match.start()])
            r_clean = re.sub(r"[^0-9\s()+\-*/^.,]", " ", line[eq_match.end():])
            lm = list(num_pat.finditer(l_clean))
            rm = num_pat.search(r_clean)
            if not lm or not rm:
                continue
            try:
                if evaluate_arithmetic_v1(lm[-1].group(0)) == evaluate_arithmetic_v1(rm.group(0)):
                    correct += 1
                else:
                    incorrect += 1
            except Exception:
                pass
    parsed = correct + incorrect
    return {
        "v1_parsed_count": parsed,
        "v1_incorrect_count": incorrect,
    }


# ---------------------------------------------------------------------------
# v2.1 Precision-Hardened Symbolic Engine
# ---------------------------------------------------------------------------
PROTECTED_FUNCS = ("sqrt", "floor", "ceiling", "binomial")


def _clean_expr_str(expr: str) -> str:
    expr = expr.strip().rstrip(".,;:")
    # Remove thousands separators only when NOT inside binomial(a, b)
    if "binomial" not in expr:
        expr = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", expr)
    while expr.startswith("(") and expr.count("(") > expr.count(")"):
        expr = expr[1:].strip()
    while expr.endswith(")") and expr.count(")") > expr.count("("):
        expr = expr[:-1].strip()
    return expr.strip()


def _extract_contiguous_math(side_text: str, from_right: bool) -> str | None:
    """Extract only the contiguous math expression directly touching '=' without gluing across prose."""
    # Reject subscripted sequences (a_n, x_1) or multi-letter geometry segments (AB, BI)
    # by turning them into hard boundary markers
    s = side_text
    # Guard English article 'a' followed by an English word (e.g., 'a valid', 'a solution')
    s = re.sub(r"\ba\s+[a-zA-Z]{2,}\b", " | ", s)
    # Replace subscripted tokens (a_n, h_1) and uppercase multi-letter geometry names (AB, ABC) with boundary
    s = re.sub(r"\b[a-zA-Z]+_[a-zA-Z0-9{}]+\b", " | ", s)
    s = re.sub(r"\b[A-Z]{2,}\b", " | ", s)
    # Protect supported function names
    for fn in PROTECTED_FUNCS:
        s = s.replace(fn, f"__FN_{fn.upper()}__")
    # Replace remaining prose words (Bengali or 2+ letter English) with hard boundary '|'
    s = re.sub(r"[\u0980-\u09FF]+", " | ", s)
    s = re.sub(r"\b(?!__FN_)[a-zA-Z]{2,}\b", " | ", s)
    # Restore function names
    for fn in PROTECTED_FUNCS:
        s = s.replace(f"__FN_{fn.upper()}__", fn)
    # Split on hard boundaries and pick the fragment directly adjacent to '='
    parts = [p.strip() for p in s.split("|") if p.strip()]
    if not parts:
        return None
    cand = parts[-1] if from_right else parts[0]
    cand = _clean_expr_str(cand)
    # Reject two space-separated standalone numbers (e.g., "203   9") which indicate prose separation
    if re.search(r"\d\s{2,}\d", cand) or re.search(r"\d\s+\d", cand):
        return None
    # Reject lone variable next to a number separated by multiple spaces
    if re.search(r"[0-9a-zA-Z]\s{2,}[0-9a-zA-Z]", cand):
        return None
    if not cand or not re.search(r"[0-9a-zA-Z]", cand):
        return None
    return cand


def parse_sympy_safe(expr_str: str) -> sp.Expr:
    expr_str = _clean_expr_str(expr_str)
    if not expr_str or len(expr_str) > 160:
        raise UnsafeExpression("Empty or overly long expression")
    if "," in expr_str and "binomial(" not in expr_str:
        raise UnsafeExpression("Unexpected comma outside binomial()")
    if re.search(r"__|import|lambda|eval|exec", expr_str):
        raise UnsafeExpression("Disallowed token")
    for tok in re.findall(r"[a-zA-Z_]+", expr_str):
        if tok not in SAFE_SYMPY_LOCALS:
            raise UnsafeExpression(f"Unsupported identifier: {tok}")
    try:
        parsed = parse_expr(
            expr_str,
            local_dict=SAFE_SYMPY_LOCALS,
            transformations=SYMPY_TRANSFORMS,
            evaluate=True,
        )
    except Exception as exc:
        raise UnsafeExpression(f"SymPy parse failed: {exc}") from exc
    if not isinstance(parsed, sp.Expr):
        raise UnsafeExpression(f"Not a scalar SymPy expression: {type(parsed).__name__}")
    if parsed.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise ZeroDivisionError("Undefined/infinity value")
    return parsed


@dataclass
class StepCheckV21:
    line_number: int
    source_line: str
    left_expression: str
    right_expression: str
    left_value: str | None
    right_value: str | None
    check_kind: str
    status: str      # CORRECT | INCORRECT | TRACKED_EQUATION | TRACKED_DEFINITION | UNPARSEABLE
    error_type: str  # NONE | ARITHMETIC_ERROR | ALGEBRAIC_IDENTITY_ERROR | ALGEBRAIC_STEP_DRIFT | PARSE_ERROR
    reason: str


def _solve_single_var(lhs: sp.Expr, rhs: sp.Expr) -> tuple[str | None, set[sp.Expr] | None]:
    free_syms = sorted(list((lhs - rhs).free_symbols), key=lambda s: s.name)
    if len(free_syms) != 1:
        return None, None
    sym = free_syms[0]
    try:
        sols = sp.solve(sp.Eq(lhs, rhs), sym)
        clean = {sp.nsimplify(s) for s in sols if s.is_real is not False}
        return sym.name, (clean if clean else None)
    except Exception:
        return sym.name, None


def extract_final_number(text: Any) -> float | None:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return None
    norm = normalize_math_text(text)
    ans_match = re.search(r"(?:উত্তর|answer|সুতরাং)\s*[:ঃ=\-]?\s*([^\n।]+)", norm, flags=re.IGNORECASE)
    target = ans_match.group(1) if ans_match else norm
    nums = re.findall(r"-?\d+(?:\.\d+)?", target.replace(",", ""))
    if not nums:
        nums = re.findall(r"-?\d+(?:\.\d+)?", norm.replace(",", ""))
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def verify_solution_v21(
    solution_text: Any,
    reference_answer: Any = None,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Precision-hardened SymPy symbolic + multi-step algebraic verifier (v2.1)."""
    text = normalize_math_text(solution_text)
    lines = re.split(r"[\n\r]+|(?<=[।;])\s*", text)
    checks: list[StepCheckV21] = []
    active_var_solutions: dict[str, set[sp.Expr]] = {}

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        line = re.sub(r"^\s*(?:(?:step|ধাপ)\s*)?\d+\s*[:)]\s*", "", line, flags=re.IGNORECASE)
        line = re.sub(r"^\s*\d+\s*[.)]\s+", "", line)
        if not line or "__APPROX__" in line or re.search(r"\b(?:remainder|mod|pmod)\b|ভাগশেষ|\\equiv", line, flags=re.IGNORECASE):
            continue

        # Protect commas inside binomial(a, b) before splitting on clause commas
        safe_line = re.sub(r"binomial\(([^,()]+),\s*([^,()]+)\)", r"binomial(\1__BINOM_COMMA__\2)", line)
        clauses = [c.replace("__BINOM_COMMA__", ", ").strip() for c in CLAUSE_SPLIT_PATTERN.split(safe_line) if c.strip()]
        for clause in clauses:
            equals = list(re.finditer(r"(?<![<>=!])=(?!=)", clause))
            if not equals:
                continue

            segments = []
            for idx in range(len(equals) + 1):
                start = 0 if idx == 0 else equals[idx - 1].end()
                end = equals[idx].start() if idx < len(equals) else len(clause)
                segments.append(clause[start:end])

            for pair_idx in range(len(segments) - 1):
                left_expr_str = _extract_contiguous_math(segments[pair_idx], from_right=True)
                right_expr_str = _extract_contiguous_math(segments[pair_idx + 1], from_right=False)
                if not left_expr_str or not right_expr_str:
                    continue
                if "?" in left_expr_str or "?" in right_expr_str:
                    continue

                try:
                    lhs = parse_sympy_safe(left_expr_str)
                    rhs = parse_sympy_safe(right_expr_str)
                    diff = sp.simplify(lhs - rhs)
                    lhs_syms = lhs.free_symbols
                    rhs_syms = rhs.free_symbols
                    all_syms = lhs_syms | rhs_syms

                    # Case 1: Pure numeric / exact evaluation (arithmetic, fractions, floor, binomial, roots)
                    if not all_syms:
                        exact_same = bool(diff == 0)
                        if not exact_same:
                            try:
                                exact_same = abs(complex(diff.evalf())) <= tolerance
                            except Exception:
                                exact_same = False
                        if exact_same:
                            checks.append(StepCheckV21(
                                line_number, clause, left_expr_str, right_expr_str,
                                str(sp.simplify(lhs)), str(sp.simplify(rhs)),
                                "ARITHMETIC", "CORRECT", "NONE",
                                "Exact numeric/symbolic equality verified",
                            ))
                        else:
                            checks.append(StepCheckV21(
                                line_number, clause, left_expr_str, right_expr_str,
                                str(sp.simplify(lhs)), str(sp.simplify(rhs)),
                                "ARITHMETIC", "INCORRECT", "ARITHMETIC_ERROR",
                                f"Numeric mismatch: {sp.simplify(lhs)} != {sp.simplify(rhs)}",
                            ))
                    else:
                        # Case 2: Symbolic expression
                        if diff == 0:
                            checks.append(StepCheckV21(
                                line_number, clause, left_expr_str, right_expr_str,
                                str(lhs), str(rhs),
                                "SYMBOLIC_IDENTITY", "CORRECT", "NONE",
                                "Algebraically equivalent expressions",
                            ))
                        elif len(all_syms) == 1:
                            var_name, sol_set = _solve_single_var(lhs, rhs)
                            if var_name and sol_set is not None:
                                if var_name not in active_var_solutions:
                                    active_var_solutions[var_name] = sol_set
                                    checks.append(StepCheckV21(
                                        line_number, clause, left_expr_str, right_expr_str,
                                        str(lhs), str(rhs),
                                        "ALGEBRAIC_EQUATION", "TRACKED_EQUATION", "NONE",
                                        f"Initialized constraint for {var_name}: {sol_set}",
                                    ))
                                else:
                                    prev = active_var_solutions[var_name]
                                    # Valid if solution sets overlap (allows p=5 -> p^2=25 and 2x=6 -> x=3)
                                    if not prev.isdisjoint(sol_set):
                                        active_var_solutions[var_name] = prev.intersection(sol_set) or sol_set
                                        checks.append(StepCheckV21(
                                            line_number, clause, left_expr_str, right_expr_str,
                                            str(lhs), str(rhs),
                                            "ALGEBRAIC_EQUATION", "CORRECT", "NONE",
                                            f"Consistent algebraic step for {var_name}",
                                        ))
                                    else:
                                        checks.append(StepCheckV21(
                                            line_number, clause, left_expr_str, right_expr_str,
                                            str(lhs), str(rhs),
                                            "ALGEBRAIC_EQUATION", "INCORRECT", "ALGEBRAIC_STEP_DRIFT",
                                            f"Disjoint solution sets for {var_name}: {prev} vs {sol_set}",
                                        ))
                            else:
                                # Single-variable contradiction like x + 2 = x + 5
                                checks.append(StepCheckV21(
                                    line_number, clause, left_expr_str, right_expr_str,
                                    str(lhs), str(rhs),
                                    "SYMBOLIC_IDENTITY", "INCORRECT", "ALGEBRAIC_IDENTITY_ERROR",
                                    f"Unsolvable single-variable contradiction: diff = {diff}",
                                ))
                        else:
                            # Multi-variable: if LHS and RHS share exact same non-empty variable set AND neither is a lone symbol,
                            # check for broken algebraic expansion like (a+b)^2 = a^2 + b^2
                            if lhs_syms == rhs_syms and not isinstance(lhs, sp.Symbol) and not isinstance(rhs, sp.Symbol):
                                # Only flag if both sides are polynomials of degree >= 2 (classic identity expansion errors)
                                try:
                                    p_l = sp.Poly(lhs)
                                    p_r = sp.Poly(rhs)
                                    if p_l.total_degree() >= 2 and p_r.total_degree() >= 2 and p_l.total_degree() == p_r.total_degree():
                                        checks.append(StepCheckV21(
                                            line_number, clause, left_expr_str, right_expr_str,
                                            str(lhs), str(rhs),
                                            "SYMBOLIC_IDENTITY", "INCORRECT", "ALGEBRAIC_IDENTITY_ERROR",
                                            f"Non-equivalent polynomial identity: diff = {diff}",
                                        ))
                                    else:
                                        checks.append(StepCheckV21(
                                            line_number, clause, left_expr_str, right_expr_str,
                                            str(lhs), str(rhs),
                                            "MULTI_VAR_RELATION", "TRACKED_DEFINITION", "NONE",
                                            "Multi-variable relation/equation (not flagged as identity error)",
                                        ))
                                except Exception:
                                    checks.append(StepCheckV21(
                                        line_number, clause, left_expr_str, right_expr_str,
                                        str(lhs), str(rhs),
                                        "MULTI_VAR_RELATION", "TRACKED_DEFINITION", "NONE",
                                        "Multi-variable relation/definition",
                                    ))
                            else:
                                # Definition such as n = a^2 - b^2
                                checks.append(StepCheckV21(
                                    line_number, clause, left_expr_str, right_expr_str,
                                    str(lhs), str(rhs),
                                    "MULTI_VAR_RELATION", "TRACKED_DEFINITION", "NONE",
                                    "Variable definition or multi-variable constraint",
                                ))
                except Exception as exc:
                    checks.append(StepCheckV21(
                        line_number, clause, left_expr_str, right_expr_str,
                        None, None, "UNPARSEABLE", "UNPARSEABLE", "PARSE_ERROR", str(exc),
                    ))

    correct = sum(c.status in ("CORRECT", "TRACKED_EQUATION", "TRACKED_DEFINITION") for c in checks)
    incorrect = sum(c.status == "INCORRECT" for c in checks)
    unparseable = sum(c.status == "UNPARSEABLE" for c in checks)
    parsed = correct + incorrect

    extracted_final = extract_final_number(solution_text)
    ref_num = extract_final_number(reference_answer) if reference_answer is not None else None
    final_answer_match = None
    if extracted_final is not None and ref_num is not None:
        final_answer_match = abs(extracted_final - ref_num) <= tolerance

    rawr = bool(final_answer_match is True and incorrect > 0)
    if rawr:
        row_status = "RIGHT_ANSWER_WRONG_REASONING"
    elif incorrect > 0:
        row_status = "HAS_STEP_ERROR"
    elif parsed > 0:
        row_status = "ALL_PARSED_STEPS_VALID"
    else:
        row_status = "NO_CHECKABLE_STEP_FOUND"

    error_types = sorted({c.error_type for c in checks if c.status == "INCORRECT"})
    return {
        "equation_count": len(checks),
        "parsed_equation_count": parsed,
        "correct_equation_count": correct,
        "incorrect_equation_count": incorrect,
        "unparseable_equation_count": unparseable,
        "extracted_final_answer": extracted_final,
        "reference_final_answer": ref_num,
        "final_answer_match": final_answer_match,
        "right_answer_wrong_reasoning": rawr,
        "row_status": row_status,
        "error_types": "|".join(error_types) if error_types else "NONE",
        "checks": [asdict(c) for c in checks],
    }


# ---------------------------------------------------------------------------
# Dataset Loader, 3-Way Ablation, Best-of-N, LLM Judge & LaTeX Exporter
# ---------------------------------------------------------------------------
def _first_existing_column(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for alias in aliases:
        if alias.lower() in lookup:
            return lookup[alias.lower()]
    return None


def _messages_to_text(value: Any) -> str:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                chunks = [str(x.get("content", "")) for x in parsed if isinstance(x, dict) and x.get("role") == "assistant"]
                return "\n".join(chunks) if chunks else value
        except Exception:
            return value
        return value
    if isinstance(value, list):
        chunks = [str(x.get("content", "")) for x in value if isinstance(x, dict) and x.get("role") == "assistant"]
        return "\n".join(chunks) if chunks else str(value)
    return "" if value is None else str(value)


def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    q_col = _first_existing_column(df, ["Problem", "Question", "Questions", "Bangla_Question", "question", "prompt"])
    sol_col = _first_existing_column(df, ["COT", "Explanation", "Bangla_Solution", "Solution", "solution", "reasoning", "Messages"])
    ans_col = _first_existing_column(df, ["Answer", "Bangla_Answer", "seed_answer", "answer", "target"])
    if q_col is None or sol_col is None:
        raise ValueError(f"Missing columns. Found: {list(df.columns)}")
    out = pd.DataFrame()
    out["row_id"] = range(len(df))
    out["question"] = df[q_col].fillna("").astype(str)
    out["candidate_solution"] = df[sol_col].map(_messages_to_text)
    out["reference_answer"] = df[ans_col] if ans_col else None
    return out


def run_ablation_v1_vs_v21(normalized_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    rows = []
    step_rows = []
    for _, row in normalized_df.iterrows():
        v1 = verify_solution_v1(row["candidate_solution"])
        v21 = verify_solution_v21(row["candidate_solution"], row.get("reference_answer"))
        rows.append({
            "row_id": row["row_id"],
            "question": row["question"],
            "reference_answer": row.get("reference_answer"),
            "candidate_solution": row["candidate_solution"],
            **v1,
            **{k: v for k, v in v21.items() if k != "checks"},
        })
        for chk in v21["checks"]:
            step_rows.append({"row_id": row["row_id"], **chk})

    rows_df = pd.DataFrame(rows)
    steps_df = pd.DataFrame(step_rows)
    n = len(rows_df)
    v1_cov = float((rows_df["v1_parsed_count"] > 0).mean()) if n else 0.0
    v21_cov = float((rows_df["parsed_equation_count"] > 0).mean()) if n else 0.0
    summary = {
        "total_rows": n,
        "v1_row_coverage": round(v1_cov, 4),
        "v21_row_coverage": round(v21_cov, 4),
        "coverage_gain_over_v1": round(v21_cov - v1_cov, 4),
        "v1_flagged_rows": int((rows_df["v1_incorrect_count"] > 0).sum()) if n else 0,
        "v21_flagged_rows": int((rows_df["incorrect_equation_count"] > 0).sum()) if n else 0,
        "v21_flagged_rate": round(float((rows_df["incorrect_equation_count"] > 0).mean()), 4) if n else 0.0,
        "right_answer_wrong_reasoning_rows": int(rows_df["right_answer_wrong_reasoning"].sum()) if n else 0,
        "total_v21_steps_checked": int(len(steps_df)),
    }
    return rows_df, steps_df, summary


def score_candidate_solution(solution_text: str) -> dict[str, Any]:
    res = verify_solution_v21(solution_text)
    score = 2.0 * res["correct_equation_count"] - 10.0 * res["incorrect_equation_count"] - 0.5 * res["unparseable_equation_count"]
    if res["parsed_equation_count"] == 0:
        score -= 1.0
    return {
        "score": score,
        "incorrect_count": res["incorrect_equation_count"],
        "correct_count": res["correct_equation_count"],
        "row_status": res["row_status"],
        "extracted_final_answer": res["extracted_final_answer"],
    }


def best_of_n_rerank(candidates: list[str]) -> dict[str, Any]:
    scored = [{"candidate_idx": i, "solution": c, **score_candidate_solution(c)} for i, c in enumerate(candidates)]
    scored.sort(key=lambda x: (x["incorrect_count"] == 0, x["score"]), reverse=True)
    return {"best": scored[0], "ranked": scored}


def export_audit_sheet(rows_df: pd.DataFrame, output_csv: str | Path, n_flagged: int = 50, n_unflagged: int = 50, seed: int = 42) -> pd.DataFrame:
    flagged = rows_df[rows_df["incorrect_equation_count"] > 0]
    unflagged = rows_df[rows_df["incorrect_equation_count"] == 0]
    sf = flagged.sample(n=min(n_flagged, len(flagged)), random_state=seed)
    su = unflagged.sample(n=min(n_unflagged, len(unflagged)), random_state=seed)
    sheet = pd.concat([sf, su], ignore_index=True).sample(frac=1.0, random_state=seed)
    out = pd.DataFrame({
        "row_id": sheet["row_id"],
        "question": sheet["question"],
        "candidate_solution": sheet["candidate_solution"],
        "reference_answer": sheet["reference_answer"],
        "v1_auto_flag": (sheet["v1_incorrect_count"] > 0).astype(int),
        "v21_auto_flag": (sheet["incorrect_equation_count"] > 0).astype(int),
        "v21_error_types": sheet["error_types"],
        "human_has_error": "",        # YOU fill 1 (genuine math error) or 0 (valid)
        "human_error_category": "",   # ARITHMETIC | ALGEBRAIC | SEMANTIC | RIGHT_ANS_WRONG_REASONING | NONE
        "notes": "",
    })
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return out


def _binary_prf(y_true: list[int], y_pred: list[int]) -> tuple[float, float, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def _cohens_kappa(y1: list[int], y2: list[int]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p1 = sum(1 for a in y1 if a == 1) / n
    p2 = sum(1 for b in y2 if b == 1) / n
    pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    return round((po - pe) / (1.0 - pe), 4) if abs(1.0 - pe) > 1e-12 else 1.0


def compute_research_metrics(annotated_df: pd.DataFrame) -> dict[str, Any]:
    df = annotated_df.dropna(subset=["human_has_error"]).copy()
    y_true = df["human_has_error"].astype(int).tolist()
    p21, r21, f21 = _binary_prf(y_true, df["v21_auto_flag"].astype(int).tolist())
    metrics: dict[str, Any] = {"n_annotated": len(df), "v21_precision": p21, "v21_recall": r21, "v21_f1": f21}
    if "v1_auto_flag" in df.columns:
        p1, r1, f1 = _binary_prf(y_true, df["v1_auto_flag"].astype(int).tolist())
        metrics.update({"v1_precision": p1, "v1_recall": r1, "v1_f1": f1})
    if "llm_judge_flag" in df.columns:
        both = df.dropna(subset=["llm_judge_flag"])
        if len(both) >= 2:
            pl, rl, fl = _binary_prf(both["human_has_error"].astype(int).tolist(), both["llm_judge_flag"].astype(int).tolist())
            metrics.update({
                "llm_judge_precision": pl,
                "llm_judge_recall": rl,
                "llm_judge_f1": fl,
                "human_vs_llm_kappa": _cohens_kappa(both["human_has_error"].astype(int).tolist(), both["llm_judge_flag"].astype(int).tolist()),
            })
    return metrics


class KaggleGPULLMRunner:
    """Runs Qwen2.5-3B-Instruct on Kaggle T4/P100 GPU for Best-of-N & LLM-as-a-Judge."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-3B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    def generate_candidates(self, question: str, n: int = 3, max_new_tokens: int = 280) -> list[str]:
        messages = [
            {"role": "system", "content": "Solve the Bengali math problem step by step with explicit equations and end with 'উত্তর: <number>'."},
            {"role": "user", "content": question},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outs = []
        for _ in range(n):
            gen = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
            outs.append(self.tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
        return outs

    def judge_solution(self, question: str, solution: str) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": "You are a strict math step verifier. Return ONLY JSON: {\"has_error\": true/false, \"reason\": \"short\"}."},
            {"role": "user", "content": f"Question: {question}\n\nSolution:\n{solution}"},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        gen = self.model.generate(**inputs, max_new_tokens=100, do_sample=False)
        decoded = self.tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"\{.*\}", decoded, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return {"llm_judge_flag": int(bool(parsed.get("has_error", False))), "llm_reason": str(parsed.get("reason", ""))[:180]}
            except Exception:
                pass
        return {"llm_judge_flag": None, "llm_reason": decoded[:180]}
