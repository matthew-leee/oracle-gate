"""Formal Numeric, Symbolic & Quantified Inequality UNSAT Solver (Fourier-Motzkin + Guard Overlap)."""

from __future__ import annotations

import ast
import re
from typing import Any, Mapping, Sequence

_UNIT_SCALE: dict[str, tuple[str, float]] = {
    "ms": ("time_ms", 1.0),
    "millisecond": ("time_ms", 1.0),
    "milliseconds": ("time_ms", 1.0),
    "s": ("time_ms", 1000.0),
    "sec": ("time_ms", 1000.0),
    "secs": ("time_ms", 1000.0),
    "second": ("time_ms", 1000.0),
    "seconds": ("time_ms", 1000.0),
    "b": ("size_bytes", 1.0),
    "byte": ("size_bytes", 1.0),
    "bytes": ("size_bytes", 1.0),
    "kb": ("size_bytes", 1024.0),
    "kib": ("size_bytes", 1024.0),
    "mb": ("size_bytes", 1024.0 * 1024.0),
    "mib": ("size_bytes", 1024.0 * 1024.0),
    "gb": ("size_bytes", 1024.0 * 1024.0 * 1024.0),
    "char": ("chars", 1.0),
    "chars": ("chars", 1.0),
    "character": ("chars", 1.0),
    "characters": ("chars", 1.0),
    "%": ("percent", 1.0),
    "percent": ("percent", 1.0),
}

def _bounds_conflict(op1: str, v1: float, op2: str, v2: float) -> bool:
    """Return True iff two bounds on the same quantity have an empty intersection."""

    if ((op1 == "==" and op2 == "!=") or (op1 == "!=" and op2 == "==")) and abs(v1 - v2) <= 1e-12:
        return True
    # Compute tightest lower and upper constraints from the pair.
    low: tuple[float, bool] | None = None  # (val, inclusive)
    high: tuple[float, bool] | None = None
    for op, v in ((op1, v1), (op2, v2)):
        if op == "==":
            low = (v, True) if low is None else max(low, (v, True), key=lambda x: (x[0], not x[1]))
            high = (v, True) if high is None else min(high, (v, True), key=lambda x: (x[0], x[1]))
        elif op == ">=":
            low = (v, True) if low is None else max(low, (v, True), key=lambda x: (x[0], not x[1]))
        elif op == ">":
            low = (v, False) if low is None else max(low, (v, False), key=lambda x: (x[0], not x[1]))
        elif op == "<=":
            high = (v, True) if high is None else min(high, (v, True), key=lambda x: (x[0], x[1]))
        elif op == "<":
            high = (v, False) if high is None else min(high, (v, False), key=lambda x: (x[0], x[1]))
    if low is None or high is None:
        return False
    if low[0] > high[0]:
        return True
    if low[0] == high[0] and not (low[1] and high[1]):
        return True
    return False



_OP_MAP: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}

_FLIP_OP: dict[str, str] = {
    "==": "==",
    "!=": "!=",
    "<": ">",
    "<=": ">=",
    ">": "<",
    ">=": "<=",
}


def _safe_eval_numeric_ast(node: ast.AST, env: Mapping[str, float]) -> float | None:
    """Evaluate a pure arithmetic AST safely over numeric bindings."""

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        return None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval_numeric_ast(node.operand, env)
        if operand is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        return None
    if isinstance(node, ast.BinOp):
        left = _safe_eval_numeric_ast(node.left, env)
        right = _safe_eval_numeric_ast(node.right, env)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return (left / right) if right != 0 else None
        if isinstance(node.op, ast.FloorDiv):
            return (left // right) if right != 0 else None
        if isinstance(node.op, ast.Pow) and abs(right) <= 6:
            return left ** right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args_eval = [_safe_eval_numeric_ast(a, env) for a in node.args]
        if any(v is None for v in args_eval):
            return None
        nums = [float(v) for v in args_eval if v is not None]
        if node.func.id == "abs" and len(nums) == 1:
            return abs(nums[0])
        if node.func.id == "min" and len(nums) >= 2:
            return min(nums)
        if node.func.id == "max" and len(nums) >= 2:
            return max(nums)
        if node.func.id == "round" and len(nums) in (1, 2):
            return float(round(nums[0], int(nums[1]))) if len(nums) == 2 else float(round(nums[0]))
        if node.func.id == "pow" and len(nums) == 2 and abs(nums[1]) <= 6:
            return nums[0] ** nums[1]
    return None


def _normalize_formal_expr(raw: str) -> str:
    """Normalize mathematical/logical notation into valid Python expression syntax."""

    s = raw.strip()
    s = s.replace("&&", " and ").replace("||", " or ")
    s = s.replace("∧", " and ").replace("∨", " or ").replace("¬", " not ")
    s = s.replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    s = s.replace("∉", " not in ").replace("∈", " in ")
    s = s.replace("×", "*").replace("·", "*").replace("−", "-")
    s = re.sub(r"\bAND\b", " and ", s)
    s = re.sub(r"\bOR\b", " or ", s)
    s = re.sub(r"\bNOT\b", " not ", s)
    # Normalize numeric literals with unit suffixes (e.g. 10ms, 2s, 5MB, 10%)
    def _unit_sub(m: re.Match[str]) -> str:
        num = float(m.group(1))
        u = m.group(2).lower()
        if u in _UNIT_SCALE:
            return str(num * _UNIT_SCALE[u][1])
        return m.group(0)

    s = re.sub(
        r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)\s*(ms|msec|milliseconds?|sec|secs|seconds?|s|min|mins|minutes?|kb|kib|mb|mib|gb|bytes?|b|%)\b",
        _unit_sub,
        s,
        flags=re.I,
    )
    # Normalize all 4 interval forms `[a, b]`, `[a, b)`, `(a, b]`, `(a, b)` including ±inf / ±∞!
    _inf_tok = r"(?:[+-]?(?:inf(?:inity)?|∞)|-?\d+(?:\.\d+)?)"

    def _interval_sub(m: re.Match[str]) -> str:
        lhs_v = m.group(1)
        lbr, lo_s, hi_s, rbr = m.group(2), m.group(3).strip(), m.group(4).strip(), m.group(5)
        parts: list[str] = []
        if not re.fullmatch(r"[+-]?(?:inf(?:inity)?|∞)", lo_s, flags=re.I):
            op_l = "<=" if lbr == "[" else "<"
            parts.append(f"{lo_s} {op_l} {lhs_v}")
        if not re.fullmatch(r"[+-]?(?:inf(?:inity)?|∞)", hi_s, flags=re.I):
            op_r = "<=" if rbr == "]" else "<"
            parts.append(f"{lhs_v} {op_r} {hi_s}")
        return "(" + (" and ".join(parts) if parts else "True") + ")"

    s = re.sub(
        rf"([A-Za-z_][A-Za-z0-9_.()]*)\s+in\s+([\[\(])\s*({_inf_tok})\s*,\s*({_inf_tok})\s*([\]\)])",
        _interval_sub,
        s,
        flags=re.I,
    )
    # Implicit multiplication (`2x` -> `2 * x`, `0.5x` -> `0.5 * x`, `2(x+1)` -> `2 * (x+1)`) and caret exponentiation (`x^2` -> `x ** 2`).
    s = re.sub(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)(?=[A-Za-z_])", r"\1 * ", s)
    s = re.sub(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\(", r"\1 * (", s)
    s = s.replace("^", "**")
    s = re.sub(r"(?<![=!<>])=(?!=)", "==", s)
    s = re.sub(r"\btrue\b", "True", s, flags=re.I)
    s = re.sub(r"\bfalse\b", "False", s, flags=re.I)
    s = re.sub(r"\bnull\b", "None", s, flags=re.I)
    return s


def _const_literal(node: ast.AST) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
            return True, -node.operand.value
    return False, None


def _expr_key(node: ast.AST) -> str:
    return re.sub(r"\s+", "", ast.unparse(node))


def _canonical_bound_key(lk: str, op: str) -> str:
    """Map max_<stem> <= v, min_<stem> >= v, and output-alias names onto shared keys."""

    if lk.startswith("max_") and len(lk) > 4 and op in {"<=", "<", "=="}:
        lk = lk[4:]
    elif lk.startswith("min_") and len(lk) > 4 and op in {">=", ">", "=="}:
        lk = lk[4:]
    if lk.lower() in _OUTPUT_VAR_ALIASES:
        return "__output__"
    return lk


def _normalize_call_key_and_rhs(
    lhs: ast.AST, rhs: ast.AST, guard: str = ""
) -> tuple[str, ast.AST, str]:
    """Normalize dummy variable names in `f(x, y) <op> rhs(x, y)` AND its guard to `__arg0__`, `__arg1__`."""

    if not (isinstance(lhs, ast.Call) and isinstance(lhs.func, ast.Name) and (lhs.args or lhs.keywords)):
        lk = _expr_key(lhs)
        return ("__output__" if lk.lower() in _OUTPUT_VAR_ALIASES else lk), rhs, guard
    var_args: list[str] = []
    if lhs.args and not lhs.keywords and all(isinstance(a, ast.Name) for a in lhs.args):
        var_args = [a.id for a in lhs.args if isinstance(a, ast.Name)]
    elif lhs.keywords and not lhs.args and all(kw.arg and isinstance(kw.value, ast.Name) for kw in lhs.keywords):
        var_args = [kw.value.id for kw in sorted(lhs.keywords, key=lambda k: k.arg or "") if isinstance(kw.value, ast.Name)]
    else:
        return _expr_key(lhs), rhs, guard
    rename: dict[str, str] = {v: f"__arg{idx}__" for idx, v in enumerate(var_args)}

    class _Renamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in rename:
                return ast.copy_location(ast.Name(id=rename[node.id], ctx=node.ctx), node)
            return node

    import copy as _copy

    norm_rhs = _Renamer().visit(_copy.deepcopy(rhs))
    ast.fix_missing_locations(norm_rhs)
    norm_guard = guard
    if guard:
        for old_v, new_v in sorted(rename.items(), key=lambda kv: -len(kv[0])):
            norm_guard = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(old_v)}(?![A-Za-z0-9_])", new_v, norm_guard)
    norm_args = ",".join(f"__arg{i}__" for i in range(len(var_args)))
    return f"{lhs.func.id}({norm_args})", norm_rhs, norm_guard


def _is_target_lhs(node: ast.AST) -> bool:
    """Return True if node is a function call `f(...)`, subscript/attr target, or output-alias identifier."""

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in {"abs", "min", "max", "round", "pow"}:
        return True
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        return True
    if isinstance(node, ast.Name) and node.id.lower() in _OUTPUT_VAR_ALIASES:
        return True
    return False


def _canonicalize_symbolic_comparison(
    left: ast.AST, op: str, right: ast.AST
) -> tuple[ast.AST, str, ast.AST]:
    """Place target call / output alias on LHS and algebraically isolate simple `target ± E` or `c * target`."""

    import copy as _copy

    # 1. If right is a direct call/output-alias and left is not (e.g. `x <= f(x)`), flip!
    if _is_target_lhs(right) and not _is_target_lhs(left):
        return right, _FLIP_OP[op], left
    # 1b. If right is a simple identifier not referenced inside a compound left expr (e.g. `2 * x <= fee`), flip!
    if (
        isinstance(right, ast.Name)
        and isinstance(left, (ast.BinOp, ast.UnaryOp))
        and not _is_target_lhs(left)
        and right.id not in {n.id for n in ast.walk(left) if isinstance(n, ast.Name)}
    ):
        return right, _FLIP_OP[op], left

    # 2. If left is `target ± E`, `E + target`, `c * target`, `target / c`, or `-target`, isolate `target`!
    def _try_isolate(lhs_n: ast.AST, op_n: str, rhs_n: ast.AST) -> tuple[ast.AST, str, ast.AST] | None:
        if isinstance(lhs_n, ast.UnaryOp) and isinstance(lhs_n.op, ast.USub) and _is_target_lhs(lhs_n.operand):
            return lhs_n.operand, _FLIP_OP[op_n], ast.UnaryOp(op=ast.USub(), operand=_copy.deepcopy(rhs_n))
        if isinstance(lhs_n, ast.BinOp):
            if isinstance(lhs_n.op, ast.Add):
                if _is_target_lhs(lhs_n.left):
                    return lhs_n.left, op_n, ast.BinOp(left=_copy.deepcopy(rhs_n), op=ast.Sub(), right=_copy.deepcopy(lhs_n.right))
                if _is_target_lhs(lhs_n.right):
                    return lhs_n.right, op_n, ast.BinOp(left=_copy.deepcopy(rhs_n), op=ast.Sub(), right=_copy.deepcopy(lhs_n.left))
            elif isinstance(lhs_n.op, ast.Sub):
                if _is_target_lhs(lhs_n.left):
                    return lhs_n.left, op_n, ast.BinOp(left=_copy.deepcopy(rhs_n), op=ast.Add(), right=_copy.deepcopy(lhs_n.right))
                if _is_target_lhs(lhs_n.right):
                    return lhs_n.right, _FLIP_OP[op_n], ast.BinOp(left=_copy.deepcopy(lhs_n.left), op=ast.Sub(), right=_copy.deepcopy(rhs_n))
            elif isinstance(lhs_n.op, ast.Mult):
                ok_l, lv = _const_literal(lhs_n.left)
                ok_r, rv = _const_literal(lhs_n.right)
                if ok_l and isinstance(lv, (int, float)) and not isinstance(lv, bool) and lv != 0 and _is_target_lhs(lhs_n.right):
                    new_op = op_n if lv > 0 else _FLIP_OP[op_n]
                    return lhs_n.right, new_op, ast.BinOp(left=_copy.deepcopy(rhs_n), op=ast.Div(), right=ast.Constant(value=float(lv)))
                if ok_r and isinstance(rv, (int, float)) and not isinstance(rv, bool) and rv != 0 and _is_target_lhs(lhs_n.left):
                    new_op = op_n if rv > 0 else _FLIP_OP[op_n]
                    return lhs_n.left, new_op, ast.BinOp(left=_copy.deepcopy(rhs_n), op=ast.Div(), right=ast.Constant(value=float(rv)))
            elif isinstance(lhs_n.op, ast.Div):
                ok_r, rv = _const_literal(lhs_n.right)
                if ok_r and isinstance(rv, (int, float)) and not isinstance(rv, bool) and rv != 0 and _is_target_lhs(lhs_n.left):
                    new_op = op_n if rv > 0 else _FLIP_OP[op_n]
                    return lhs_n.left, new_op, ast.BinOp(left=_copy.deepcopy(rhs_n), op=ast.Mult(), right=ast.Constant(value=float(rv)))
        return None

    iso_l = _try_isolate(left, op, right)
    if iso_l is not None:
        ast.fix_missing_locations(iso_l[2])
        return iso_l
    iso_r = _try_isolate(right, _FLIP_OP[op], left)
    if iso_r is not None:
        ast.fix_missing_locations(iso_r[2])
        return iso_r
    return left, op, right


def _preprocess_guard_text(guard_expr: str) -> str:
    """Expand shared quantifier guards like `x, y > 0`, `(x, y) > 0`, or `x, y in [0, 10)` into Python syntax."""

    s = guard_expr.strip()
    if not s:
        return ""
    # Strip any stray leading quantifier keyword (`forall x >= 0 => ...`).
    s = re.sub(r"^(?:for\s+all|for\s+every|forall|∀)\s*", "", s, flags=re.I).strip()
    # Unwrap outer parens around a bare var list like `(x, y) > 0` or `(x, y) in R+`.
    s = re.sub(
        r"\(\s*([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)+)\s*\)(?=\s*(?:<=|>=|<|>|==|!=|≤|≥|≠|in\b|∈))",
        r"\1",
        s,
    )
    # Strip type annotations inside quantifier heads like `x: float` / `n: int`.
    s = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:int|float|real|number|str|bool)\b", r"\1", s, flags=re.I)
    s = re.sub(r"\b(?:where|such\s+that|with)\b", " and ", s, flags=re.I)
    # Distribute `x, y > 0`, `x, y >= z`, `x, y in [0, 10)`, or `x, y in R+` over each identifier before the predicate.
    s = re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)+)\s*((?:<=|>=|<|>|==|!=|≤|≥|≠)\s*[A-Za-z0-9_.\-+%]+|(?:in|∈)\s*(?:[\[\(][^\]\)]+[\]\)]|[A-Za-z_ℝℤℕ+^0-9]+))",
        lambda m: " and ".join(
            f"{v.strip()} {m.group(2)}" for v in m.group(1).split(",") if v.strip()
        ),
        s,
    )
    # Remaining commas outside bracketed intervals `[a, b]` / `(a, b)` act as conjunctions (`x > 0, y > 0`).
    out_chars: list[str] = []
    bracket_depth = 0
    for ch in s:
        if ch in "[(":
            bracket_depth += 1
            out_chars.append(ch)
        elif ch in "])":
            bracket_depth = max(0, bracket_depth - 1)
            out_chars.append(ch)
        elif ch == "," and bracket_depth == 0:
            out_chars.append(" and ")
        else:
            out_chars.append(ch)
    cleaned = "".join(out_chars)
    cleaned = re.sub(
        r"\b[A-Za-z_][A-Za-z0-9_]*\s+(?:in|∈)\s+(?:R\^?\d*|ℝ\^?\d*|Z\^?\d*|ℤ\^?\d*|int|ints|integers?|float|floats|real|reals|number|numbers)\b",
        "True",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+(?:in|∈)\s+(?:N|ℕ|nat|natural|nonneg(?:ative)?|R>=0)\b", r"\1 >= 0", cleaned, flags=re.I)
    cleaned = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s+(?:in|∈)\s+(?:R\+|ℝ\+|Z\+|ℤ\+|positive|pos)\b", r"\1 > 0", cleaned, flags=re.I)
    cleaned = re.sub(r"\bpositive\s+([A-Za-z_][A-Za-z0-9_]*)\b", r"\1 > 0", cleaned, flags=re.I)
    cleaned = re.sub(r"\bnon[-\s]?negative\s+([A-Za-z_][A-Za-z0-9_]*)\b", r"\1 >= 0", cleaned, flags=re.I)
    return _normalize_formal_expr(cleaned)


def _extract_guard_bounds(guard_expr: str) -> list[tuple[str, str, float]]:
    if not guard_expr:
        return []
    out: list[tuple[str, str, float]] = []
    try:
        tree = ast.parse(_preprocess_guard_text(guard_expr), mode="eval")
    except SyntaxError:
        return []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for v in node.values:
                _walk(v)
        elif isinstance(node, ast.Compare):
            left = node.left
            for op_node, right in zip(node.ops, node.comparators):
                op = _OP_MAP.get(type(op_node))
                if op:
                    lc, lv = _const_literal(left)
                    rc, rv = _const_literal(right)
                    if rc and not lc and isinstance(rv, (int, float)) and not isinstance(rv, bool):
                        out.append((_expr_key(left), op, float(rv)))
                    elif lc and not rc and isinstance(lv, (int, float)) and not isinstance(lv, bool):
                        out.append((_expr_key(right), _FLIP_OP[op], float(lv)))
                left = right

    _walk(tree.body)
    return out


def _extract_guard_literals(guard_expr: str) -> list[tuple[str, str, Any]]:
    """Extract non-numeric literal equality/inequality guards like `mode == 'alpha'` or `not is_enabled`."""

    if not guard_expr:
        return []
    out: list[tuple[str, str, Any]] = []
    try:
        tree = ast.parse(_preprocess_guard_text(guard_expr), mode="eval")
    except SyntaxError:
        return []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for v in node.values:
                _walk(v)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Name):
            out.append((node.operand.id, "==", False))
        elif isinstance(node, ast.Name) and node.id not in {"True", "False", "None"}:
            out.append((node.id, "==", True))
        elif isinstance(node, ast.Compare):
            left = node.left
            for op_node, right in zip(node.ops, node.comparators):
                op = _OP_MAP.get(type(op_node))
                if op in {"==", "!="}:
                    lc, lv = _const_literal(left)
                    rc, rv = _const_literal(right)
                    if rc and not lc and (isinstance(rv, (str, bool)) or rv is None):
                        out.append((_expr_key(left), op, rv))
                    elif lc and not rc and (isinstance(lv, (str, bool)) or lv is None):
                        out.append((_expr_key(right), op, lv))
                left = right

    _walk(tree.body)
    return out


def _guards_overlap(g1: str, g2: str) -> bool:
    """Return True iff two premise guards can be simultaneously satisfied."""

    if not g1 or not g2 or g1 == g2:
        return True
    b1 = _extract_guard_bounds(g1)
    b2 = _extract_guard_bounds(g2)
    for k1, op1, v1 in b1:
        for k2, op2, v2 in b2:
            if k1 == k2 and _bounds_conflict(op1, v1, op2, v2):
                return False
    l1 = _extract_guard_literals(g1)
    l2 = _extract_guard_literals(g2)
    for k1, op1, v1 in l1:
        for k2, op2, v2 in l2:
            if k1 != k2:
                continue
            if op1 == "==" and op2 == "==" and (type(v1) is not type(v2) or v1 != v2):
                return False
            if ((op1 == "==" and op2 == "!=") or (op1 == "!=" and op2 == "==")) and type(v1) is type(v2) and v1 == v2:
                return False
    return True


def _guard_holds_for_point(
    guard: str,
    env: Mapping[str, float],
    raw_env: Mapping[str, Any] | None = None,
) -> bool:
    """Evaluate a full guard AST (numeric bounds, relational comparisons `x < y`, and literal guards)."""

    if not guard:
        return True
    try:
        tree = ast.parse(_preprocess_guard_text(guard), mode="eval")
    except SyntaxError:
        return False

    raw = raw_env or {}

    def _lookup_num(node: ast.AST) -> float | None:
        v = _safe_eval_numeric_ast(node, env)
        if v is not None:
            return v
        if isinstance(node, ast.Name) and len(env) == 1 and node.id not in raw:
            return next(iter(env.values()))
        return None

    def _eval_node(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return bool(node.value)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(_eval_node(v) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(_eval_node(v) for v in node.values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            if isinstance(node.operand, ast.Name):
                if node.operand.id in raw:
                    return not bool(raw[node.operand.id])
                return False
            return not _eval_node(node.operand)
        if isinstance(node, ast.Name):
            # Bare variable from a quantifier var list (`x and y > 0`) vs boolean flag in raw_env.
            if node.id in raw:
                return bool(raw[node.id])
            if node.id in env:
                return True
            return True
        if isinstance(node, ast.Compare):
            left = node.left
            for op_node, right in zip(node.ops, node.comparators):
                op = _OP_MAP.get(type(op_node))
                if not op:
                    return False
                # Literal (str/bool/None) comparison against raw_env:
                lc, lv = _const_literal(left)
                rc, rv = _const_literal(right)
                if rc and not lc and (isinstance(rv, (str, bool)) or rv is None):
                    key = _expr_key(left)
                    if key not in raw:
                        return False
                    if not _eval_const_cmp(op, raw[key], rv):
                        return False
                    left = right
                    continue
                if lc and not rc and (isinstance(lv, (str, bool)) or lv is None):
                    key = _expr_key(right)
                    if key not in raw:
                        return False
                    if not _eval_const_cmp(_FLIP_OP[op], raw[key], lv):
                        return False
                    left = right
                    continue
                # Numeric / relational comparison:
                ln = _lookup_num(left)
                rn = _lookup_num(right)
                if ln is None or rn is None:
                    return False
                if op == "==" and not (abs(ln - rn) <= 1e-12):
                    return False
                if op == "!=" and abs(ln - rn) <= 1e-12:
                    return False
                if op == "<" and not (ln < rn):
                    return False
                if op == "<=" and not (ln <= rn):
                    return False
                if op == ">" and not (ln > rn):
                    return False
                if op == ">=" and not (ln >= rn):
                    return False
                left = right
            return True
        return True

    return _eval_node(tree.body)


_NEGATE_OP: dict[str, str] = {
    "==": "!=",
    "!=": "==",
    "<": ">=",
    "<=": ">",
    ">": "<=",
    ">=": "<",
}


def _fourier_motzkin_unsat(
    ineqs: Sequence[tuple[dict[str, float], float, bool, frozenset[str]]],
    *,
    max_ineqs: int = 400,
) -> tuple[bool, set[str]]:
    """Exact Fourier-Motzkin elimination over linear inequalities `sum(c_v * v) <= rhs` (or `<`).

    Returns ``(True, culprit_cids)`` iff the system is mathematically unsatisfiable over the reals.
    """

    active: list[tuple[dict[str, float], float, bool, frozenset[str]]] = []
    for coeffs, rhs, strict, cids in ineqs:
        clean = {k: float(v) for k, v in coeffs.items() if abs(v) > 1e-12}
        if not clean:
            if rhs < -1e-9 or (strict and rhs <= 1e-9):
                return True, set(cids)
            continue
        active.append((clean, float(rhs), bool(strict), frozenset(cids)))

    while active:
        # Collect variables and choose the one minimizing pos_count * neg_count fill-in.
        var_pos: dict[str, int] = {}
        var_neg: dict[str, int] = {}
        for coeffs, _, _, _ in active:
            for k, v in coeffs.items():
                if v > 0:
                    var_pos[k] = var_pos.get(k, 0) + 1
                else:
                    var_neg[k] = var_neg.get(k, 0) + 1
        all_vars = sorted(set(var_pos) | set(var_neg))
        if not all_vars:
            return False, set()
        elim_var = min(all_vars, key=lambda v: (var_pos.get(v, 0) * var_neg.get(v, 0), v))

        pos_list: list[tuple[dict[str, float], float, bool, frozenset[str]]] = []
        neg_list: list[tuple[dict[str, float], float, bool, frozenset[str]]] = []
        zero_list: list[tuple[dict[str, float], float, bool, frozenset[str]]] = []
        for row in active:
            c = row[0].get(elim_var, 0.0)
            if c > 1e-12:
                pos_list.append(row)
            elif c < -1e-12:
                neg_list.append(row)
            else:
                zero_list.append(row)

        if not pos_list or not neg_list:
            active = zero_list
            continue

        # Dominance-prune by normalized coefficient vector (keep tightest rhs).
        best: dict[tuple[tuple[tuple[str, float], ...], bool], tuple[dict[str, float], float, bool, frozenset[str]]] = {}
        for row in zero_list:
            key = (tuple((k, round(v, 9)) for k, v in sorted(row[0].items())), row[2])
            prev = best.get(key)
            if prev is None or row[1] < prev[1]:
                best[key] = row

        for p_coeffs, p_rhs, p_strict, p_cids in pos_list:
            pv = p_coeffs[elim_var]
            for n_coeffs, n_rhs, n_strict, n_cids in neg_list:
                nv = -n_coeffs[elim_var]
                new_coeffs: dict[str, float] = {}
                for k, v in p_coeffs.items():
                    if k != elim_var:
                        new_coeffs[k] = new_coeffs.get(k, 0.0) + v / pv
                for k, v in n_coeffs.items():
                    if k != elim_var:
                        new_coeffs[k] = new_coeffs.get(k, 0.0) + v / nv
                clean_new = {k: v for k, v in new_coeffs.items() if abs(v) > 1e-12}
                new_rhs = (p_rhs / pv) + (n_rhs / nv)
                new_strict = p_strict or n_strict
                new_cids = p_cids | n_cids
                if not clean_new:
                    if new_rhs < -1e-9 or (new_strict and new_rhs <= 1e-9):
                        return True, set(new_cids)
                    continue
                # Scale by max abs coeff so duplicate directions merge cleanly.
                scale = max(abs(v) for v in clean_new.values())
                norm_c = {k: v / scale for k, v in clean_new.items()}
                norm_r = new_rhs / scale
                key = (tuple((k, round(v, 9)) for k, v in sorted(norm_c.items())), new_strict)
                prev = best.get(key)
                if prev is None or norm_r < prev[1]:
                    best[key] = (norm_c, norm_r, new_strict, new_cids)
                if len(best) > max_ineqs:
                    return False, set()
        active = list(best.values())

    return False, set()


def _extract_linear_form(
    node: ast.AST,
    bound_env: Mapping[str, float],
    *,
    output_alias_target: str | None = None,
) -> tuple[dict[str, float], float] | None:
    """Convert an AST expression into linear form ``(coeffs, const)`` with ``bound_env`` substituted."""

    ok_c, cv = _const_literal(node)
    if ok_c:
        if isinstance(cv, (int, float)) and not isinstance(cv, bool):
            return {}, float(cv)
        return None
    if isinstance(node, ast.Name):
        if node.id in bound_env:
            return {}, float(bound_env[node.id])
        lk = "__output__" if node.id.lower() in _OUTPUT_VAR_ALIASES else node.id
        if lk == "__output__" and output_alias_target:
            lk = output_alias_target
        return {lk: 1.0}, 0.0
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        if fn in {"abs", "min", "max", "round", "pow"}:
            ev = _safe_eval_numeric_ast(node, bound_env)
            return ({}, float(ev)) if ev is not None else None
        # Uninterpreted SUT function call: evaluate any numeric/bound args into canonical key!
        arg_parts: list[str] = []
        for a in node.args:
            ev = _safe_eval_numeric_ast(a, bound_env)
            if ev is not None:
                arg_parts.append(f"{ev:.6g}")
            else:
                arg_parts.append(_expr_key(a))
        for kw in sorted(node.keywords, key=lambda k: k.arg or ""):
            ev = _safe_eval_numeric_ast(kw.value, bound_env)
            arg_parts.append(f"{kw.arg}={ev:.6g}" if ev is not None else f"{kw.arg}={_expr_key(kw.value)}")
        return {f"{fn}({','.join(arg_parts)})": 1.0}, 0.0
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        return {_expr_key(node): 1.0}, 0.0
    if isinstance(node, ast.IfExp):
        branch = node.body if _guard_holds_for_point(ast.unparse(node.test), bound_env) else node.orelse
        return _extract_linear_form(branch, bound_env, output_alias_target=output_alias_target)
    if isinstance(node, ast.UnaryOp):
        inner = _extract_linear_form(node.operand, bound_env, output_alias_target=output_alias_target)
        if inner is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return inner
        if isinstance(node.op, ast.USub):
            return {k: -v for k, v in inner[0].items()}, -inner[1]
        return None
    if isinstance(node, ast.BinOp):
        lf = _extract_linear_form(node.left, bound_env, output_alias_target=output_alias_target)
        rf = _extract_linear_form(node.right, bound_env, output_alias_target=output_alias_target)
        if lf is None or rf is None:
            return None
        lc, lk = lf
        rc, rk = rf
        if isinstance(node.op, ast.Add):
            out = dict(lc)
            for k, v in rc.items():
                out[k] = out.get(k, 0.0) + v
            return {k: v for k, v in out.items() if abs(v) > 1e-12}, lk + rk
        if isinstance(node.op, ast.Sub):
            out = dict(lc)
            for k, v in rc.items():
                out[k] = out.get(k, 0.0) - v
            return {k: v for k, v in out.items() if abs(v) > 1e-12}, lk - rk
        if isinstance(node.op, ast.Mult):
            if not lc:
                return ({k: v * lk for k, v in rc.items() if abs(v * lk) > 1e-12}, lk * rk)
            if not rc:
                return ({k: v * rk for k, v in lc.items() if abs(v * rk) > 1e-12}, lk * rk)
            return None
        if isinstance(node.op, ast.Div):
            if not rc and abs(rk) > 1e-12:
                return ({k: v / rk for k, v in lc.items() if abs(v / rk) > 1e-12}, lk / rk)
            return None
        if isinstance(node.op, ast.FloorDiv) and not lc and not rc and abs(rk) > 1e-12:
            return {}, float(lk // rk)
        if isinstance(node.op, ast.Pow) and not lc and not rc and abs(rk) <= 6:
            return {}, float(lk ** rk)
    return None


def _linear_ineqs_from_cmp(
    lhs_ast: ast.AST,
    op: str,
    rhs_ast: ast.AST,
    cid: str,
    bound_env: Mapping[str, float],
    *,
    output_alias_target: str | None = None,
) -> list[tuple[dict[str, float], float, bool, frozenset[str]]]:
    """Convert `lhs <op> rhs` into 1 (or 2 for `==`) Fourier-Motzkin linear inequalities."""

    if op not in {"<=", "<", ">=", ">", "=="}:
        return []
    lf = _extract_linear_form(lhs_ast, bound_env, output_alias_target=output_alias_target)
    rf = _extract_linear_form(rhs_ast, bound_env, output_alias_target=output_alias_target)
    if lf is None or rf is None:
        return []
    # Canonicalize max_<stem> <= / min_<stem> >= on single-var bounds.
    lc, lk = lf
    rc, rk = rf
    if len(lc) == 1 and not rc:
        only_k, only_v = next(iter(lc.items()))
        if abs(only_v - 1.0) <= 1e-12:
            canon_k = _canonical_bound_key(only_k, op)
            if canon_k != only_k:
                lc = {canon_k: 1.0}
    # diff = lhs - rhs = sum(d_v * v) + d_const
    diff: dict[str, float] = dict(lc)
    for k, v in rc.items():
        diff[k] = diff.get(k, 0.0) - v
    diff = {k: v for k, v in diff.items() if abs(v) > 1e-12}
    d_const = lk - rk
    cset = frozenset({cid})
    if op == "<=":
        return [(diff, -d_const, False, cset)]
    if op == "<":
        return [(diff, -d_const, True, cset)]
    if op == ">=":
        return [({k: -v for k, v in diff.items()}, d_const, False, cset)]
    if op == ">":
        return [({k: -v for k, v in diff.items()}, d_const, True, cset)]
    if op == "==":
        return [
            (diff, -d_const, False, cset),
            ({k: -v for k, v in diff.items()}, d_const, False, cset),
        ]
    return []


def _eval_const_cmp(op: str, lv: Any, rv: Any) -> bool:
    if op == "==":
        return lv == rv
    if op == "!=":
        return lv != rv
    if isinstance(lv, (int, float)) and isinstance(rv, (int, float)) and not isinstance(lv, bool) and not isinstance(rv, bool):
        if op == "<":
            return lv < rv
        if op == "<=":
            return lv <= rv
        if op == ">":
            return lv > rv
        if op == ">=":
            return lv >= rv
    return True


_OUTPUT_VAR_ALIASES: frozenset[str] = frozenset(
    {"result", "output", "ret", "return_value", "value", "res", "ans", "answer", "out", "response"}
)

_ENUM_WORD_PAIRS: tuple[frozenset[str], ...] = (
    frozenset({"json", "xml", "yaml", "csv", "toml", "html", "text", "binary"}),
    frozenset({"asc", "ascending", "desc", "descending"}),
    frozenset({"sync", "synchronous", "async", "asynchronous"}),
    frozenset({"utc", "local"}),
    frozenset({"allow", "deny", "accept", "reject"}),
    frozenset({"strict", "lenient", "permissive"}),
    frozenset({"upper", "uppercase", "lower", "lowercase"}),
    frozenset({"read", "write", "readonly", "readwrite"}),
)


def _are_disjoint_enum_names(a: str, b: str) -> bool:
    al, bl = a.lower(), b.lower()
    if al == bl:
        return False
    return any(al in group and bl in group for group in _ENUM_WORD_PAIRS)


def _check_formal_constraints(
    records: Sequence[Mapping[str, Any]],
    smoke_examples: Sequence[Mapping[str, Any]],
    locked_test_points: Sequence[tuple[str, float, dict[str, float], str]] = (),
) -> tuple[set[str], list[str]]:
    """Parse ``formal_constraint`` clauses via Python AST and detect UNSAT contradictions."""

    conflict_ids: set[str] = set()
    reasons: list[str] = []

    # Per canonical expression key (carrying optional domain guard string):
    num_bounds: dict[str, list[tuple[str, float, str, str]]] = {}  # lhs -> [(op, val, cid, guard)]
    neq_nums: dict[str, list[tuple[float, str, str]]] = {}
    lit_eqs: dict[str, list[tuple[Any, str, str]]] = {}  # lhs -> [(literal, cid, guard)]
    lit_neqs: dict[str, list[tuple[Any, str, str]]] = {}
    sym_eqs: dict[str, list[tuple[ast.AST, str, str]]] = {}  # lhs -> [(rhs_ast, cid, guard)]
    sym_bounds: dict[str, list[tuple[str, ast.AST, str, str, bool]]] = {}  # canon_lhs -> [(op, norm_rhs_ast, cid, norm_guard, is_universal)]
    rel_pairs: list[tuple[str, str, str, str, str]] = []  # (lhs, op, rhs, cid, guard)
    mono_fn_dirs: dict[str, list[tuple[str, str]]] = {}  # fn_name -> [("inc"|"dec", cid)]
    universal_fn_bounds: dict[str, list[tuple[str, float, str, str]]] = {}  # fn_name -> [(op, val, cid, guard)]
    point_fn_eqs: dict[str, list[tuple[float, dict[str, float], str]]] = {}  # fn_name -> [(val, arg_env, cid)]
    for fn_nm_lt, val_lt, env_lt, cid_lt in locked_test_points:
        point_fn_eqs.setdefault(fn_nm_lt, []).append((val_lt, env_lt, cid_lt))
    allowed_sets: dict[str, list[tuple[frozenset[Any], str, str]]] = {}  # lhs -> [(set, cid, guard)]
    type_claims: dict[str, list[tuple[str, str, str]]] = {}  # expr -> [(type_name, cid, guard)]
    expr_bounds_ast: list[tuple[ast.AST, str, float, str, str]] = []  # (lhs_ast, op, val, cid, guard)
    raw_cmps: list[tuple[ast.AST, str, ast.AST, str, str, bool, tuple[str, ...]]] = []  # (lhs, op, rhs, cid, guard, is_universal, q_vars)
    path_pred_pos: dict[str, list[str]] = {}
    path_pred_neg: dict[str, list[str]] = {}

    def _collect_clauses(
        node: ast.AST,
        cid: str,
        guard: str,
        is_universal: bool = False,
        q_vars: tuple[str, ...] = (),
    ) -> None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for val in node.values:
                _collect_clauses(val, cid, guard, is_universal, q_vars)
            return
        if isinstance(node, ast.Tuple) and node.elts:
            # Distinguish leading domain guards (`forall x > 0, y > 0, f(x, y) >= x + y`)
            # from comma-separated body conjuncts (`forall x >= 0: f(x) >= x, f(x) <= 100`).
            def _has_target_expr(n: ast.AST) -> bool:
                return any(_is_target_lhs(sub) for sub in ast.walk(n))

            extra_guards: list[str] = []
            body_elts: list[ast.AST] = []
            for idx_e, elt in enumerate(node.elts):
                if not body_elts and idx_e < len(node.elts) - 1 and not _has_target_expr(elt):
                    extra_guards.append(ast.unparse(elt))
                else:
                    body_elts.append(elt)
            merged_g = " and ".join(([guard] if guard else []) + extra_guards)
            for b_elt in body_elts:
                _collect_clauses(b_elt, cid, merged_g, is_universal, q_vars)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = node.operand
            if isinstance(inner, ast.Compare) and len(inner.ops) == 1:
                op_orig = _OP_MAP.get(type(inner.ops[0]))
                if op_orig and op_orig in _NEGATE_OP:
                    neg_op_cls = {
                        "==": ast.Eq, "!=": ast.NotEq, "<": ast.Lt, "<=": ast.LtE, ">": ast.Gt, ">=": ast.GtE
                    }[_NEGATE_OP[op_orig]]
                    neg_cmp = ast.Compare(left=inner.left, ops=[neg_op_cls()], comparators=inner.comparators)
                    _collect_clauses(neg_cmp, cid, guard, is_universal, q_vars)
                    return
            if isinstance(inner, ast.BoolOp) and isinstance(inner.op, ast.Or):
                for sub_v in inner.values:
                    _collect_clauses(ast.UnaryOp(op=ast.Not(), operand=sub_v), cid, guard, is_universal, q_vars)
                return
            lit_eqs.setdefault(_expr_key(inner), []).append((False, cid, guard))
            return
        if isinstance(node, ast.Constant) and node.value is False:
            conflict_ids.add(cid)
            reasons.append(f"formal_constraint {cid} is identically False")
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance" and len(node.args) == 2:
            if isinstance(node.args[1], ast.Name):
                type_claims.setdefault(_expr_key(node.args[0]), []).append((node.args[1].id, cid, guard))
            return
        if isinstance(node, ast.Compare):
            left = node.left
            for op_node, right in zip(node.ops, node.comparators):
                if isinstance(op_node, ast.In) and isinstance(right, (ast.Set, ast.List, ast.Tuple)):
                    vals = [_const_literal(e) for e in right.elts]
                    if vals and all(ok for ok, _ in vals):
                        allowed_sets.setdefault(_expr_key(left), []).append((frozenset(v for _, v in vals), cid, guard))
                    left = right
                    continue
                op = _OP_MAP.get(type(op_node))
                if not op:
                    left = right
                    continue
                # type(x) == int
                if (
                    op == "=="
                    and isinstance(left, ast.Call)
                    and isinstance(left.func, ast.Name)
                    and left.func.id == "type"
                    and len(left.args) == 1
                    and isinstance(right, ast.Name)
                ):
                    type_claims.setdefault(_expr_key(left.args[0]), []).append((right.id, cid, guard))
                    left = right
                    continue
                l_is_c, l_val = _const_literal(left)
                r_is_c, r_val = _const_literal(right)
                if l_is_c and r_is_c:
                    if not _eval_const_cmp(op, l_val, r_val):
                        conflict_ids.add(cid)
                        reasons.append(f"formal_constraint {cid} asserts impossible constant relation ({l_val!r} {op} {r_val!r})")
                    left = right
                    continue
                if l_is_c and not r_is_c:
                    left_e, op_e, r_val_e, r_is_c_e = right, _FLIP_OP[op], l_val, True
                    right_e = left
                else:
                    left_e, op_e, r_val_e, r_is_c_e = left, op, r_val, r_is_c
                    right_e = right

                lk = _expr_key(left_e)
                raw_cmps.append((left_e, op_e, right_e, cid, guard, is_universal, q_vars))
                if r_is_c_e:
                    if isinstance(r_val_e, (int, float)) and not isinstance(r_val_e, bool):
                        fv = float(r_val_e)
                        if op_e == "!=":
                            neq_nums.setdefault(lk, []).append((fv, cid, guard))
                        else:
                            ck = _canonical_bound_key(lk, op_e)
                            num_bounds.setdefault(ck, []).append((op_e, fv, cid, guard))
                            if isinstance(left_e, ast.BinOp):
                                expr_bounds_ast.append((left_e, op_e, fv, cid, guard))
                            if isinstance(left_e, ast.Call) and isinstance(left_e.func, ast.Name):
                                fn_name = left_e.func.id
                                const_args = [_const_literal(a) for a in left_e.args]
                                kw_const = [_const_literal(kw.value) for kw in left_e.keywords]
                                all_c = const_args + kw_const
                                if all_c and all(c[0] for c in all_c) and op_e == "==":
                                    arg_env: dict[str, float] = {}
                                    for i, c in enumerate(const_args):
                                        if isinstance(c[1], (int, float)) and not isinstance(c[1], bool):
                                            arg_env[f"arg{i}"] = float(c[1])
                                    for kw, c in zip(left_e.keywords, kw_const):
                                        if kw.arg and isinstance(c[1], (int, float)) and not isinstance(c[1], bool):
                                            arg_env[kw.arg] = float(c[1])
                                    point_fn_eqs.setdefault(fn_name, []).append((fv, arg_env, cid))
                                elif not all_c or not all(c[0] for c in all_c):
                                    universal_fn_bounds.setdefault(fn_name, []).append((op_e, fv, cid, guard))
                        # Also isolate target & record constant bounds in sym_bounds so `f(x) <= 100` clashes with `f(x) >= x`!
                        iso_l, iso_op, iso_r = _canonicalize_symbolic_comparison(left_e, op_e, ast.Constant(value=fv))
                        norm_lk_c, norm_rhs_c, norm_g_c = _normalize_call_key_and_rhs(iso_l, iso_r, guard)
                        call_univ = bool(
                            is_universal
                            or (
                                isinstance(iso_l, ast.Call)
                                and iso_l.args
                                and all(isinstance(a, ast.Name) for a in iso_l.args)
                            )
                        )
                        sym_bounds.setdefault(norm_lk_c, []).append((iso_op, norm_rhs_c, cid, norm_g_c, call_univ))
                    else:
                        if op_e == "==":
                            lit_eqs.setdefault(lk, []).append((r_val_e, cid, guard))
                        elif op_e == "!=":
                            lit_neqs.setdefault(lk, []).append((r_val_e, cid, guard))
                else:
                    rk = _expr_key(right_e)
                    rel_pairs.append((lk, op_e, rk, cid, guard))
                    if op_e == "==":
                        sym_eqs.setdefault(lk, []).append((right_e, cid, guard))
                    iso_l, iso_op, iso_r = _canonicalize_symbolic_comparison(left_e, op_e, right_e)
                    norm_lk, norm_rhs, norm_g = _normalize_call_key_and_rhs(iso_l, iso_r, guard)
                    call_univ = bool(
                        is_universal
                        or (
                            isinstance(iso_l, ast.Call)
                            and iso_l.args
                            and all(isinstance(a, ast.Name) for a in iso_l.args)
                        )
                    )
                    sym_bounds.setdefault(norm_lk, []).append((iso_op, norm_rhs, cid, norm_g, call_univ))
                    # Detect monotonicity `x1 < x2 => f(x1) < f(x2)` vs `f(a) > f(b)` across arbitrary dummy names.
                    if (
                        isinstance(left_e, ast.Call)
                        and isinstance(right_e, ast.Call)
                        and isinstance(left_e.func, ast.Name)
                        and isinstance(right_e.func, ast.Name)
                        and left_e.func.id == right_e.func.id
                        and len(left_e.args) == 1
                        and len(right_e.args) == 1
                        and isinstance(left_e.args[0], ast.Name)
                        and isinstance(right_e.args[0], ast.Name)
                        and guard
                    ):
                        a1, a2 = left_e.args[0].id, right_e.args[0].id
                        g_clean = re.sub(r"\s+", "", guard)
                        if f"{a1}<{a2}" in g_clean or f"{a2}>{a1}" in g_clean:
                            if op_e == "<":
                                mono_fn_dirs.setdefault(left_e.func.id, []).append(("inc", cid))
                            elif op_e == ">":
                                mono_fn_dirs.setdefault(left_e.func.id, []).append(("dec", cid))
                        elif f"{a1}>{a2}" in g_clean or f"{a2}<{a1}" in g_clean:
                            if op_e == ">":
                                mono_fn_dirs.setdefault(left_e.func.id, []).append(("inc", cid))
                            elif op_e == "<":
                                mono_fn_dirs.setdefault(left_e.func.id, []).append(("dec", cid))
                left = right
            return
        if isinstance(node, ast.Name):
            lit_eqs.setdefault(node.id, []).append((True, cid, guard))

    def _extract_qvars_from_head(q_head: str) -> tuple[str, ...]:
        cleaned = re.sub(r"\b(?:where|such\s+that|with|in|and|or|not|positive|non[-\s]?negative|int|float|real|reals|integers?|natural|nat|R|Z|N)\b", " ", q_head, flags=re.I)
        found: list[str] = []
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cleaned):
            if tok not in {"True", "False", "None", "inf", "infinity"} and tok not in found:
                found.append(tok)
        return tuple(found)

    def _ingest_expr_text(raw_fc: str, cid: str) -> None:
        for segment in re.split(r"[;\n]+", raw_fc):
            seg = re.sub(r"(?<!\d)\.$", "", segment.strip().strip("`")).strip()
            if not seg:
                continue
            # Functional path edit predicates (`must_modify(src/a.py)` vs `must_not_modify(src/a.py)`).
            m_pos_p = re.match(r"^(?:must_modify|must_edit|requires_edit|edit|modify)\s*\(\s*['\"]?([^'\")\s]+)['\"]?\s*\)$", seg, flags=re.I)
            if m_pos_p:
                path_pred_pos.setdefault(m_pos_p.group(1).lstrip("./"), []).append(cid)
                continue
            m_neg_p = re.match(r"^(?:must_not_modify|must_not_edit|no_writes|forbid_edit|readonly|locked)\s*\(\s*['\"]?([^'\")\s]+)['\"]?\s*\)$", seg, flags=re.I)
            if m_neg_p:
                path_pred_neg.setdefault(m_neg_p.group(1).lstrip("./"), []).append(cid)
                continue
            guard = ""
            is_universal = False
            q_vars: tuple[str, ...] = ()
            # Support trailing quantifier (`f(x) >= x for all x >= 0` / `f(x) <= 100 where x >= 0`).
            m_trail = re.match(r"^(.+?)\s+(?:for\s+all|for\s+every|forall|∀|where)\s+(.+)$", seg, flags=re.I)
            if m_trail and not re.match(r"^(?:for\s+all|for\s+every|forall|∀)\b", seg, flags=re.I):
                body_part = m_trail.group(1).strip().rstrip(",(")
                q_tail = m_trail.group(2).strip().rstrip(").")
                is_universal = True
                q_vars = _extract_qvars_from_head(q_tail)
                if any(
                    tok in q_tail.lower()
                    for tok in ("<", ">", "=", "≤", "≥", "!=", " in ", "∈", "positive", "non-negative", "nonnegative")
                ):
                    guard = q_tail
                seg = body_part
            # Support `if <cond> then <body>` / `when <cond>: <body>`
            m_ifthen = re.match(r"^(?:if|when)\s+(.+?)\s+(?:then|:)\s+(.+)$", seg, flags=re.I)
            if m_ifthen:
                is_universal = True
                prem_it = m_ifthen.group(1).strip()
                guard = f"{guard} and {prem_it}" if guard else prem_it
                seg = m_ifthen.group(2).strip()
            # Extract leading quantifier domain guard (`∀x >= 0: ...`, `forall x, y > 0: ...`, `forall x >= 0 => ...`, `forall x >= 0 | ...`, `forall x. ...`, `forall x > 0, ...`).
            q_match = re.match(r"^(?:(?:for\s+all|for\s+every|forall)\s+|∀\s*)([^:|]+)[:|]\s*(.+)$", seg, flags=re.I)
            if not q_match:
                q_match = re.match(r"^(?:(?:for\s+all|for\s+every|forall)\s+|∀\s*)([^.=>→\-]+)\.\s+(.+)$", seg, flags=re.I)
            if not q_match and any(a in seg for a in ("=>", "→", "->")):
                q_match = re.match(r"^(?:(?:for\s+all|for\s+every|forall)\s+|∀\s*)(.+?)\s*(?:=>|→|->)\s*(.+)$", seg, flags=re.I)
                if q_match:
                    is_universal = True
                    q_head = q_match.group(1).strip()
                    q_vars = q_vars or _extract_qvars_from_head(q_head)
                    guard = f"{guard} and {q_head}" if guard else q_head
                    seg = q_match.group(2).strip()
                    q_match = None
            if not q_match:
                q_match = re.match(r"^(?:(?:for\s+all|for\s+every|forall)\s+|∀\s*)([^,]+),\s*(.+)$", seg, flags=re.I)
            if q_match:
                is_universal = True
                q_head = q_match.group(1).strip()
                q_vars = q_vars or _extract_qvars_from_head(q_head)
                seg = q_match.group(2).strip()
                if any(
                    tok in q_head.lower()
                    for tok in ("<", ">", "=", "≤", "≥", "!=", " in ", "∈", "positive", "non-negative", "nonnegative", "where", "such that")
                ):
                    guard = f"{guard} and {q_head}" if guard else q_head
            # Extract implication premise guard (`x >= 100 => y == 0.1` or `IMPLIES`)
            seg = re.sub(r"\bIMPLIES\b", "=>", seg)
            for arrow in ("=>", "→", "->"):
                if arrow in seg:
                    is_universal = True
                    prem, cons = seg.split(arrow, 1)
                    prem_clean = re.sub(r"^(?:(?:for\s+all|for\s+every|forall)\s+|∀\s*)", "", prem.strip(), flags=re.I).strip()
                    guard = f"{guard} and {prem_clean}" if guard else prem_clean
                    q_vars = q_vars or _extract_qvars_from_head(prem_clean)
                    seg = cons.strip()
                    break
            norm = _normalize_formal_expr(seg)
            tree: ast.Expression | None = None
            try:
                tree = ast.parse(norm, mode="eval")
            except SyntaxError:
                m_lbl = re.match(r"^[A-Za-z_][A-Za-z0-9_ -]{0,30}:\s*(.+)$", seg)
                if m_lbl:
                    try:
                        tree = ast.parse(_normalize_formal_expr(m_lbl.group(1)), mode="eval")
                    except SyntaxError:
                        tree = None
            if tree is not None:
                _collect_clauses(tree.body, cid, guard, is_universal, q_vars)

    inline_eq_re = re.compile(
        r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*(?:\([^()]{1,40}\))?)\s*(==|!=|<=|>=|<|>)\s*(-?\d+(?:\.\d+)?(?:ms|s|mb|kb|%)?|True|False|None|['\"][^'\"]+['\"])",
        re.I,
    )
    quant_desc_re = re.compile(
        r"((?:for\s+all|for\s+every|forall|∀)\s+[^.;\n]{1,60}[: ,]\s*[A-Za-z0-9_().+\-*/\s<>!=≤≥≠]+)",
        re.I,
    )
    for rec in records:
        cid = str(rec["id"])
        fc = str(rec.get("formal_constraint") or "").strip()
        if fc:
            _ingest_expr_text(fc, cid)
        else:
            # Also extract explicit quantified formulas, backticked expressions, and unguarded inline equations from description.
            desc = str(rec.get("raw", {}).get("description") or "")
            for qm in quant_desc_re.finditer(desc):
                _ingest_expr_text(qm.group(1).strip().rstrip("."), cid)
            for bt in re.findall(r"`([^`]{3,140})`", desc):
                if any(op in bt for op in ("<", ">", "=", "≤", "≥", "≠", "=>", "forall", "∀")):
                    _ingest_expr_text(bt, cid)
            for m in inline_eq_re.finditer(desc):
                before = desc[: m.start()].lower()
                prev_toks = re.findall(r"[a-zA-Z_]+", before)[-3:]
                if any(w in {"if", "when", "for", "where", "given", "whenever", "case"} for w in prev_toks):
                    continue
                _ingest_expr_text(m.group(0), cid)

    # Check 1: Numeric interval contradictions per canonical LHS (only when guards overlap!).
    for lk, items in sorted(num_bounds.items()):
        for i in range(len(items)):
            op1, v1, cid1, g1 = items[i]
            for j in range(i + 1, len(items)):
                op2, v2, cid2, g2 = items[j]
                if _guards_overlap(g1, g2) and _bounds_conflict(op1, v1, op2, v2):
                    conflict_ids.update((cid1, cid2))
                    reasons.append(f"formal_constraint conflict on {lk}: {cid1} ({op1} {v1}) vs {cid2} ({op2} {v2})")
            if op1 == "==":
                for neq_v, cid_neq, g_neq in neq_nums.get(lk, []):
                    if _guards_overlap(g1, g_neq) and abs(v1 - neq_v) <= 1e-12:
                        conflict_ids.update((cid1, cid_neq))
                        reasons.append(f"formal_constraint conflict on {lk}: {cid1} (== {v1}) vs {cid_neq} (!= {neq_v})")

    # Check 1b: Derive unguarded variable intervals [lo, hi] and check linear BinOp bounds & equality propagation!
    var_intervals: dict[str, tuple[float | None, bool, str, float | None, bool, str]] = {}
    for lk, items in num_bounds.items():
        lo_v: float | None = None
        lo_inc = True
        lo_cid = ""
        hi_v: float | None = None
        hi_inc = True
        hi_cid = ""
        for op, v, cid, g in items:
            if g:
                continue
            if op in {">=", "=="}:
                if lo_v is None or v > lo_v:
                    lo_v, lo_inc, lo_cid = v, True, cid
            elif op == ">":
                if lo_v is None or v > lo_v or (v == lo_v and lo_inc):
                    lo_v, lo_inc, lo_cid = v, False, cid
            if op in {"<=", "=="}:
                if hi_v is None or v < hi_v:
                    hi_v, hi_inc, hi_cid = v, True, cid
            elif op == "<":
                if hi_v is None or v < hi_v or (v == hi_v and hi_inc):
                    hi_v, hi_inc, hi_cid = v, False, cid
        if lo_v is not None or hi_v is not None:
            var_intervals[lk] = (lo_v, lo_inc, lo_cid, hi_v, hi_inc, hi_cid)

    def _eval_interval_ast(node: ast.AST) -> tuple[float | None, bool, set[str], float | None, bool, set[str]]:
        ok_c, cv = _const_literal(node)
        if ok_c and isinstance(cv, (int, float)) and not isinstance(cv, bool):
            f = float(cv)
            return f, True, set(), f, True, set()
        if isinstance(node, ast.Name) and node.id in var_intervals:
            lo, li, lc, hi, hi_i, hc = var_intervals[node.id]
            return lo, li, ({lc} if lc else set()), hi, hi_i, ({hc} if hc else set())
        if isinstance(node, ast.BinOp):
            llo, lli, llc, lhi, lhi_i, lhc = _eval_interval_ast(node.left)
            rlo, rli, rlc, rhi, rhi_i, rhc = _eval_interval_ast(node.right)
            if isinstance(node.op, ast.Add):
                lo = (llo + rlo) if (llo is not None and rlo is not None) else None
                hi = (lhi + rhi) if (lhi is not None and rhi is not None) else None
                return lo, (lli and rli), (llc | rlc), hi, (lhi_i and rhi_i), (lhc | rhc)
            if isinstance(node.op, ast.Sub):
                lo = (llo - rhi) if (llo is not None and rhi is not None) else None
                hi = (lhi - rlo) if (lhi is not None and rlo is not None) else None
                return lo, (lli and rhi_i), (llc | rhc), hi, (lhi_i and rli), (lhc | rlc)
            if isinstance(node.op, ast.Mult):
                ok_lc, lcv = _const_literal(node.left)
                ok_rc, rcv = _const_literal(node.right)
                if ok_lc and isinstance(lcv, (int, float)) and not isinstance(lcv, bool) and lcv > 0:
                    c = float(lcv)
                    return (c * rlo if rlo is not None else None), rli, rlc, (c * rhi if rhi is not None else None), rhi_i, rhc
                if ok_rc and isinstance(rcv, (int, float)) and not isinstance(rcv, bool) and rcv > 0:
                    c = float(rcv)
                    return (c * llo if llo is not None else None), lli, llc, (c * lhi if lhi is not None else None), lhi_i, lhc
        return None, True, set(), None, True, set()

    for lhs_ast, op, val, cid, guard in expr_bounds_ast:
        if guard:
            continue
        elo, eli, elc, ehi, ehi_i, ehc = _eval_interval_ast(lhs_ast)
        if elo is not None and op in {"<=", "<", "=="}:
            if _bounds_conflict(">=" if eli else ">", elo, op, val):
                conflict_ids.add(cid)
                conflict_ids.update(elc)
                reasons.append(f"linear interval UNSAT on {_expr_key(lhs_ast)}: derived >= {elo} vs {cid} ({op} {val})")
        if ehi is not None and op in {">=", ">", "=="}:
            if _bounds_conflict("<=" if ehi_i else "<", ehi, op, val):
                conflict_ids.add(cid)
                conflict_ids.update(ehc)
                reasons.append(f"linear interval UNSAT on {_expr_key(lhs_ast)}: derived <= {ehi} vs {cid} ({op} {val})")

    # Propagate unguarded `y == <expr>` against bounds on `y`.
    for lk, eqs in sorted(sym_eqs.items()):
        if lk not in var_intervals:
            continue
        ylo, yli, ylc, yhi, yhi_i, yhc = var_intervals[lk]
        for rhs_ast, cid, guard in eqs:
            if guard:
                continue
            rlo, rli, rlc, rhi, rhi_i, rhc = _eval_interval_ast(rhs_ast)
            if rlo is not None and yhi is not None and _bounds_conflict(">=" if rli else ">", rlo, "<=" if yhi_i else "<", yhi):
                conflict_ids.update((cid, yhc))
                conflict_ids.update(rlc)
                reasons.append(f"propagated UNSAT on {lk}: {cid} implies >= {rlo} vs {yhc} (<= {yhi})")
            if rhi is not None and ylo is not None and _bounds_conflict("<=" if rhi_i else "<", rhi, ">=" if yli else ">", ylo):
                conflict_ids.update((cid, ylc))
                conflict_ids.update(rhc)
                reasons.append(f"propagated UNSAT on {lk}: {cid} implies <= {rhi} vs {ylc} (>= {ylo})")

    # Check 2: Literal (bool/str/None) equality vs inequality & allowed-set & type contradictions.
    for lk, eq_list in sorted(lit_eqs.items()):
        for i in range(len(eq_list)):
            v1, cid1, g1 = eq_list[i]
            for j in range(i + 1, len(eq_list)):
                v2, cid2, g2 = eq_list[j]
                if _guards_overlap(g1, g2) and (type(v1) is not type(v2) or v1 != v2):
                    conflict_ids.update((cid1, cid2))
                    reasons.append(f"formal_constraint literal conflict on {lk}: {cid1} ({v1!r}) vs {cid2} ({v2!r})")
            for nv, cid_neq, g_neq in lit_neqs.get(lk, []):
                if _guards_overlap(g1, g_neq) and type(v1) is type(nv) and v1 == nv:
                    conflict_ids.update((cid1, cid_neq))
                    reasons.append(f"formal_constraint conflict on {lk}: {cid1} (== {v1!r}) vs {cid_neq} (!= {nv!r})")

    for lk, sets_list in sorted(allowed_sets.items()):
        for i in range(len(sets_list)):
            s1, c1, g1 = sets_list[i]
            for j in range(i + 1, len(sets_list)):
                s2, c2, g2 = sets_list[j]
                if _guards_overlap(g1, g2) and not (s1 & s2):
                    conflict_ids.update((c1, c2))
                    reasons.append(f"disjoint allowed sets on {lk}: {c1} vs {c2}")

    _COMPAT_TYPE_PAIRS = {frozenset({"bool", "int"}), frozenset({"int", "float"})}
    for expr_k, tlist in sorted(type_claims.items()):
        for i in range(len(tlist)):
            t1, c1, g1 = tlist[i]
            for j in range(i + 1, len(tlist)):
                t2, c2, g2 = tlist[j]
                if _guards_overlap(g1, g2) and t1 != t2 and frozenset({t1, t2}) not in _COMPAT_TYPE_PAIRS:
                    conflict_ids.update((c1, c2))
                    reasons.append(f"conflicting type constraints on {expr_k}: {c1} ({t1}) vs {c2} ({t2})")

    # Check 3: Two-expression relational contradictions + transitive cycle detection (a < b < c <= a).
    canon_rels: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    order_edges: list[tuple[str, str, bool, str]] = []  # (u, v, strict, cid) meaning u < v or u <= v
    for lk, op, rk, cid, guard in rel_pairs:
        if lk <= rk:
            canon_rels.setdefault((lk, rk), []).append((op, cid, guard))
        else:
            canon_rels.setdefault((rk, lk), []).append((_FLIP_OP[op], cid, guard))
        if not guard:
            if op == "<":
                order_edges.append((lk, rk, True, cid))
            elif op == "<=":
                order_edges.append((lk, rk, False, cid))
            elif op == ">":
                order_edges.append((rk, lk, True, cid))
            elif op == ">=":
                order_edges.append((rk, lk, False, cid))
    for (a, b), ops in sorted(canon_rels.items()):
        for i in range(len(ops)):
            op1, c1, g1 = ops[i]
            for j in range(i + 1, len(ops)):
                op2, c2, g2 = ops[j]
                pair = {op1, op2}
                if _guards_overlap(g1, g2) and (
                    pair in ({"<", ">"}, {"<", ">="}, {"<", "=="}, {">", "<="}, {">", "=="}, {"==", "!="})
                ):
                    conflict_ids.update((c1, c2))
                    reasons.append(f"formal_constraint order conflict between {c1} ({a} {op1} {b}) and {c2} ({a} {op2} {b})")

    if len(order_edges) >= 2:
        adj: dict[str, list[tuple[str, bool, str]]] = {}
        for u, v, strict, cid in order_edges:
            adj.setdefault(u, []).append((v, strict, cid))
        for start in sorted(adj):
            stack: list[tuple[str, bool, list[str], set[str]]] = [(start, False, [], {start})]
            while stack:
                cur, has_strict, cids_path, visited = stack.pop()
                for nxt, edge_strict, ecid in adj.get(cur, []):
                    new_strict = has_strict or edge_strict
                    new_cids = cids_path + [ecid]
                    if nxt == start and new_strict:
                        conflict_ids.update(new_cids)
                        reasons.append(f"transitive order cycle involving {sorted(set(new_cids))}")
                    elif nxt not in visited and len(visited) < 8:
                        stack.append((nxt, new_strict, new_cids, visited | {nxt}))

    # Check 4: Conflicting symbolic formulas for same LHS (distinct per-var test points + enum-name conflicts).
    for lk, eqs in sorted(sym_eqs.items()):
        for i in range(len(eqs)):
            rhs1, cid1, g1 = eqs[i]
            for j in range(i + 1, len(eqs)):
                rhs2, cid2, g2 = eqs[j]
                if not _guards_overlap(g1, g2) or _expr_key(rhs1) == _expr_key(rhs2):
                    continue
                if isinstance(rhs1, ast.Name) and isinstance(rhs2, ast.Name):
                    if _are_disjoint_enum_names(rhs1.id, rhs2.id):
                        conflict_ids.update((cid1, cid2))
                        reasons.append(f"conflicting enum targets on {lk}: {cid1} ({rhs1.id}) vs {cid2} ({rhs2.id})")
                    continue
                vars1 = {n.id for n in ast.walk(rhs1) if isinstance(n, ast.Name)}
                vars2 = {n.id for n in ast.walk(rhs2) if isinstance(n, ast.Name)}
                if vars1 != vars2 and not (vars1 <= vars2 or vars2 <= vars1):
                    continue
                vars_used = sorted(vars1 | vars2)
                disagreed = False
                for base_s in (-2.0, 0.0, 1.0, 3.0, 7.0, 13.0):
                    env = {v: base_s + idx * 1.7 + 0.3 for idx, v in enumerate(vars_used)}
                    if g1 and not _guard_holds_for_point(g1, env):
                        continue
                    if g2 and not _guard_holds_for_point(g2, env):
                        continue
                    e1 = _safe_eval_numeric_ast(rhs1, env)
                    e2 = _safe_eval_numeric_ast(rhs2, env)
                    if e1 is not None and e2 is not None and abs(e1 - e2) > 1e-9:
                        disagreed = True
                        break
                if disagreed:
                    conflict_ids.update((cid1, cid2))
                    reasons.append(f"conflicting formal formulas on {lk}: {cid1} vs {cid2}")

    # Check 4b: Quantified & symbolic inequality UNSAT checks (including symbolic vs constant bounds like
    # `forall x >= 0: f(x) >= x` vs `f(x) <= 100`, multi-var `forall x, y > 0: f(x, y) >= x + y` vs `<= max(x, y)`,
    # `f(x) >= x + 10` vs `f(y) <= y + 5`, and symbolic formulas vs concrete points / smoke_examples!).
    _safe_math_fns = frozenset({"abs", "min", "max", "round", "pow"})

    def _free_vars(expr: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name) and n.id not in _safe_math_fns}

    def _witness_envs(vars_used: list[str], g1: str, g2: str) -> list[dict[str, float]]:
        scalars: list[float] = [
            -1e6, -1e5, -1000.0, -100.0, -10.0, -1.0, -0.5, -1e-3,
            0.0, 1e-3, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 1000.0, 1e5, 1e6,
        ]
        bvals = [bv for _, _, bv in _extract_guard_bounds(g1) + _extract_guard_bounds(g2)]
        for bv in bvals:
            for delta in (-1.0, -0.5, -0.1, -0.01, 0.0, 0.01, 0.1, 0.5, 1.0):
                scalars.append(bv + delta)
        if len(bvals) >= 2:
            sb = sorted(set(bvals))
            for k in range(len(sb) - 1):
                scalars.append((sb[k] + sb[k + 1]) / 2.0)
        uniq = sorted(set(scalars))
        envs: list[dict[str, float]] = []
        if len(vars_used) == 1:
            v0 = vars_used[0]
            for s in uniq:
                envs.append({v0: s})
        elif len(vars_used) == 2:
            v0, v1 = vars_used
            for s in uniq:
                envs.append({v0: s, v1: s})
            small = [-100.0, -1.0, 0.0, 0.5, 1.0, 5.0, 50.0, 1000.0]
            for a in small:
                for b in small:
                    if a != b:
                        envs.append({v0: a, v1: b})
        else:
            for s in uniq:
                envs.append({v: s for v in vars_used})
                envs.append({v: s + idx * 1.7 + 0.3 for idx, v in enumerate(vars_used)})
        return envs

    for norm_lk, s_items in sorted(sym_bounds.items()):
        for i in range(len(s_items)):
            op1, rhs1, cid1, g1, u1 = s_items[i]
            for j in range(i + 1, len(s_items)):
                op2, rhs2, cid2, g2, u2 = s_items[j]
                if not _guards_overlap(g1, g2):
                    continue
                vars1 = _free_vars(rhs1)
                vars2 = _free_vars(rhs2)
                gvars = {k for k, _, _ in _extract_guard_bounds(g1) + _extract_guard_bounds(g2)}
                vars_used = sorted(vars1 | vars2 | gvars)
                if not vars_used:
                    continue
                # Avoid false positives on two unrelated free existentials (`y >= a` vs `y <= b` where a, b are independent).
                if isinstance(rhs1, ast.Name) and isinstance(rhs2, ast.Name) and rhs1.id != rhs2.id and not (u1 and u2):
                    continue
                if not (u1 or u2) and vars1 and vars2 and not (vars1 <= vars2 or vars2 <= vars1):
                    continue

                is_quantified = bool(u1 or u2)
                conflict_hits = 0
                eval_hits = 0
                # If two 1-var bounds on a bare variable use disjoint dummy names (`forall x: total >= 2*x` vs `forall n: total <= n+10`),
                # unify them on the diagonal `x == n` so `total >= x` & `total <= y` stays FEASIBLE while `2*x > y+10` is caught!
                if (
                    "(" not in norm_lk
                    and len(vars1) == 1
                    and len(vars2) == 1
                    and vars1 != vars2
                ):
                    v_a, v_b = next(iter(vars1)), next(iter(vars2))
                    candidate_envs = [{v_a: env[v_a], v_b: env[v_a]} for env in _witness_envs([v_a], g1, g2)]
                else:
                    candidate_envs = _witness_envs(vars_used, g1, g2)
                for env in candidate_envs:
                    if g1 and not _guard_holds_for_point(g1, env):
                        continue
                    if g2 and not _guard_holds_for_point(g2, env):
                        continue
                    e1 = _safe_eval_numeric_ast(rhs1, env)
                    e2 = _safe_eval_numeric_ast(rhs2, env)
                    if e1 is not None and e2 is not None:
                        eval_hits += 1
                        if _bounds_conflict(op1, e1, op2, e2):
                            conflict_hits += 1
                            if is_quantified:
                                break
                if eval_hits >= 1 and (
                    (is_quantified and conflict_hits >= 1)
                    or (op1 == "==" and op2 == "==" and conflict_hits >= 1 and (vars1 == vars2 or not vars1 or not vars2))
                    or (eval_hits >= 2 and conflict_hits == eval_hits)
                ):
                    conflict_ids.update((cid1, cid2))
                    reasons.append(f"quantified symbolic bound UNSAT on {norm_lk}: {cid1} ({op1}) vs {cid2} ({op2})")

        # Evaluate symbolic equations/bounds on `f(__arg0__)` or `__output__` against concrete points & smoke_examples!
        fn_m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((__arg0__(?:,__arg\d+__)*)\)$", norm_lk)
        for op_s, rhs_s, cid_s, g_s, _u_s in s_items:
            if fn_m:
                fn_name = fn_m.group(1)
                for pt_v, arg_env, cid_p in point_fn_eqs.get(fn_name, []):
                    eval_env = dict(arg_env)
                    for k, v in arg_env.items():
                        if k.startswith("arg") and k[3:].isdigit():
                            eval_env[f"__arg{k[3:]}__"] = v
                    if not eval_env:
                        continue
                    if g_s and not _guard_holds_for_point(g_s, eval_env):
                        continue
                    rhs_val = _safe_eval_numeric_ast(rhs_s, eval_env)
                    if rhs_val is not None and _bounds_conflict(op_s, rhs_val, "==", pt_v):
                        conflict_ids.update((cid_s, cid_p))
                        reasons.append(
                            f"symbolic formula {cid_s} ({fn_name} {op_s} {rhs_val}) contradicts point {cid_p} ({pt_v})"
                        )
            for sm in smoke_examples:
                exp = sm.get("expect")
                sm_in = sm.get("input")
                if not (isinstance(exp, (int, float)) and not isinstance(exp, bool) and isinstance(sm_in, Mapping)):
                    continue
                if not (fn_m or norm_lk == "__output__"):
                    continue
                sm_env = {str(k): float(v) for k, v in sm_in.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if not sm_env:
                    continue
                eval_env = dict(sm_env)
                for idx_v, v in enumerate(sm_env.values()):
                    eval_env.setdefault(f"__arg{idx_v}__", v)
                if g_s and not _guard_holds_for_point(g_s, eval_env, sm_in):
                    continue
                rhs_val = _safe_eval_numeric_ast(rhs_s, eval_env)
                if rhs_val is not None and _bounds_conflict(op_s, rhs_val, "==", float(exp)):
                    sm_id = str(sm.get("ac_id") or "smoke_example")
                    conflict_ids.update((cid_s, sm_id))
                    reasons.append(
                        f"symbolic formula {cid_s} ({norm_lk} {op_s} {rhs_val}) contradicts smoke_example {sm_id} (expect={exp})"
                    )

    # Check 4b-FM: Exact Fourier-Motzkin linear inequality UNSAT solver over:
    # (1) the unguarded static linear numeric system (multi-var chains/sums/differences), AND
    # (2) quantified symbolic linear systems instantiated at witness points in the shared domain
    #     (handling multi-function coupled constraints like `f(x) >= 0.2*x`,
    #      `g(x) == x - f(x)`, `g(x) >= 0.9*x`, uninterpreted base calls,
    #      and shifted recurrences like `f(x+1) >= f(x)+1` vs `f(x) <= 5`!).
    if raw_cmps:
        # (1) Unguarded static linear system (all unguarded non-quantified numeric constraints).
        static_fm: list[tuple[dict[str, float], float, bool, frozenset[str]]] = []
        for lhs_a, op_a, rhs_a, cid_a, g_a, u_a, _qv_a in raw_cmps:
            if not g_a and not u_a:
                static_fm.extend(_linear_ineqs_from_cmp(lhs_a, op_a, rhs_a, cid_a, {}))
        if len(static_fm) >= 2:
            fm_unsat, fm_cids = _fourier_motzkin_unsat(static_fm)
            if fm_unsat:
                conflict_ids.update(fm_cids)
                reasons.append(f"linear numeric inequality system UNSAT across {sorted(fm_cids)}")

        # (2) Quantified symbolic linear system instantiated at witness points.
        # Identify all quantified clauses & infer sole output function alias if unambiguous.
        fn_call_names: set[str] = set()
        all_q_vars: list[str] = []
        has_multi_var_clause = False
        all_guards_for_grid: list[str] = []
        literal_branches: list[dict[str, Any]] = [{}]
        seen_lit_sigs: set[tuple[tuple[str, Any], ...]] = {()}
        for lhs_a, op_a, rhs_a, cid_a, g_a, u_a, qv_a in raw_cmps:
            for sub in ast.walk(lhs_a):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id not in _safe_math_fns:
                    fn_call_names.add(sub.func.id)
            for sub in ast.walk(rhs_a):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id not in _safe_math_fns:
                    fn_call_names.add(sub.func.id)
            if g_a:
                all_guards_for_grid.append(g_a)
                lits = _extract_guard_literals(g_a)
                eq_map = {k: v for k, lop, v in lits if lop == "=="}
                if eq_map:
                    sig = tuple(sorted(eq_map.items()))
                    if sig not in seen_lit_sigs:
                        seen_lit_sigs.add(sig)
                        literal_branches.append(eq_map)
            is_fn_var_call = (
                isinstance(lhs_a, ast.Call)
                and isinstance(lhs_a.func, ast.Name)
                and bool(lhs_a.args)
                and all(isinstance(a, ast.Name) for a in lhs_a.args)
            )
            if u_a or g_a or is_fn_var_call:
                clause_qvars: list[str] = []
                for qv in qv_a:
                    if qv not in clause_qvars:
                        clause_qvars.append(qv)
                    if qv not in all_q_vars:
                        all_q_vars.append(qv)
                for var_g, _, _ in _extract_guard_bounds(g_a):
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", var_g):
                        if var_g not in clause_qvars:
                            clause_qvars.append(var_g)
                        if var_g not in all_q_vars:
                            all_q_vars.append(var_g)
                if isinstance(lhs_a, ast.Call) and isinstance(lhs_a.func, ast.Name):
                    for a in lhs_a.args:
                        if isinstance(a, ast.Name):
                            if a.id not in clause_qvars:
                                clause_qvars.append(a.id)
                            if a.id not in all_q_vars:
                                all_q_vars.append(a.id)
                if len(clause_qvars) >= 2:
                    has_multi_var_clause = True

        if all_q_vars and (len(all_q_vars) <= 6 or not has_multi_var_clause):
            extra_scalars: list[float] = [
                -1e5, -1000.0, -100.0, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 1000.0, 1e5,
            ]
            grid_bvals: list[float] = []
            for gg in all_guards_for_grid:
                for _, _, bv in _extract_guard_bounds(gg):
                    grid_bvals.append(bv)
                    for d in (-1.0, -0.1, -0.01, 0.0, 0.01, 0.1, 1.0):
                        extra_scalars.append(bv + d)
            if len(grid_bvals) >= 2:
                sb_g = sorted(set(grid_bvals))
                for k_i in range(len(sb_g) - 1):
                    extra_scalars.append((sb_g[k_i] + sb_g[k_i + 1]) / 2.0)
            for fn_pts in point_fn_eqs.values():
                for _, aenv, _ in fn_pts:
                    extra_scalars.extend(aenv.values())
            for sm in smoke_examples:
                if isinstance(sm.get("input"), Mapping):
                    for sv in sm["input"].values():
                        if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                            extra_scalars.append(float(sv))
            uniq_sc = sorted(set(extra_scalars))
            fm_envs: list[dict[str, float]] = []
            if len(all_q_vars) == 1:
                v0 = all_q_vars[0]
                fm_envs = [{v0: s} for s in uniq_sc]
            elif len(all_q_vars) == 2 and has_multi_var_clause:
                v0, v1 = all_q_vars
                fm_envs = [{v0: s, v1: s} for s in uniq_sc]
                small_p = [-10.0, 0.0, 0.5, 1.0, 5.0, 50.0, 1000.0]
                for a in small_p:
                    for b in small_p:
                        if a != b:
                            fm_envs.append({v0: a, v1: b})
            else:
                fm_envs = [{v: s for v in all_q_vars} for s in uniq_sc]

            sole_fn_name = next(iter(fn_call_names)) if len(fn_call_names) == 1 else None
            found_fm_quant = False
            for lit_env in literal_branches:
                if found_fm_quant:
                    break
                for w_env in fm_envs:
                    q_ineqs: list[tuple[dict[str, float], float, bool, frozenset[str]]] = []
                    out_alias = (
                        f"{sole_fn_name}({','.join(f'{w_env[v]:.6g}' for v in all_q_vars)})"
                        if sole_fn_name and len(all_q_vars) == 1
                        else None
                    )
                    for lhs_a, op_a, rhs_a, cid_a, g_a, u_a, qv_a in raw_cmps:
                        if g_a and not _guard_holds_for_point(g_a, w_env, lit_env):
                            continue
                        # Map clause's own dummy var(s) onto w_env if it used a different dummy name for 1-var calls.
                        local_env = dict(w_env)
                        if len(all_q_vars) == 1 and qv_a and len(qv_a) == 1 and qv_a[0] not in local_env:
                            local_env[qv_a[0]] = w_env[all_q_vars[0]]
                        q_ineqs.extend(
                            _linear_ineqs_from_cmp(
                                lhs_a, op_a, rhs_a, cid_a, local_env, output_alias_target=out_alias
                            )
                        )
                    # Include locked-test concrete points at this witness point if any!
                    for fn_lt, val_lt, env_lt, cid_lt in locked_test_points:
                        if env_lt:
                            args_s = ",".join(f"{v:.6g}" for _, v in sorted(env_lt.items()))
                            q_ineqs.append(({f"{fn_lt}({args_s})": 1.0}, val_lt, False, frozenset({cid_lt})))
                            q_ineqs.append(({f"{fn_lt}({args_s})": -1.0}, -val_lt, False, frozenset({cid_lt})))
                    if len(q_ineqs) >= 2:
                        u_hit, u_cids = _fourier_motzkin_unsat(q_ineqs)
                        if u_hit:
                            conflict_ids.update(u_cids)
                            reasons.append(
                                f"quantified linear symbolic system UNSAT at witness {w_env}: {sorted(u_cids)}"
                            )
                            found_fm_quant = True
                            break

            # Bounded step-unrolling for shifted recurrences like `f(x + 1) >= f(x) + 1` vs `f(x) <= 10`!
            if not found_fm_quant and len(all_q_vars) == 1:
                has_shifted_call = any(
                    isinstance(sub, ast.Call)
                    and any(isinstance(a, ast.BinOp) for a in sub.args)
                    for lhs_a, _, rhs_a, _, _, _, _ in raw_cmps
                    for sub in list(ast.walk(lhs_a)) + list(ast.walk(rhs_a))
                )
                if has_shifted_call:
                    v0 = all_q_vars[0]
                    unrolled: list[tuple[dict[str, float], float, bool, frozenset[str]]] = []
                    for step_val in range(0, 15):
                        s_env = {v0: float(step_val)}
                        for lhs_a, op_a, rhs_a, cid_a, g_a, u_a, _qv_a in raw_cmps:
                            if g_a and not _guard_holds_for_point(g_a, s_env, {}):
                                continue
                            unrolled.extend(_linear_ineqs_from_cmp(lhs_a, op_a, rhs_a, cid_a, s_env))
                    if len(unrolled) >= 2:
                        u_hit, u_cids = _fourier_motzkin_unsat(unrolled)
                        if u_hit:
                            conflict_ids.update(u_cids)
                            reasons.append(f"quantified recurrence UNSAT across {sorted(u_cids)}")

    # Check 4c: Monotonicity contradictions (strictly inc vs dec, constant fn, or concrete/smoke point clash).
    for fn_name, dirs in sorted(mono_fn_dirs.items()):
        inc_ids = [c for d, c in dirs if d == "inc"]
        dec_ids = [c for d, c in dirs if d == "dec"]
        if inc_ids and dec_ids:
            conflict_ids.update(inc_ids)
            conflict_ids.update(dec_ids)
            reasons.append(f"contradictory monotonicity on {fn_name}: {inc_ids} vs {dec_ids}")
        # Strictly monotonic function cannot be constant `f(x) == c` everywhere.
        for op_u, _val_u, cid_u, guard_u in universal_fn_bounds.get(fn_name, []):
            if op_u == "==" and not guard_u:
                conflict_ids.add(cid_u)
                conflict_ids.update(c for _, c in dirs)
                reasons.append(f"strictly monotonic {fn_name} contradicts constant equality {cid_u}")
        # Check pairs of concrete 1-arg points against monotonicity direction.
        pts_1d: list[tuple[float, float, str]] = []
        for pt_v, arg_env, cid_p in point_fn_eqs.get(fn_name, []):
            if len(arg_env) == 1:
                pts_1d.append((next(iter(arg_env.values())), pt_v, cid_p))
        for i in range(len(pts_1d)):
            x1, y1, c1 = pts_1d[i]
            for j in range(i + 1, len(pts_1d)):
                x2, y2, c2 = pts_1d[j]
                if abs(x1 - x2) <= 1e-12:
                    continue
                if x1 > x2:
                    x1, y1, c1, x2, y2, c2 = x2, y2, c2, x1, y1, c1
                if inc_ids and not (y1 < y2):
                    conflict_ids.update(inc_ids + [c1, c2])
                    reasons.append(f"strictly increasing {fn_name} contradicts points {c1} and {c2}")
                if dec_ids and not (y1 > y2):
                    conflict_ids.update(dec_ids + [c1, c2])
                    reasons.append(f"strictly decreasing {fn_name} contradicts points {c1} and {c2}")

    # Check 4d: Path predicate contradictions (`must_modify(p)` vs `must_not_modify(p)`).
    for p, pos_cids in sorted(path_pred_pos.items()):
        if p in path_pred_neg:
            conflict_ids.update(pos_cids)
            conflict_ids.update(path_pred_neg[p])
            reasons.append(f"contradictory path predicates on {p}: {pos_cids} vs {path_pred_neg[p]}")

    # Check 5: Universal function bounds vs each other, vs concrete points, AND output bounds vs smoke_examples.
    for fn_name, u_bounds in sorted(universal_fn_bounds.items()):
        for i in range(len(u_bounds)):
            op1, v1, cid1, g1 = u_bounds[i]
            for j in range(i + 1, len(u_bounds)):
                op2, v2, cid2, g2 = u_bounds[j]
                if _guards_overlap(g1, g2) and _bounds_conflict(op1, v1, op2, v2):
                    conflict_ids.update((cid1, cid2))
                    reasons.append(
                        f"universal formal_constraint conflict on {fn_name}: {cid1} ({op1} {v1}) vs {cid2} ({op2} {v2})"
                    )
        for op_u, val_u, cid_u, guard_u in u_bounds:
            for pt_v, arg_env, cid_p in point_fn_eqs.get(fn_name, []):
                if _guard_holds_for_point(guard_u, arg_env) and _bounds_conflict(op_u, val_u, "==", pt_v):
                    conflict_ids.update((cid_u, cid_p))
                    reasons.append(
                        f"formal_constraint {cid_u} ({fn_name} {op_u} {val_u}) contradicts {cid_p} ({fn_name} == {pt_v})"
                    )
            for sm in smoke_examples:
                exp = sm.get("expect")
                sm_in = sm.get("input")
                sm_env: dict[str, float] = {}
                if isinstance(sm_in, Mapping):
                    for k, v in sm_in.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            sm_env[str(k)] = float(v)
                if isinstance(exp, (int, float)) and not isinstance(exp, bool):
                    if _guard_holds_for_point(guard_u, sm_env, sm_in if isinstance(sm_in, Mapping) else None) and _bounds_conflict(op_u, val_u, "==", float(exp)):
                        sm_id = str(sm.get("ac_id") or "smoke_example")
                        conflict_ids.update((cid_u, sm_id))
                        reasons.append(
                            f"formal_constraint {cid_u} ({fn_name} {op_u} {val_u}) contradicts smoke_example {sm_id} (expect={exp})"
                        )

    # Check output-aliased & dict-field numeric bounds against smoke_examples.
    for lk, items in sorted(num_bounds.items()):
        for op_u, val_u, cid_u, guard_u in items:
            for sm in smoke_examples:
                exp = sm.get("expect")
                sm_in = sm.get("input")
                sm_env = {}
                if isinstance(sm_in, Mapping):
                    for k, v in sm_in.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            sm_env[str(k)] = float(v)
                if not _guard_holds_for_point(guard_u, sm_env, sm_in if isinstance(sm_in, Mapping) else None):
                    continue
                target_val: float | None = None
                if (lk == "__output__" or lk.lower() in _OUTPUT_VAR_ALIASES) and isinstance(exp, (int, float)) and not isinstance(exp, bool):
                    target_val = float(exp)
                elif isinstance(exp, Mapping) and lk in exp and isinstance(exp[lk], (int, float)) and not isinstance(exp[lk], bool):
                    target_val = float(exp[lk])
                if target_val is not None and _bounds_conflict(op_u, val_u, "==", target_val):
                    sm_id = str(sm.get("ac_id") or "smoke_example")
                    conflict_ids.update((cid_u, sm_id))
                    reasons.append(
                        f"formal_constraint {cid_u} ({lk} {op_u} {val_u}) contradicts smoke_example {sm_id} (expect={target_val})"
                    )

    return conflict_ids, reasons


