"""Safe total arithmetic expressions, selectors, templates and matchers.

Implements SPEC.md §4.1.2: a total, side-effect-free, non-Turing-complete AST
over ``+ - * / min max abs round floor ceil`` for integers, floats and
fixed-point decimals, plus declarative observation selectors, ``$gen.*``
templates and the full matcher vocabulary (fail-closed on Phase-2 matchers).
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError


class SafeExprError(ValueError):
    """An expression, selector or matcher is malformed or unsafe."""


class UnsupportedCapabilityError(ValueError):
    """A Phase-2 matcher was selected in v1.0."""


MAX_AST_NODES = 256
MAX_AST_DEPTH = 32
ALLOWED_FUNCTIONS = frozenset({"min", "max", "abs", "round", "floor", "ceil"})
UNSUPPORTED_MATCHERS = frozenset({"pixel_delta_gte", "non_blank_entropy_gte"})

_ALLOWED_NODE_TYPES = (
    ast.Expression,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
)
_ALLOWED_NODE_SET = frozenset(_ALLOWED_NODE_TYPES)

_MISSING = object()

_GEN_REF_RE = re.compile(r"\$gen\.([A-Za-z0-9_]+)")
_PATH_TOKEN_RE = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def _ensure_finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise SafeExprError("non-finite arithmetic result")
    if isinstance(value, Decimal) and not value.is_finite():
        raise SafeExprError("non-finite decimal result")
    return value


def _to_decimal(value: Any) -> Decimal:
    if not _is_number(value):
        raise SafeExprError(f"expected a number, got {type(value).__name__}")
    if isinstance(value, bool):
        raise SafeExprError("booleans are not numbers")
    if isinstance(value, Decimal):
        return _ensure_finite(value)
    if isinstance(value, int):
        return Decimal(value)
    if not math.isfinite(value):
        raise SafeExprError("non-finite number")
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:  # pragma: no cover - defensive
        raise SafeExprError("number is not representable as Decimal") from exc


def _coerce_binary(left: Any, right: Any) -> tuple[Any, Any]:
    if not _is_number(left):
        raise SafeExprError(f"expected a number, got {type(left).__name__}")
    if not _is_number(right):
        raise SafeExprError(f"expected a number, got {type(right).__name__}")
    if isinstance(left, Decimal) or isinstance(right, Decimal):
        return _to_decimal(left), _to_decimal(right)
    return _ensure_finite(left), _ensure_finite(right)


# ---------------------------------------------------------------------------
# AST validation and evaluation
# ---------------------------------------------------------------------------


def _validate_tree(tree: ast.AST) -> None:
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise SafeExprError(
            f"expression has {len(nodes)} AST nodes, limit is {MAX_AST_NODES}"
        )
    for node in nodes:
        if type(node) not in _ALLOWED_NODE_SET:
            raise SafeExprError(
                f"unsupported AST node {type(node).__name__} is not permitted"
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise SafeExprError("only bare function names may be called")
            if node.keywords:
                raise SafeExprError("keyword arguments are not permitted")
            if node.func.id not in ALLOWED_FUNCTIONS:
                raise SafeExprError(
                    f"function {node.func.id!r} is not permitted"
                )
        if isinstance(node, ast.Name):
            name = node.id
            if "__" in name or name.startswith("_"):
                raise SafeExprError(f"private name {name!r} is not permitted")

    def _depth(node: ast.AST) -> int:
        children = list(ast.iter_child_nodes(node))
        if not children:
            return 1
        return 1 + max(_depth(child) for child in children)

    depth = _depth(tree)
    if depth > MAX_AST_DEPTH:
        raise SafeExprError(
            f"expression nesting depth {depth} exceeds {MAX_AST_DEPTH}"
        )


def _eval_node(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)

    if isinstance(node, ast.Constant):
        value = node.value
        # ``type(...) is`` keeps bool out: type(True) is bool, not int.
        if type(value) is int:
            return value
        if type(value) is float:
            if not math.isfinite(value):
                raise SafeExprError("non-finite float literal is not permitted")
            return value
        raise SafeExprError(
            f"constant of type {type(value).__name__} is not permitted"
        )

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise SafeExprError(f"unknown name {node.id!r}")
        value = env[node.id]
        if not _is_number(value):
            raise SafeExprError(
                f"name {node.id!r} is not numeric ({type(value).__name__})"
            )
        return _ensure_finite(value)

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, env)
        if not _is_number(operand):
            raise SafeExprError("unary operator requires a numeric operand")
        if isinstance(node.op, ast.UAdd):
            return _ensure_finite(+operand)
        if isinstance(node.op, ast.USub):
            return _ensure_finite(-operand)
        raise SafeExprError(f"unsupported unary operator {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        a, b = _coerce_binary(left, right)
        try:
            if isinstance(node.op, ast.Add):
                return _ensure_finite(a + b)
            if isinstance(node.op, ast.Sub):
                return _ensure_finite(a - b)
            if isinstance(node.op, ast.Mult):
                return _ensure_finite(a * b)
            if isinstance(node.op, ast.Div):
                if b == 0:
                    raise SafeExprError("division by zero")
                return _ensure_finite(a / b)
        except (InvalidOperation, ZeroDivisionError, OverflowError) as exc:
            raise SafeExprError(f"arithmetic error: {exc}") from exc
        raise SafeExprError(f"unsupported binary operator {type(node.op).__name__}")

    if isinstance(node, ast.Call):
        function = node.func.id  # validated by _validate_tree
        args = [_eval_node(argument, env) for argument in node.args]
        return _call_function(function, args)

    raise SafeExprError(f"unsupported AST node {type(node).__name__}")


def _call_function(name: str, args: list[Any]) -> Any:
    if name in {"min", "max"}:
        if len(args) < 1:
            raise SafeExprError(f"{name}() requires at least one argument")
        for value in args:
            if not _is_number(value):
                raise SafeExprError(f"{name}() arguments must be numeric")
        decorated = list(args)
        if any(isinstance(value, Decimal) for value in decorated):
            decorated = [_to_decimal(value) for value in decorated]
        result = min(decorated) if name == "min" else max(decorated)
        return _ensure_finite(result)

    if name == "abs":
        if len(args) != 1:
            raise SafeExprError("abs() requires exactly one argument")
        value = args[0]
        if not _is_number(value):
            raise SafeExprError("abs() requires a numeric argument")
        return _ensure_finite(abs(value))

    if name in {"floor", "ceil"}:
        if len(args) != 1:
            raise SafeExprError(f"{name}() requires exactly one argument")
        value = args[0]
        if not _is_number(value):
            raise SafeExprError(f"{name}() requires a numeric argument")
        return math.floor(value) if name == "floor" else math.ceil(value)

    if name == "round":
        if len(args) not in (1, 2):
            raise SafeExprError("round() takes one or two arguments")
        value = args[0]
        if not _is_number(value):
            raise SafeExprError("round() requires a numeric first argument")
        if len(args) == 1:
            return _ensure_finite(round(value))
        ndigits = args[1]
        if type(ndigits) is not int:
            raise SafeExprError("round() ndigits must be an integer")
        return _ensure_finite(round(value, ndigits))

    raise SafeExprError(f"function {name!r} is not permitted")


def _validate_env(env: Mapping[str, Any]) -> None:
    if not isinstance(env, Mapping):
        raise SafeExprError("environment must be a mapping")
    for key in env:
        if not isinstance(key, str) or "__" in key or key.startswith("_"):
            raise SafeExprError(f"unsafe environment name {key!r}")


def eval_safe_expr(expr: str, env: Mapping[str, Any]) -> int | float | Decimal:
    """Evaluate ``expr`` with a strict whitelist; fail closed on anything else."""

    if not isinstance(expr, str) or not expr.strip():
        raise SafeExprError("expression must be a non-empty string")
    _validate_env(env)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise SafeExprError(f"invalid expression syntax: {exc.msg}") from exc
    _validate_tree(tree)
    result = _eval_node(tree, env)
    if not _is_number(result):
        raise SafeExprError("expression did not produce a number")
    return _ensure_finite(result)


# ---------------------------------------------------------------------------
# Selectors and templates
# ---------------------------------------------------------------------------


def _json_tokens(path: str) -> list[str]:
    tokens: list[str] = []
    for match in _PATH_TOKEN_RE.finditer(path):
        tokens.append(match.group(1) if match.group(1) is not None else match.group(2))
    return tokens


def _apply_json_path(root: Any, path: str) -> Any:
    if not path:
        return root
    current = root
    for token in _json_tokens(path):
        if isinstance(current, Mapping):
            if token in current:
                current = current[token]
                continue
            if token.isdigit() and int(token) in current:
                current = current[int(token)]
                continue
            return _MISSING
        if isinstance(current, (list, tuple)):
            try:
                current = current[int(token)]
            except (ValueError, IndexError):
                return _MISSING
            continue
        return _MISSING
    return current


def _mapping_get(container: Any, key: str) -> Any:
    if isinstance(container, Mapping) and key in container:
        return container[key]
    return _MISSING


def _header_get(headers: Any, name: str) -> Any:
    if not isinstance(headers, Mapping):
        return _MISSING
    if name in headers:
        return headers[name]
    lowered = name.lower()
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == lowered:
            return value
    return _MISSING


def resolve_selector(
    selector: str,
    observation: Mapping[str, Any],
    env: Mapping[str, Any] | None = None,
) -> tuple[bool, Any]:
    """Resolve a declarative selector against an observation and env."""

    if not isinstance(selector, str) or not selector.strip():
        return False, None
    text = selector.strip()
    if text.startswith("$"):
        text = text[1:]
    if not text:
        return False, None
    if not isinstance(observation, Mapping):
        observation = {}

    if text.startswith("gen."):
        name = text[4:]
        if env is not None:
            if isinstance(env, Mapping):
                nested = env.get("gen")
                source = nested if isinstance(nested, Mapping) else env
                value = _mapping_get(source, name)
                if value is not _MISSING:
                    return True, value
        nested = observation.get("gen")
        if isinstance(nested, Mapping):
            value = _mapping_get(nested, name)
            if value is not _MISSING:
                return True, value
        return False, None

    if text == "exit_code":
        value = observation.get("exit_code")
        if value is _MISSING or "exit_code" not in observation:
            return False, None
        return True, value

    if text.startswith("stdout."):
        stdout = observation.get("stdout")
        rest = text[len("stdout.") :]
        if rest == "exit_code":
            value = _mapping_get(stdout, "exit_code")
            return (True, value) if value is not _MISSING else _flat_exit(observation)
        if rest == "text":
            value = _mapping_get(stdout, "text")
            return (True, value) if value is not _MISSING else (False, None)
        if rest == "json":
            value = _mapping_get(stdout, "json")
            return (True, value) if value is not _MISSING else (False, None)
        if rest.startswith("json.$.") or rest.startswith("json."):
            root = _mapping_get(stdout, "json")
            if root is _MISSING:
                return False, None
            path = rest[len("json.") :]
            if path.startswith("$."):
                path = path[2:]
            elif path.startswith("$"):
                path = path[1:]
            value = _apply_json_path(root, path)
            return (True, value) if value is not _MISSING else (False, None)
        return False, None

    if text.startswith("response."):
        response = observation.get("response")
        rest = text[len("response.") :]
        if rest == "status":
            value = _mapping_get(response, "status")
            return (True, value) if value is not _MISSING else (False, None)
        if rest.startswith("headers."):
            headers = _mapping_get(response, "headers")
            if headers is _MISSING:
                return False, None
            value = _header_get(headers, rest[len("headers.") :])
            return (True, value) if value is not _MISSING else (False, None)
        if rest == "json":
            value = _mapping_get(response, "json")
            return (True, value) if value is not _MISSING else (False, None)
        if rest.startswith("json.$.") or rest.startswith("json."):
            root = _mapping_get(response, "json")
            if root is _MISSING:
                return False, None
            path = rest[len("json.") :]
            if path.startswith("$."):
                path = path[2:]
            elif path.startswith("$"):
                path = path[1:]
            value = _apply_json_path(root, path)
            return (True, value) if value is not _MISSING else (False, None)
        return False, None

    if text == "status":
        response = observation.get("response")
        value = _mapping_get(response, "status")
        return (True, value) if value is not _MISSING else (False, None)

    if text == "stdout":
        value = observation.get("stdout")
        return (True, value) if value is not _MISSING else (False, None)

    return False, None


def _flat_exit(observation: Mapping[str, Any]) -> tuple[bool, Any]:
    if "exit_code" in observation:
        return True, observation["exit_code"]
    return False, None


def render_template(
    template: Any,
    gen_values: Mapping[str, Any],
    *,
    stringify_argv: bool = False,
) -> Any:
    """Substitute ``$gen.<name>`` references inside declarative templates."""

    values = gen_values if isinstance(gen_values, Mapping) else {}

    def _render_string(text: str) -> Any:
        match = _GEN_REF_RE.fullmatch(text)
        if match:
            name = match.group(1)
            if name not in values:
                return text
            value = values[name]
            return str(value) if stringify_argv else value

        def _replace(found: re.Match[str]) -> str:
            name = found.group(1)
            if name not in values:
                return found.group(0)
            value = values[name]
            return "" if value is None else str(value)

        return _GEN_REF_RE.sub(_replace, text)

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return _render_string(node)
        if isinstance(node, Mapping):
            return {key: _walk(value) for key, value in node.items()}
        if isinstance(node, list):
            return [_walk(value) for value in node]
        if isinstance(node, tuple):
            return [_walk(value) for value in node]
        if stringify_argv:
            return "" if node is None else str(node)
        return node

    return _walk(template)


# ---------------------------------------------------------------------------
# Matchers
# ---------------------------------------------------------------------------


def _strict_eq(actual: Any, expected: Any) -> bool:
    """Equality with strict bool-vs-int separation."""

    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual is expected
    if _is_number(actual) and _is_number(expected):
        return _to_decimal(actual) == _to_decimal(expected)
    if actual is None or expected is None:
        return actual is None and expected is None
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_eq(a, b) for a, b in zip(actual, expected)
        )
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        if set(actual) != set(expected):
            return False
        return all(_strict_eq(actual[key], expected[key]) for key in actual)
    if type(actual) is not type(expected):
        return False
    return bool(actual == expected)


def _resolve_operand(
    spec: Any,
    *,
    env: Mapping[str, Any] | None,
    observation: Mapping[str, Any] | None,
) -> Any:
    if isinstance(spec, Mapping) and set(spec.keys()) == {"expr"}:
        expression = spec["expr"]
        if not isinstance(expression, str):
            raise SafeExprError("expr matcher value must be a string")
        return eval_safe_expr(expression, env or {})
    if isinstance(spec, str) and spec.startswith("$"):
        found, value = resolve_selector(spec, observation or {}, env)
        if not found:
            return _MISSING
        return value
    if isinstance(spec, Mapping):
        return {
            key: _resolve_operand(value, env=env, observation=observation)
            for key, value in spec.items()
        }
    if isinstance(spec, list):
        return [
            _resolve_operand(value, env=env, observation=observation)
            for value in spec
        ]
    return spec


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."


def _numeric_pair(actual: Any, expected: Any) -> tuple[Decimal, Decimal] | None:
    if not _is_number(actual) or not _is_number(expected):
        return None
    return _to_decimal(actual), _to_decimal(expected)


def _unsupported_matcher(name: str) -> UnsupportedCapabilityError:
    return UnsupportedCapabilityError(
        f"matcher {name!r} is a Phase-2 capability and fails closed in v1.0"
    )


def _eval_single_matcher(
    actual: Any,
    op: str,
    spec: Any,
    *,
    env: Mapping[str, Any] | None,
    observation: Mapping[str, Any] | None,
) -> tuple[bool, str]:
    if op in UNSUPPORTED_MATCHERS:
        raise _unsupported_matcher(op)

    if op in {"all", "any"}:
        sub_matchers = spec if isinstance(spec, (list, tuple)) else [spec]
        if not sub_matchers:
            return False, f"{op} requires at least one matcher"
        results = [
            evaluate_matcher(
                actual,
                sub,
                env=env,
                observation=observation,
            )
            for sub in sub_matchers
        ]
        if op == "all":
            failed = [(ok, reason) for ok, reason in results if not ok]
            return (not failed), (failed[0][1] if failed else "all matched")
        passed = [(ok, reason) for ok, reason in results if ok]
        return (bool(passed)), (passed[0][1] if passed else "any: no matcher passed")

    if op == "not":
        ok, reason = evaluate_matcher(actual, spec, env=env, observation=observation)
        return (not ok), f"not({reason})"

    expected = _resolve_operand(spec, env=env, observation=observation)

    if op == "eq" or op == "neq":
        if expected is _MISSING:
            return False, f"{op}: unresolved reference"
        matched = _strict_eq(actual, expected)
        if op == "neq":
            return (not matched), (
                "neq matched" if not matched else f"neq: {_short(actual)} == {_short(expected)}"
            )
        return matched, (
            "eq matched" if matched else f"eq: {_short(actual)} != {_short(expected)}"
        )

    if op in {"lt", "lte", "gt", "gte"}:
        if expected is _MISSING:
            return False, f"{op}: unresolved reference"
        pair = _numeric_pair(actual, expected)
        if pair is None:
            return False, f"{op} requires numeric operands"
        left, right = pair
        if op == "lt":
            matched = left < right
        elif op == "lte":
            matched = left <= right
        elif op == "gt":
            matched = left > right
        else:
            matched = left >= right
        return matched, (
            f"{op} matched" if matched else f"{op}: {_short(actual)} vs {_short(expected)}"
        )

    if op == "approx":
        tolerance: Any = 1e-9
        if isinstance(expected, Mapping) and "value" in expected:
            tolerance = expected.get("tol", 1e-9)
            expected = expected["value"]
        if expected is _MISSING:
            return False, "approx: unresolved reference"
        pair = _numeric_pair(actual, expected)
        if pair is None or not _is_number(tolerance):
            return False, "approx requires numeric operands and tolerance"
        matched = abs(pair[0] - pair[1]) <= _to_decimal(tolerance)
        return matched, (
            "approx matched"
            if matched
            else f"approx: {_short(actual)} not within {_short(tolerance)} of {_short(expected)}"
        )

    if op in {"in", "not_in"}:
        if expected is _MISSING:
            return False, f"{op}: unresolved reference"
        if isinstance(expected, (list, tuple, set, frozenset)):
            matched = any(_strict_eq(actual, item) for item in expected)
        elif isinstance(expected, Mapping):
            matched = actual in expected
        elif isinstance(expected, str) and isinstance(actual, str):
            matched = actual in expected
        else:
            return False, f"{op} requires a collection on the right-hand side"
        if op == "not_in":
            return (not matched), (
                "not_in matched" if not matched else f"not_in: {_short(actual)} present"
            )
        return matched, (
            "in matched" if matched else f"in: {_short(actual)} absent"
        )

    if op == "contains":
        if expected is _MISSING:
            return False, "contains: unresolved reference"
        if isinstance(actual, str) and isinstance(expected, str):
            matched = expected in actual
        elif isinstance(actual, Mapping):
            if isinstance(expected, Mapping):
                matched = all(
                    key in actual and _strict_eq(actual[key], value)
                    for key, value in expected.items()
                )
            else:
                matched = expected in actual
        elif isinstance(actual, (list, tuple, set, frozenset)):
            matched = any(_strict_eq(item, expected) for item in actual)
        else:
            return False, "contains requires a string, mapping or collection"
        return matched, (
            "contains matched" if matched else f"contains: {_short(expected)} missing"
        )

    if op == "matches_schema":
        if not isinstance(expected, Mapping):
            return False, "matches_schema requires a schema mapping"
        try:
            validator = Draft202012Validator(dict(expected))
            matched = validator.is_valid(actual)
        except SchemaError as exc:
            return False, f"matches_schema: invalid schema: {exc.message}"
        return matched, ("matches_schema matched" if matched else "matches_schema failed")

    if op in {"len_eq", "len_gte"}:
        if expected is _MISSING or not isinstance(expected, int) or isinstance(expected, bool):
            return False, f"{op} requires an integer on the right-hand side"
        try:
            size = len(actual)
        except TypeError:
            return False, f"{op} requires a sized value"
        matched = size == expected if op == "len_eq" else size >= expected
        return matched, (
            f"{op} matched" if matched else f"{op}: len={size}, expected {_short(expected)}"
        )

    if op == "sum_eq":
        if expected is _MISSING:
            return False, "sum_eq: unresolved reference"
        if not isinstance(actual, (list, tuple)):
            return False, "sum_eq requires a list or tuple"
        total = Decimal(0)
        for item in actual:
            if not _is_number(item):
                return False, "sum_eq requires numeric items"
            total += _to_decimal(item)
        matched = _strict_eq(total, expected)
        return matched, (
            "sum_eq matched" if matched else f"sum_eq: {total} != {_short(expected)}"
        )

    if op == "monotonic_non_decreasing":
        if not isinstance(actual, (list, tuple)):
            return False, "monotonic_non_decreasing requires a list or tuple"
        if any(not _is_number(item) for item in actual):
            return False, "monotonic_non_decreasing requires numeric items"
        values = [_to_decimal(item) for item in actual]
        matched = all(values[i] <= values[i + 1] for i in range(len(values) - 1))
        return matched, (
            "monotonic_non_decreasing matched"
            if matched
            else "monotonic_non_decreasing failed"
        )

    raise SafeExprError(f"unsupported matcher {op!r}")


def evaluate_matcher(
    actual: Any,
    matcher: Mapping[str, Any],
    *,
    env: Mapping[str, Any] | None = None,
    observation: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Evaluate a declarative matcher mapping, returning ``(ok, reason)``."""

    if not isinstance(matcher, Mapping):
        raise SafeExprError("matcher must be a mapping")
    if not matcher:
        return False, "empty matcher"
    if set(matcher.keys()) == {"expr"}:
        expression = matcher["expr"]
        if not isinstance(expression, str):
            raise SafeExprError("expr matcher value must be a string")
        expected = eval_safe_expr(expression, env or {})
        matched = _strict_eq(actual, expected)
        return matched, (
            "expr matched" if matched else f"expr: {_short(actual)} != {_short(expected)}"
        )

    reasons: list[str] = []
    all_ok = True
    for op, spec in matcher.items():
        if not isinstance(op, str):
            raise SafeExprError("matcher keys must be strings")
        ok, reason = _eval_single_matcher(
            actual, op, spec, env=env, observation=observation
        )
        if not ok:
            all_ok = False
            reasons.append(reason)
    if all_ok:
        return True, "matched"
    return False, "; ".join(reasons)


# ---------------------------------------------------------------------------
# Postconditions
# ---------------------------------------------------------------------------


def _expression_env(gen_values: Mapping[str, Any] | None) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if isinstance(gen_values, Mapping):
        for key, value in gen_values.items():
            if (
                isinstance(key, str)
                and "__" not in key
                and not key.startswith("_")
                and _is_number(value)
            ):
                values[key] = value
        values["gen"] = gen_values
    else:
        values["gen"] = {}
    return values


def evaluate_postcondition(
    postcondition: Mapping[str, Any],
    observation: Mapping[str, Any],
    gen_values: Mapping[str, Any],
) -> tuple[bool, str]:
    """Evaluate one ``{lhs, op, rhs}`` property postcondition declaration."""

    if not isinstance(postcondition, Mapping):
        raise SafeExprError("postcondition must be a mapping")
    env = _expression_env(gen_values)
    lhs = postcondition.get("lhs")
    if not isinstance(lhs, str):
        raise SafeExprError("postcondition requires a string 'lhs' selector")
    found, actual = resolve_selector(lhs, observation, env=env)
    if not found:
        return False, f"selector not found: {lhs}"

    if "matcher" in postcondition:
        return evaluate_matcher(
            actual, postcondition["matcher"], env=env, observation=observation
        )

    op = postcondition.get("op")
    if not isinstance(op, str) or not op:
        raise SafeExprError("postcondition requires a string 'op'")
    if "rhs" not in postcondition:
        raise SafeExprError("postcondition requires 'rhs'")
    return evaluate_matcher(
        actual, {op: postcondition["rhs"]}, env=env, observation=observation
    )


__all__ = [
    "ALLOWED_FUNCTIONS",
    "MAX_AST_DEPTH",
    "MAX_AST_NODES",
    "SafeExprError",
    "UNSUPPORTED_MATCHERS",
    "UnsupportedCapabilityError",
    "eval_safe_expr",
    "evaluate_matcher",
    "evaluate_postcondition",
    "render_template",
    "resolve_selector",
]
