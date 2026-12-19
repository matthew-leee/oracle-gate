"""Safe total arithmetic, selector, template and matcher grammar tests."""

from __future__ import annotations

from decimal import Decimal

import pytest

from oracle_gate.expr_eval import (
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    SafeExprError,
    UnsupportedCapabilityError,
    eval_safe_expr,
    evaluate_matcher,
    evaluate_postcondition,
    render_template,
    resolve_selector,
)

OBSERVATION = {
    "exit_code": 0,
    "stdout": {
        "exit_code": 0,
        "text": "hello world",
        "json": {"a": {"b": [10, 20]}},
    },
    "response": {
        "status": 200,
        "headers": {"X-Trace": "abc-123"},
        "json": {"id": "eval-1", "fee_cents": 50, "items": [{"n": 1}, {"n": 2}]},
    },
}


def test_arithmetic_and_precedence():
    assert eval_safe_expr("1 + 2 * 3", {}) == 7
    assert eval_safe_expr("(1 + 2) * 3", {}) == 9
    assert eval_safe_expr("-4 + 10", {}) == 6
    assert eval_safe_expr("1 / 2", {}) == 0.5


def test_names_and_decimal_arithmetic():
    assert eval_safe_expr("qty * 5", {"qty": 10}) == 50
    assert eval_safe_expr("a + b", {"a": Decimal("1.1"), "b": Decimal("2.2")}) == Decimal(
        "3.3"
    )
    assert eval_safe_expr("a / b", {"a": Decimal("1"), "b": Decimal("4")}) == Decimal(
        "0.25"
    )


def test_math_functions():
    assert eval_safe_expr("min(3, 1, 2)", {}) == 1
    assert eval_safe_expr("max(3, 1, 2)", {}) == 3
    assert eval_safe_expr("abs(-7)", {}) == 7
    assert eval_safe_expr("round(2.6)", {}) == 3
    assert eval_safe_expr("round(qty * 5, 0)", {"qty": Decimal("10.4")}) == Decimal("52")
    assert eval_safe_expr("floor(2.9)", {}) == 2
    assert eval_safe_expr("ceil(2.1)", {}) == 3


def test_division_by_zero_fails_closed():
    with pytest.raises(SafeExprError):
        eval_safe_expr("1 / 0", {})
    with pytest.raises(SafeExprError):
        eval_safe_expr("a / b", {"a": Decimal("1"), "b": Decimal("0")})


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os')",
        "open('/etc/passwd')",
        "a.b",
        "a[0]",
        "(lambda: 1)()",
        "[x for x in y]",
        "min(*args)",
        "min(x=1)",
        "True",
        "'text'",
        "1j",
        "None",
        "1e999",
        "_private",
        "unknown_name",
    ],
)
def test_unsafe_or_unknown_expressions_are_rejected(expression: str):
    with pytest.raises(SafeExprError):
        eval_safe_expr(expression, {"a": 1, "args": [1, 2], "y": [1]})


def test_ast_node_and_depth_limits_are_enforced():
    wide = " + ".join(["1"] * (MAX_AST_NODES + 10))
    with pytest.raises(SafeExprError):
        eval_safe_expr(wide, {})
    deep = "-" * (MAX_AST_DEPTH + 5) + "1"
    with pytest.raises(SafeExprError):
        eval_safe_expr(deep, {})


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        ("$stdout.exit_code", 0),
        ("$exit_code", 0),
        ("exit_code", 0),
        ("$stdout.text", "hello world"),
        ("stdout.text", "hello world"),
        ("$stdout.json.$.a.b[1]", 20),
        ("stdout.json.$.a.b[0]", 10),
        ("$response.status", 200),
        ("response.status", 200),
        ("$response.headers.X-Trace", "abc-123"),
        ("$response.headers.x-trace", "abc-123"),
        ("$response.json.$.id", "eval-1"),
        ("response.json.$.items[1].n", 2),
    ],
)
def test_resolve_selector(selector: str, expected):
    found, value = resolve_selector(selector, OBSERVATION)
    assert found is True
    assert value == expected


def test_resolve_selector_gen_and_missing():
    found, value = resolve_selector("$gen.qty", OBSERVATION, {"gen": {"qty": 9}})
    assert (found, value) == (True, 9)
    assert resolve_selector("$response.json.$.missing", OBSERVATION) == (False, None)
    assert resolve_selector("$nonsense", OBSERVATION) == (False, None)
    assert resolve_selector("", OBSERVATION) == (False, None)


def test_render_template_nested_and_argv():
    template = {
        "body": {"samples": "$gen.samples", "label": "n=$gen.samples"},
        "items": ["$gen.qty", 3],
    }
    rendered = render_template(template, {"samples": 5, "qty": 2})
    assert rendered == {
        "body": {"samples": 5, "label": "n=5"},
        "items": [2, 3],
    }
    argv = render_template(["run", "$gen.qty"], {"qty": 7}, stringify_argv=True)
    assert argv == ["run", "7"]
    assert render_template("$gen.missing", {}) == "$gen.missing"


def test_eq_and_neq_keep_bool_and_int_distinct():
    assert evaluate_matcher(1, {"eq": 1})[0] is True
    assert evaluate_matcher(1, {"eq": 1.0})[0] is True
    assert evaluate_matcher(True, {"eq": 1})[0] is False
    assert evaluate_matcher(1, {"eq": True})[0] is False
    assert evaluate_matcher(True, {"eq": True})[0] is True
    assert evaluate_matcher(True, {"neq": 1})[0] is True
    assert evaluate_matcher(False, {"neq": 0})[0] is True


def test_comparison_and_approx_matchers():
    assert evaluate_matcher(2, {"lt": 3})[0] is True
    assert evaluate_matcher(3, {"lte": 3})[0] is True
    assert evaluate_matcher(4, {"gt": 3})[0] is True
    assert evaluate_matcher(3, {"gte": 3})[0] is True
    assert evaluate_matcher("3", {"gte": 3})[0] is False
    assert evaluate_matcher(1.0004, {"approx": {"value": 1.0, "tol": 0.001}})[0] is True
    assert evaluate_matcher(1.01, {"approx": {"value": 1.0, "tol": 0.001}})[0] is False


def test_collection_matchers():
    assert evaluate_matcher(2, {"in": [1, 2, 3]})[0] is True
    assert evaluate_matcher(4, {"not_in": [1, 2, 3]})[0] is True
    assert evaluate_matcher("abcdef", {"contains": "cd"})[0] is True
    assert evaluate_matcher({"a": 1, "b": 2}, {"contains": {"a": 1}})[0] is True
    assert evaluate_matcher([1, 2, 3], {"len_eq": 3})[0] is True
    assert evaluate_matcher([1, 2, 3], {"len_gte": 3})[0] is True
    assert evaluate_matcher([1, 2, 3], {"sum_eq": 6})[0] is True
    assert evaluate_matcher([0.1, 0.2], {"sum_eq": 0.3})[0] is True
    assert evaluate_matcher([1, 2, 2, 3], {"monotonic_non_decreasing": True})[0] is True
    assert evaluate_matcher([1, 3, 2], {"monotonic_non_decreasing": True})[0] is False


def test_matches_schema_matcher():
    schema = {
        "type": "object",
        "required": ["id"],
        "properties": {"id": {"type": "string"}},
    }
    assert evaluate_matcher({"id": "x"}, {"matches_schema": schema})[0] is True
    assert evaluate_matcher({"id": 1}, {"matches_schema": schema})[0] is False


def test_composition_matchers():
    assert evaluate_matcher(5, {"all": [{"gte": 1}, {"lte": 10}]})[0] is True
    assert evaluate_matcher(5, {"any": [{"lt": 1}, {"eq": 5}]})[0] is True
    assert evaluate_matcher(5, {"not": {"eq": 6}})[0] is True


def test_expr_and_selector_right_hand_sides():
    ok, _ = evaluate_matcher(
        50,
        {"eq": {"expr": "round(qty * 5, 0)"}},
        env={"qty": 10},
    )
    assert ok is True
    ok, _ = evaluate_matcher(200, {"eq": "$response.status"}, observation=OBSERVATION)
    assert ok is True
    ok, _ = evaluate_matcher(
        50, {"eq": "$response.json.$.fee_cents"}, observation=OBSERVATION
    )
    assert ok is True
    ok, _ = evaluate_matcher(1, {"eq": "$response.json.$.missing"}, observation=OBSERVATION)
    assert ok is False


def test_phase_two_matchers_fail_closed():
    with pytest.raises(UnsupportedCapabilityError):
        evaluate_matcher(0.5, {"pixel_delta_gte": 0.1})
    with pytest.raises(UnsupportedCapabilityError):
        evaluate_matcher(3.0, {"non_blank_entropy_gte": 1.0})


def test_unknown_matcher_is_a_safe_error():
    with pytest.raises(SafeExprError):
        evaluate_matcher(1, {"teleport": 1})


def test_evaluate_postcondition():
    ok, _ = evaluate_postcondition(
        {
            "lhs": "$response.json.$.fee_cents",
            "op": "eq",
            "rhs": {"expr": "round(qty * 5, 0)"},
        },
        OBSERVATION,
        {"qty": 10},
    )
    assert ok is True

    ok, reason = evaluate_postcondition(
        {"lhs": "$response.json.$.missing", "op": "eq", "rhs": 1},
        OBSERVATION,
        {},
    )
    assert ok is False
    assert "not found" in reason

    ok, _ = evaluate_postcondition(
        {"lhs": "$response.status", "op": "eq", "rhs": "$response.json.$.fee_cents"},
        OBSERVATION,
        {},
    )
    assert ok is False
