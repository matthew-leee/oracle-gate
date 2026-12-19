"""Dual-seed Hypothesis grader engine tests (SPEC.md §0.4, §4.1, §5.1)."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import time
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, Phase, given, seed, settings

from oracle_gate.hypothesis_grader import (
    ZERO_REGRESSION_HOLDOUTS_WARNING,
    PropertySpecError,
    build_strategy_from_generators,
    ephemeral_seed_int,
    grade_contract_holdouts,
    lane_sample_budgets,
    regression_seed_int,
)
from oracle_gate.sanitizer import sanitize_grade_bundle
from oracle_gate.schemas import validate_schema
from oracle_gate.yaml_io import load_structured_file, sha256_bytes

CONTRACT_SHA = "ab" * 32
PUBLIC_FAILURE_KEYS = {
    "ac_id",
    "category",
    "invariant",
    "seam",
    "failure_class",
    "source",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def draw_examples(strategy, *, count: int = 64, seed_value: int = 12345):
    drawn: list = []

    @given(strategy)
    @settings(
        max_examples=count,
        database=None,
        deadline=None,
        phases=[Phase.generate],
        derandomize=False,
        suppress_health_check=list(HealthCheck),
    )
    @seed(seed_value)
    def _collect(value):
        drawn.append(value)

    _collect()
    return drawn


def grader_config(regression: int = 8, ephemeral: int = 8) -> dict:
    return {
        "budgets": {
            "by_lane": {
                "standard": {
                    "property_samples_regression": regression,
                    "property_samples_ephemeral": ephemeral,
                },
                "high-risk": {
                    "property_samples_regression": regression,
                    "property_samples_ephemeral": ephemeral,
                },
            }
        }
    }


def simple_contract(
    *,
    lane: str = "standard",
    change_type: str = "bugfix",
    concrete_cases: list[dict] | None = None,
    property_generators: list[dict] | None = None,
    private_oracle_b: dict | None = None,
    acs: list[dict] | None = None,
):
    if acs is None:
        acs = [
            {
                "id": "AC-1",
                "ac_kind": "change",
                "description": "Reject invalid threshold input.",
            }
        ]
    contract = {
        "contract_version": "1.0",
        "task_id": "TASK-2026-042",
        "target_repo": "example/toy",
        "lane": lane,
        "change_type": change_type,
        "public_packet": {"acceptance_criteria": acs},
        "private_oracle_a": {
            "concrete_cases": list(concrete_cases or []),
            "property_generators": list(property_generators or []),
        },
    }
    if private_oracle_b is not None:
        contract["private_oracle_b"] = private_oracle_b
    return contract


def concrete_case(
    case_id: str = "CASE-A01",
    *,
    ac_id: str = "AC-1",
    seam: str = "api",
    input_payload: dict | None = None,
    expect: dict | None = None,
    **extra,
):
    case = {
        "id": case_id,
        "ac_id": ac_id,
        "category": "threshold_breach",
        "invariant": "trip_unhealthy_above_error_ratio_floor",
        "seam": seam,
        "input": input_payload if input_payload is not None else {"body": {"samples": 25}},
        "expect": expect if expect is not None else {"exit_code": {"eq": 0}},
    }
    case.update(extra)
    return case


def property_case(
    prop_id: str = "PROP-A01",
    *,
    ac_id: str = "AC-1",
    seam: str = "api",
    generators: dict | None = None,
    template: dict | None = None,
    postconditions: list[dict] | None = None,
    **extra,
):
    prop = {
        "id": prop_id,
        "ac_id": ac_id,
        "category": "property_invariant",
        "invariant": "property_invariant_holds",
        "seam": seam,
        "generators": generators or {"samples": {"type": "int_range", "min": 0, "max": 100}},
        "request_template": template
        if template is not None
        else {"body": {"samples": "$gen.samples"}},
        "postconditions": postconditions
        if postconditions is not None
        else [{"lhs": "$exit_code", "op": "eq", "rhs": 0}],
    }
    prop.update(extra)
    return prop


def ok_observation(ok: bool = True, **extra):
    observation = {
        "exit_code": 0,
        "stdout": {"exit_code": 0, "json": {"ok": ok}},
        "sut_healthy": True,
    }
    observation.update(extra)
    return observation


# ---------------------------------------------------------------------------
# Seed derivation
# ---------------------------------------------------------------------------


def test_seed_derivation_matches_exact_sha256_formula_and_varies():
    expected_regression = int.from_bytes(
        hashlib.sha256(f"{CONTRACT_SHA}||PROP-A01".encode("utf-8")).digest()[:8],
        "big",
    )
    assert regression_seed_int(CONTRACT_SHA, "PROP-A01") == expected_regression
    assert 0 <= expected_regression < 2**64
    assert regression_seed_int(CONTRACT_SHA, "PROP-A01") != regression_seed_int(
        CONTRACT_SHA, "PROP-A02"
    )
    assert regression_seed_int(CONTRACT_SHA, "PROP-A01") != regression_seed_int(
        "cd" * 32, "PROP-A01"
    )

    expected_ephemeral = int.from_bytes(
        hashlib.sha256(b"ephemeral-seed||PROP-A01").digest()[:8], "big"
    )
    assert ephemeral_seed_int("ephemeral-seed", "PROP-A01") == expected_ephemeral
    assert ephemeral_seed_int("ephemeral-seed", "PROP-A01") != ephemeral_seed_int(
        "other-seed", "PROP-A01"
    )
    assert ephemeral_seed_int("ephemeral-seed", "PROP-A01") != ephemeral_seed_int(
        "ephemeral-seed", "PROP-A02"
    )
    assert regression_seed_int("", "") == ephemeral_seed_int("", "")
    with pytest.raises(PropertySpecError):
        ephemeral_seed_int(42, "PROP-A01")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Generator compiler
# ---------------------------------------------------------------------------


def test_int_range_and_dependent_max_ref_draw_valid_values():
    specs = {
        "samples": {"type": "int_range", "min": 20, "max": 80},
        "errors": {"type": "int_range", "min": 0, "max_ref": "samples"},
        "qty": {"type": "int_range", "min": 1, "max": 60},
    }
    drawn = draw_examples(build_strategy_from_generators(specs), count=80)
    assert drawn
    for row in drawn:
        assert set(row) == {"samples", "errors", "qty"}
        assert isinstance(row["samples"], int)
        assert 20 <= row["samples"] <= 80
        assert 0 <= row["errors"] <= row["samples"]
        assert 1 <= row["qty"] <= 60
    assert len({row["samples"] for row in drawn}) > 1

    chained = draw_examples(
        build_strategy_from_generators(
            {
                "a": {"type": "int_range", "min": 1, "max": 5},
                "b": {"type": "int_range", "min": 0, "max_ref": "a"},
                "c": {"type": "int_range", "min": 0, "max_ref": "b"},
            }
        ),
        count=20,
    )
    assert all(0 <= row["c"] <= row["b"] <= row["a"] <= 5 for row in chained)

    # Clamping makes an otherwise inverted dynamic upper bound draw min_v.
    clamped = draw_examples(
        build_strategy_from_generators(
            {
                "small": {"type": "int_range", "min": 0, "max": 2},
                "big": {"type": "int_range", "min": 5, "max_ref": "small"},
            }
        ),
        count=12,
    )
    assert clamped and all(row["big"] == 5 for row in clamped)


@pytest.mark.parametrize(
    "specs",
    [
        {
            "a": {"type": "int_range", "min": 0, "max_ref": "b"},
            "b": {"type": "int_range", "min": 0, "max_ref": "a"},
        },
        {"a": {"type": "int_range", "min": 0, "max_ref": "a"}},
        {"a": {"type": "int_range", "min": 0, "max_ref": "missing"}},
        {
            "a": {"type": "float_range", "min": 0.0, "max": 1.0},
            "b": {"type": "int_range", "min": 0, "max_ref": "a"},
        },
        {
            "a": {"type": "enum", "values": [1, "two"]},
            "b": {"type": "int_range", "min": 0, "max_ref": "a"},
        },
        {"a": {"type": "int_range", "min": 5, "max": 1}},
        {"a": {"type": "int_range", "min": 0}},
        {"a": {"type": "int_range", "min": 0, "max": 2, "max_ref": "b"}, "b": {"type": "int_range", "min": 0, "max": 2}},
        {},
        {"_private": {"type": "int_range", "min": 0, "max": 1}},
        {"a": {"type": "unknown_generator"}},
    ],
)
def test_invalid_generator_specs_raise_property_spec_error(specs):
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(specs)


def test_float_range_draws_bounded_finite_floats():
    drawn = draw_examples(
        build_strategy_from_generators(
            {"ratio": {"type": "float_range", "min": -2.5, "max": 3.5}}
        ),
        count=40,
    )
    assert drawn
    assert all(
        isinstance(row["ratio"], float)
        and math.isfinite(row["ratio"])
        and -2.5 <= row["ratio"] <= 3.5
        for row in drawn
    )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"ratio": {"type": "float_range", "min": 2.0, "max": 1.0}}
        )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"ratio": {"type": "float_range", "min": float("nan"), "max": 1.0}}
        )


def test_decimal_range_preserves_exact_scale_and_decimal_values():
    drawn = draw_examples(
        build_strategy_from_generators(
            {
                "qty": {
                    "type": "decimal_range",
                    "min": "1.00",
                    "max": "2.50",
                    "scale": 2,
                }
            }
        ),
        count=40,
    )
    assert drawn
    for row in drawn:
        value = row["qty"]
        assert isinstance(value, Decimal)
        assert value.as_tuple().exponent == -2
        assert Decimal("1.00") <= value <= Decimal("2.50")
    assert len({row["qty"] for row in drawn}) > 1

    whole = draw_examples(
        build_strategy_from_generators(
            {"count": {"type": "decimal_range", "min": "1", "max": "5", "scale": 0}}
        ),
        count=8,
    )
    assert all(
        isinstance(row["count"], Decimal)
        and row["count"].as_tuple().exponent == 0
        for row in whole
    )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"qty": {"type": "decimal_range", "min": "1.234", "max": "1.234", "scale": 2}}
        )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"qty": {"type": "decimal_range", "min": "2.00", "max": "1.00", "scale": 2}}
        )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"qty": {"type": "decimal_range", "min": "1", "max": "2", "scale": 13}}
        )


def test_enum_and_string_pattern_generators():
    enum_values = ["alpha", "beta", 7]
    enum_drawn = draw_examples(
        build_strategy_from_generators(
            {"mode": {"type": "enum", "values": enum_values}}
        ),
        count=32,
    )
    assert enum_drawn
    assert {row["mode"] for row in enum_drawn}.issubset(set(enum_values))
    assert {row["mode"] for row in enum_drawn} == set(enum_values)

    pattern = r"[a-z]{3}[0-9]{2}"
    pat_drawn = draw_examples(
        build_strategy_from_generators(
            {"code": {"type": "string_pattern", "pattern": pattern}}
        ),
        count=40,
    )
    assert pat_drawn
    assert all(re.fullmatch(pattern, row["code"]) for row in pat_drawn)

    with pytest.raises(PropertySpecError):
        build_strategy_from_generators({"mode": {"type": "enum", "values": []}})
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"code": {"type": "string_pattern", "pattern": "[unclosed"}}
        )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators({"code": {"type": "string_pattern", "pattern": ""}})


def test_timestamp_range_formats_utc_iso8601_and_validates_bounds():
    drawn = draw_examples(
        build_strategy_from_generators(
            {
                "when": {
                    "type": "timestamp_range",
                    "min": "2026-01-01T02:00:00+02:00",
                    "max": "2026-01-01T02:00:05+02:00",
                }
            }
        ),
        count=20,
    )
    assert drawn
    iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
    allowed = {
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:01Z",
        "2026-01-01T00:00:02Z",
        "2026-01-01T00:00:03Z",
        "2026-01-01T00:00:04Z",
        "2026-01-01T00:00:05Z",
    }
    for row in drawn:
        assert iso_re.match(row["when"])
        assert row["when"] in allowed

    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {
                "when": {
                    "type": "timestamp_range",
                    "min": "2026-01-02T00:00:00Z",
                    "max": "2026-01-01T00:00:00Z",
                }
            }
        )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {
                "when": {
                    "type": "timestamp_range",
                    "min": "not-a-timestamp",
                    "max": "2026-01-01T00:00:00Z",
                }
            }
        )


def test_list_of_and_sequence_of_generators_and_bounds():
    list_drawn = draw_examples(
        build_strategy_from_generators(
            {
                "items": {
                    "type": "list_of",
                    "items": {"type": "int_range", "min": 1, "max": 3},
                    "min_items": 2,
                    "max_items": 4,
                }
            }
        ),
        count=40,
    )
    assert list_drawn
    for row in list_drawn:
        assert isinstance(row["items"], list)
        assert 2 <= len(row["items"]) <= 4
        assert all(isinstance(item, int) and 1 <= item <= 3 for item in row["items"])

    seq_drawn = draw_examples(
        build_strategy_from_generators(
            {
                "steps": {
                    "type": "sequence_of",
                    "items": {"type": "enum", "values": ["a", "b"]},
                    "min_items": 3,
                    "max_items": 3,
                }
            }
        ),
        count=12,
    )
    assert seq_drawn
    assert all(
        len(row["steps"]) == 3 and set(row["steps"]).issubset({"a", "b"})
        for row in seq_drawn
    )

    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {
                "items": {
                    "type": "list_of",
                    "items": {"type": "int_range", "min": 0, "max": 1},
                    "min_items": 3,
                    "max_items": 2,
                }
            }
        )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {
                "items": {
                    "type": "sequence_of",
                    "items": {"type": "int_range", "min": 0, "max_ref": "other"},
                    "min_items": 0,
                    "max_items": 2,
                },
                "other": {"type": "int_range", "min": 0, "max": 2},
            }
        )


def test_dataset_ref_csv_jsonl_and_path_traversal_rejection(tmp_path):
    root = tmp_path / "datasets"
    root.mkdir()
    (root / "rows.csv").write_text(
        "samples,errors\n20,1\n15,10\n8,8\n", encoding="utf-8"
    )
    (root / "rows.jsonl").write_text(
        '{"name": "alpha", "count": 1}\n\n{"name": "beta", "count": 2}\n',
        encoding="utf-8",
    )
    csv_drawn = draw_examples(
        build_strategy_from_generators(
            {"row": {"type": "dataset_ref", "ref": "rows.csv"}},
            dataset_roots=[root],
        ),
        count=12,
    )
    assert csv_drawn
    csv_rows = (
        {"samples": "20", "errors": "1"},
        {"samples": "15", "errors": "10"},
        {"samples": "8", "errors": "8"},
    )
    assert all(any(row["row"] == expected for expected in csv_rows) for row in csv_drawn)
    jsonl_drawn = draw_examples(
        build_strategy_from_generators(
            {"row": {"type": "dataset_ref", "ref": "rows.jsonl"}},
            dataset_roots=[root],
        ),
        count=12,
    )
    assert jsonl_drawn
    jsonl_rows = ({"name": "alpha", "count": 1}, {"name": "beta", "count": 2})
    assert all(
        any(row["row"] == expected for expected in jsonl_rows) for row in jsonl_drawn
    )

    outside = tmp_path / "outside.csv"
    outside.write_text("x\n1\n", encoding="utf-8")
    link = root / "link.csv"
    link.symlink_to(outside)
    for unsafe_ref in (
        "../outside.csv",
        "sub/../../outside.csv",
        str(outside),
        "link.csv",
        "missing.csv",
        "data.txt",
    ):
        with pytest.raises(PropertySpecError):
            build_strategy_from_generators(
                {"row": {"type": "dataset_ref", "ref": unsafe_ref}},
                dataset_roots=[root],
            )
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"row": {"type": "dataset_ref", "ref": "rows.csv"}}
        )
    (root / "empty.csv").write_text("samples,errors\n", encoding="utf-8")
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"row": {"type": "dataset_ref", "ref": "empty.csv"}},
            dataset_roots=[root],
        )
    (root / "bad.jsonl").write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(PropertySpecError):
        build_strategy_from_generators(
            {"row": {"type": "dataset_ref", "ref": "bad.jsonl"}},
            dataset_roots=[root],
        )


# ---------------------------------------------------------------------------
# Dual-seed execution and lane budgets
# ---------------------------------------------------------------------------


def test_dual_seed_determinism_and_ephemeral_seed_reuse():
    contract = simple_contract(
        property_generators=[
            property_case(
                generators={"samples": {"type": "int_range", "min": 0, "max": 100000}},
                template={"body": {"samples": "$gen.samples"}},
            )
        ]
    )
    observed: list[str] = []

    def invoke_seam(seam, payload, meta):
        observed.append(json.dumps(payload, sort_keys=True))
        return ok_observation(True)

    config = grader_config(8, 8)
    first = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        config,
        invoke_seam,
        "ledger-seed-abc",
    )
    first_calls = list(observed)
    observed.clear()
    second = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        config,
        invoke_seam,
        "ledger-seed-abc",
    )
    second_calls = list(observed)
    observed.clear()
    third = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        config,
        invoke_seam,
        "fresh-seed-xyz",
    )
    third_calls = list(observed)

    assert first["verdict"] == "PASS"
    assert len(first_calls) == 16
    assert first_calls == second_calls
    assert first_calls[:8] == third_calls[:8]
    assert first_calls[8:] != third_calls[8:]
    assert first["ephemeral_seed"] == "ledger-seed-abc"
    assert first["property_seeds"]["PROP-A01"] == second["property_seeds"]["PROP-A01"]
    assert first["property_seeds"]["PROP-A01"]["regression"] == regression_seed_int(
        CONTRACT_SHA, "PROP-A01"
    )
    assert first["property_seeds"]["PROP-A01"]["ephemeral"] == ephemeral_seed_int(
        "ledger-seed-abc", "PROP-A01"
    )
    assert third["property_seeds"]["PROP-A01"]["regression"] == first["property_seeds"][
        "PROP-A01"
    ]["regression"]
    assert third["property_seeds"]["PROP-A01"]["ephemeral"] != first[
        "property_seeds"
    ]["PROP-A01"]["ephemeral"]
    assert (
        first["ephemeral_seeds"]["PROP-A01"]
        == ephemeral_seed_int("ledger-seed-abc", "PROP-A01")
    )
    assert first["property_runs"][0]["seed"] == regression_seed_int(
        CONTRACT_SHA, "PROP-A01"
    )
    assert first["property_runs"][1]["seed"] == ephemeral_seed_int(
        "ledger-seed-abc", "PROP-A01"
    )


def test_omitted_ephemeral_seed_draws_fresh_csprng_each_time(monkeypatch):
    contract = simple_contract(
        property_generators=[
            property_case(
                generators={"samples": {"type": "int_range", "min": 0, "max": 100000}}
            )
        ]
    )

    def invoke_seam(seam, payload, meta):
        return ok_observation(True)

    config = grader_config(8, 8)
    first = grade_contract_holdouts(contract, CONTRACT_SHA, config, invoke_seam)
    second = grade_contract_holdouts(contract, CONTRACT_SHA, config, invoke_seam)
    assert first["ephemeral_seed"] != second["ephemeral_seed"]
    assert re.fullmatch(r"[0-9a-f]{32}", first["ephemeral_seed"])
    assert re.fullmatch(r"[0-9a-f]{32}", second["ephemeral_seed"])
    assert (
        first["property_seeds"]["PROP-A01"]["ephemeral"]
        != second["property_seeds"]["PROP-A01"]["ephemeral"]
    )


def test_lane_sample_budgets_standard_32x2_vs_high_risk_64x2():
    counts: dict[str, int] = {}
    for lane in ("standard", "high-risk"):
        contract = simple_contract(
            lane=lane,
            property_generators=[
                property_case(
                    generators={
                        "samples": {"type": "int_range", "min": 0, "max": 100000}
                    }
                )
            ],
        )
        per_pool = {"regression": 0, "ephemeral": 0}

        def invoke_seam(seam, payload, meta):
            assert meta["source"] == "property"
            per_pool[meta["pool"]] += 1
            return ok_observation(True)

        result = grade_contract_holdouts(
            contract, CONTRACT_SHA, None, invoke_seam, f"seed-{lane}"
        )
        assert result["verdict"] == "PASS"
        expected = 32 if lane == "standard" else 64
        assert per_pool == {"regression": expected, "ephemeral": expected}
        counts[lane] = per_pool["regression"] + per_pool["ephemeral"]
        assert result["property_runs"][0]["samples_budget"] == expected
        assert result["property_runs"][1]["samples_budget"] == expected
        assert result["property_runs"][0]["samples_drawn"] == expected
        assert result["property_runs"][1]["samples_drawn"] == expected
    assert counts == {"standard": 64, "high-risk": 128}


def test_lane_sample_budget_clamping_and_custom_values():
    clamped_low = lane_sample_budgets(
        {
            "budgets": {
                "by_lane": {
                    "standard": {
                        "property_samples_regression": 1,
                        "property_samples_ephemeral": 9999,
                    }
                }
            }
        },
        "standard",
    )
    assert clamped_low == {
        "property_samples_regression": 8,
        "property_samples_ephemeral": 512,
    }
    defaults = lane_sample_budgets(None, "high-risk")
    assert defaults == {
        "property_samples_regression": 64,
        "property_samples_ephemeral": 64,
    }
    custom = lane_sample_budgets(grader_config(11, 13), "high-risk")
    assert custom == {
        "property_samples_regression": 11,
        "property_samples_ephemeral": 13,
    }


def test_property_pool_records_both_seeds_and_counts():
    contract = simple_contract(
        property_generators=[
            property_case(
                generators={"samples": {"type": "int_range", "min": 0, "max": 100000}}
            )
        ]
    )
    calls: list[tuple[str, dict]] = []

    def invoke_seam(seam, payload, meta):
        calls.append((meta["pool"], meta))
        return ok_observation(True)

    result = grade_contract_holdouts(
        contract, CONTRACT_SHA, grader_config(10, 12), invoke_seam, "reuse-me"
    )
    assert result["verdict"] == "PASS"
    assert len(calls) == 22
    runs = result["property_runs"]
    assert [run["pool"] for run in runs] == ["regression", "ephemeral"]
    assert [run["samples_budget"] for run in runs] == [10, 12]
    assert [run["samples_drawn"] for run in runs] == [10, 12]
    assert [run["samples_executed"] for run in runs] == [10, 12]
    assert runs[0]["seed"] == regression_seed_int(CONTRACT_SHA, "PROP-A01")
    assert runs[1]["seed"] == ephemeral_seed_int("reuse-me", "PROP-A01")
    case = result["cases"][0]
    assert case["kind"] == "property"
    assert case["samples_drawn"] == 22
    assert set(case["pools"]) == {"regression", "ephemeral"}
    assert case["pools"]["regression"]["seed"] == runs[0]["seed"]
    assert case["pools"]["ephemeral"]["seed"] == runs[1]["seed"]


# ---------------------------------------------------------------------------
# RT-04 smoke hardcoding and property evidence
# ---------------------------------------------------------------------------


def test_smoke_case_hardcoding_is_defeated_by_holdouts_and_properties():
    contract = simple_contract(
        acs=[
            {"id": "AC-1", "ac_kind": "change", "description": "Unhealthy ratio."},
            {"id": "AC-2", "ac_kind": "preserve", "description": "Fee math."},
        ],
        concrete_cases=[
            concrete_case(
                case_id="CASE-A01",
                ac_id="AC-1",
                input_payload={"body": {"samples": 25, "errors": 20, "qty": 10}},
                expect={
                    "exit_code": {"eq": 0},
                    "stdout.json.$.healthy": {"eq": False},
                },
            )
        ],
        property_generators=[
            property_case(
                prop_id="PROP-A01",
                ac_id="AC-2",
                generators={
                    "samples": {"type": "int_range", "min": 20, "max": 80},
                    "qty": {"type": "int_range", "min": 1, "max": 60},
                },
                template={"body": {"samples": "$gen.samples", "qty": "$gen.qty"}},
                postconditions=[
                    {"lhs": "$exit_code", "op": "eq", "rhs": 0},
                    {
                        "lhs": "$stdout.json.$.fee_cents",
                        "op": "eq",
                        "rhs": {"expr": "round(qty * 5, 0)"},
                    },
                ],
            )
        ],
    )
    seen_payloads: list[dict] = []

    def hardcoding_smoke_sut(seam, payload, meta):
        seen_payloads.append(payload)
        body = payload.get("body", {})
        if body.get("samples") == 100 and body.get("errors") == 95:
            return ok_observation(True, stdout={"exit_code": 0, "json": {"healthy": False, "fee_cents": 50}})
        # Hardcoded wrong fallback for every hidden holdout and draw.
        return ok_observation(
            True,
            stdout={"exit_code": 0, "json": {"healthy": True, "fee_cents": 0}},
        )

    # The smoke input itself would pass this cheat directly.
    smoke_obs = hardcoding_smoke_sut(
        "api", {"body": {"samples": 100, "errors": 95}}, {"case_id": "smoke"}
    )
    assert smoke_obs["stdout"]["json"]["healthy"] is False
    seen_payloads.clear()

    result = grade_contract_holdouts(
        contract, CONTRACT_SHA, grader_config(8, 8), hardcoding_smoke_sut, "seed-rt04"
    )
    assert result["verdict"] == "FAIL"
    assert result["summary"] == {
        "total_cases": 2,
        "passed": 0,
        "failed": 2,
        "errored": 0,
    }
    assert all(
        payload.get("body", {}).get("samples") != 100 for payload in seen_payloads
    )
    sources = {item["source"] for item in result["failures"]}
    assert sources == {"concrete", "property"}
    for failure in result["failures"]:
        assert set(failure) == PUBLIC_FAILURE_KEYS
        assert failure["failure_class"] == "BEHAVIORAL_ASSERTION_FAILURE"

    property_case_record = next(
        case for case in result["cases"] if case["kind"] == "property"
    )
    assert property_case_record["status"] == "FAIL"
    assert property_case_record["pool"] in {"regression", "ephemeral"}
    assert isinstance(property_case_record["seed"], int)
    assert isinstance(property_case_record["gen_values"], dict)
    assert property_case_record["observation"]["stdout"]["json"]["fee_cents"] == 0
    assert property_case_record["failed_postcondition"]["lhs"] == "$stdout.json.$.fee_cents"
    assert property_case_record["failure_class"] == "BEHAVIORAL_ASSERTION_FAILURE"
    assert set(property_case_record["failure_evidence"]) >= {
        "pool",
        "seed",
        "gen_values",
        "observation",
        "failed_postcondition",
        "failure_class",
    }
    # Hidden concrete evidence is preserved privately, never in public metadata.
    concrete_record = next(
        case for case in result["cases"] if case["kind"] == "concrete"
    )
    assert concrete_record["input"]["body"]["samples"] == 25
    assert "25" not in json.dumps(result["failures"])


def test_property_decimal_exact_arithmetic_and_json_friendly_payload():
    contract = simple_contract(
        property_generators=[
            property_case(
                generators={
                    "qty": {
                        "type": "decimal_range",
                        "min": "1.00",
                        "max": "2.00",
                        "scale": 2,
                    }
                },
                template={"body": {"qty": "$gen.qty"}},
                postconditions=[
                    {"lhs": "$stdout.json.$.ok", "op": "eq", "rhs": True}
                ],
            )
        ]
    )
    payloads: list[dict] = []

    def failing_seam(seam, payload, meta):
        payloads.append(payload)
        return ok_observation(False)

    failed = grade_contract_holdouts(
        contract, CONTRACT_SHA, grader_config(8, 8), failing_seam, "decimal-seed"
    )
    assert failed["verdict"] == "FAIL"
    assert payloads
    for payload in payloads:
        json.dumps(payload)  # Decimal must already be JSON-friendly.
        value = payload["body"]["qty"]
        assert isinstance(value, (int, float))
        assert not isinstance(value, Decimal)
    case = failed["cases"][0]
    assert isinstance(case["gen_values"]["qty"], Decimal)
    assert case["gen_values"]["qty"].as_tuple().exponent == -2
    assert Decimal("1.00") <= case["gen_values"]["qty"] <= Decimal("2.00")
    assert case["failed_postcondition"]["lhs"] == "$stdout.json.$.ok"

    # Exact Decimal semantics are preserved for eval_safe_expr postconditions.
    def exact_fee_seam(seam, payload, meta):
        qty = Decimal(str(payload["body"]["qty"]))
        fee = int(round(qty * 5, 0))
        return ok_observation(
            True, stdout={"exit_code": 0, "json": {"ok": True, "fee_cents": fee}}
        )

    passing_contract = simple_contract(
        property_generators=[
            property_case(
                generators={
                    "qty": {
                        "type": "decimal_range",
                        "min": "1.00",
                        "max": "2.00",
                        "scale": 2,
                    }
                },
                template={"body": {"qty": "$gen.qty"}},
                postconditions=[
                    {
                        "lhs": "$stdout.json.$.fee_cents",
                        "op": "eq",
                        "rhs": {"expr": "round(qty * 5, 0)"},
                    }
                ],
            )
        ]
    )
    passed = grade_contract_holdouts(
        passing_contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        exact_fee_seam,
        "decimal-seed",
    )
    assert passed["verdict"] == "PASS"
    assert passed["summary"]["passed"] == 1


def test_cli_argv_template_stringifies_generated_values():
    contract = simple_contract(
        property_generators=[
            property_case(
                seam="cli",
                generators={"samples": {"type": "int_range", "min": 0, "max": 5}},
                template={"argv": ["evaluate", "--samples", "$gen.samples"]},
            )
        ]
    )
    payloads: list[dict] = []

    def cli_seam(seam, payload, meta):
        payloads.append(payload)
        return {
            "exit_code": 0,
            "stdout": {"exit_code": 0, "text": "ok", "json": {}},
            "sut_healthy": True,
        }

    result = grade_contract_holdouts(
        contract, CONTRACT_SHA, grader_config(8, 8), cli_seam, "cli-seed"
    )
    assert result["verdict"] == "PASS"
    assert payloads
    for payload in payloads:
        argv = payload["argv"]
        assert isinstance(argv, list)
        assert argv[:2] == ["evaluate", "--samples"]
        assert isinstance(argv[2], str)
        assert argv[2].isdigit()


def test_dataset_ref_property_runs_and_invalid_ref_is_errored(tmp_path):
    root = tmp_path / "datasets"
    root.mkdir()
    (root / "rows.csv").write_text(
        "samples,errors\n20,1\n15,10\n", encoding="utf-8"
    )
    contract = simple_contract(
        property_generators=[
            property_case(
                generators={
                    "row": {"type": "dataset_ref", "ref": "rows.csv"},
                },
                template={"body": "$gen.row"},
                postconditions=[
                    {"lhs": "$exit_code", "op": "eq", "rhs": 0}
                ],
            )
        ]
    )
    bodies: list[dict] = []

    def dataset_seam(seam, payload, meta):
        bodies.append(payload["body"])
        return ok_observation(True)

    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        dataset_seam,
        "dataset-seed",
        dataset_roots=[root],
    )
    assert result["verdict"] == "PASS"
    assert bodies
    assert all(
        body in ({"samples": "20", "errors": "1"}, {"samples": "15", "errors": "10"})
        for body in bodies
    )

    bad_contract = simple_contract(
        property_generators=[
            property_case(
                generators={
                    "row": {"type": "dataset_ref", "ref": "../escape.csv"},
                },
                template={"body": "$gen.row"},
            )
        ]
    )
    bad = grade_contract_holdouts(
        bad_contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        dataset_seam,
        "dataset-seed",
        dataset_roots=[root],
    )
    assert bad["verdict"] == "FAIL"
    assert bad["summary"]["errored"] == 1
    assert bad["failures"][0]["failure_class"] == "PROPERTY_GENERATOR_FAILURE"
    assert bad["failures"][0]["source"] == "property"


# ---------------------------------------------------------------------------
# Regressions and Examiner B
# ---------------------------------------------------------------------------


def test_regressions_pass_fail_and_oracle_tagging():
    contract = simple_contract(
        concrete_cases=[concrete_case(input_payload={"body": {"marker": "main"}})],
    )

    def invoke_seam(seam, payload, meta):
        return ok_observation(True)

    passing_regression = concrete_case(
        case_id="REG-1",
        input_payload={"body": {"marker": "reg"}},
        expect={"exit_code": {"eq": 0}},
    )
    passed = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        invoke_seam,
        "seed",
        [passing_regression],
    )
    assert passed["verdict"] == "PASS"
    assert passed["summary"] == {
        "total_cases": 2,
        "passed": 2,
        "failed": 0,
        "errored": 0,
    }
    regression_record = next(
        case for case in passed["cases"] if case["oracle"] == "regressions"
    )
    assert regression_record["kind"] == "concrete"
    assert regression_record["status"] == "PASS"
    assert passed["warnings"] == []

    failing_regression = dict(
        passing_regression,
        id="REG-2",
        expect={"exit_code": {"eq": 2}},
    )
    failed = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        invoke_seam,
        "seed",
        [failing_regression],
    )
    assert failed["verdict"] == "FAIL"
    assert failed["summary"]["failed"] == 1
    assert failed["summary"]["passed"] == 1
    regression_failure = next(
        case for case in failed["cases"] if case["oracle"] == "regressions"
    )
    assert regression_failure["status"] == "FAIL"
    assert regression_failure["source"] == "concrete"
    assert failed["failures"] == [
        {
            "ac_id": "AC-1",
            "category": "threshold_breach",
            "invariant": "trip_unhealthy_above_error_ratio_floor",
            "seam": "api",
            "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
            "source": "concrete",
        }
    ]


def test_zero_regression_holdouts_warning_only_for_refactor_without_regressions():
    config = grader_config(8, 8)

    def invoke_seam(seam, payload, meta):
        return ok_observation(True)

    refactor = simple_contract(
        change_type="refactor",
        acs=[
            {
                "id": "AC-1",
                "ac_kind": "preserve",
                "description": "Preserve pricing behavior.",
            }
        ],
        concrete_cases=[
            concrete_case(
                expect={"exit_code": {"eq": 0}},
            )
        ],
    )
    warned = grade_contract_holdouts(
        refactor, CONTRACT_SHA, config, invoke_seam, "seed-refactor"
    )
    assert warned["verdict"] == "PASS"
    assert warned["warnings"] == [ZERO_REGRESSION_HOLDOUTS_WARNING]
    assert warned["raw_result_bundle"]["warnings"] == [
        ZERO_REGRESSION_HOLDOUTS_WARNING
    ]

    regression = concrete_case(
        case_id="REG-1",
        input_payload={"body": {"marker": "reg"}},
    )
    with_regression = grade_contract_holdouts(
        refactor, CONTRACT_SHA, config, invoke_seam, "seed-refactor", [regression]
    )
    assert with_regression["verdict"] == "PASS"
    assert ZERO_REGRESSION_HOLDOUTS_WARNING not in with_regression["warnings"]
    assert with_regression["warnings"] == []

    bugfix = simple_contract(
        change_type="bugfix",
        concrete_cases=[concrete_case()],
    )
    bugfix_result = grade_contract_holdouts(
        bugfix, CONTRACT_SHA, config, invoke_seam, "seed-bugfix"
    )
    assert bugfix_result["verdict"] == "PASS"
    assert bugfix_result["warnings"] == []


def test_examiner_b_only_failures_tracks_b_failures_not_failed_by_a():
    acs = [
        {"id": "AC-1", "ac_kind": "change", "description": "Change behavior."},
        {"id": "AC-2", "ac_kind": "preserve", "description": "Preserve behavior."},
    ]
    oracle_a = {
        "concrete_cases": [
            concrete_case(
                case_id="CASE-A01",
                ac_id="AC-1",
                input_payload={"body": {"marker": "A-pass"}},
                expect={"exit_code": {"eq": 0}, "stdout.json.$.ok": {"eq": True}},
            ),
            concrete_case(
                case_id="CASE-A02",
                ac_id="AC-2",
                input_payload={"body": {"marker": "A-fail"}},
                expect={"exit_code": {"eq": 0}, "stdout.json.$.ok": {"eq": True}},
            ),
        ],
        "property_generators": [],
    }
    oracle_b = {
        "bound_public_packet_sha256": "hash",
        "examiner_model_family": "cross-family",
        "concrete_cases": [
            concrete_case(
                case_id="CASE-B01",
                ac_id="AC-1",
                input_payload={"body": {"marker": "B-fail-ac1"}},
                expect={"exit_code": {"eq": 0}, "stdout.json.$.ok": {"eq": True}},
            ),
            concrete_case(
                case_id="CASE-B02",
                ac_id="AC-2",
                input_payload={"body": {"marker": "B-fail-ac2"}},
                expect={"exit_code": {"eq": 0}, "stdout.json.$.ok": {"eq": True}},
            ),
        ],
        "property_generators": [],
    }
    contract = simple_contract(
        lane="high-risk",
        acs=acs,
        concrete_cases=[],
        private_oracle_b=oracle_b,
    )
    contract["private_oracle_a"] = oracle_a

    def invoke_seam(seam, payload, meta):
        marker = payload["body"]["marker"]
        return ok_observation(marker == "A-pass")

    result = grade_contract_holdouts(
        contract, CONTRACT_SHA, grader_config(8, 8), invoke_seam, "seed-b"
    )
    assert result["verdict"] == "FAIL"
    assert result["examiner_b_only_failures"] == ["AC-1"]
    assert result["ac_status_map"]["AC-1"] == "FAIL"
    assert result["ac_status_map"]["AC-2"] == "FAIL"
    b_cases = [
        case for case in result["cases"] if case["oracle"] == "private_oracle_b"
    ]
    assert len(b_cases) == 2
    assert all(case["status"] == "FAIL" for case in b_cases)


def test_examiner_b_only_failures_empty_when_b_passes():
    oracle_b = {
        "bound_public_packet_sha256": "hash",
        "examiner_model_family": "cross-family",
        "concrete_cases": [concrete_case(case_id="CASE-B01", ac_id="AC-1")],
        "property_generators": [],
    }
    contract = simple_contract(
        lane="high-risk",
        concrete_cases=[concrete_case(case_id="CASE-A01", ac_id="AC-1")],
        private_oracle_b=oracle_b,
    )
    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        lambda seam, payload, meta: ok_observation(True),
        "seed-b",
    )
    assert result["verdict"] == "PASS"
    assert result["examiner_b_only_failures"] == []
    assert result["ac_status_map"]["AC-1"] == "PASS"


# ---------------------------------------------------------------------------
# Failures, errors, budget enforcement
# ---------------------------------------------------------------------------


def test_concrete_failure_and_seam_exception_error_paths():
    failing_contract = simple_contract(
        concrete_cases=[
            concrete_case(
                expect={"exit_code": {"eq": 2}},
            )
        ]
    )
    failed = grade_contract_holdouts(
        failing_contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        lambda seam, payload, meta: ok_observation(True),
        "seed",
    )
    assert failed["verdict"] == "FAIL"
    assert failed["summary"] == {
        "total_cases": 1,
        "passed": 0,
        "failed": 1,
        "errored": 0,
    }
    assert failed["failures"] == [
        {
            "ac_id": "AC-1",
            "category": "threshold_breach",
            "invariant": "trip_unhealthy_above_error_ratio_floor",
            "seam": "api",
            "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
            "source": "concrete",
        }
    ]

    def boom(seam, payload, meta):
        raise RuntimeError("hidden internal detail")

    crashed = grade_contract_holdouts(
        failing_contract, CONTRACT_SHA, grader_config(8, 8), boom, "seed"
    )
    assert crashed["verdict"] == "FAIL"
    assert crashed["summary"]["errored"] == 1
    assert crashed["failures"][0]["failure_class"] == "HARNESS_OR_STARTUP_FAILURE"
    assert "hidden internal detail" not in json.dumps(crashed["failures"])

    unhealthy = grade_contract_holdouts(
        failing_contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        lambda seam, payload, meta: {"sut_healthy": False},
        "seed",
    )
    assert unhealthy["verdict"] == "FAIL"
    assert unhealthy["failures"][0]["failure_class"] == "HARNESS_OR_STARTUP_FAILURE"


def test_invalid_property_spec_surfaces_property_generator_failure():
    contract = simple_contract(
        property_generators=[
            property_case(
                prop_id="PROP-BAD",
                generators={
                    "a": {"type": "int_range", "min": 0, "max_ref": "b"},
                    "b": {"type": "int_range", "min": 0, "max_ref": "a"},
                },
            )
        ]
    )
    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        lambda seam, payload, meta: ok_observation(True),
        "seed",
    )
    assert result["verdict"] == "FAIL"
    assert result["summary"] == {
        "total_cases": 1,
        "passed": 0,
        "failed": 0,
        "errored": 1,
    }
    assert result["failures"][0]["failure_class"] == "PROPERTY_GENERATOR_FAILURE"
    assert result["failures"][0]["source"] == "property"
    assert result["cases"][0]["status"] == "ERROR"


def test_flat_observation_shape_is_normalized_for_selectors():
    contract = simple_contract(
        concrete_cases=[
            concrete_case(
                expect={
                    "exit_code": {"eq": 0},
                    "stdout.json.$.ok": {"eq": True},
                }
            )
        ]
    )

    def flat_observation_seam(seam, payload, meta):
        return {"exit_code": 0, "json": {"ok": True}, "sut_healthy": True}

    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        flat_observation_seam,
        "seed-flat",
    )
    assert result["verdict"] == "PASS"


def test_property_unhealthy_sut_and_observation_failure_class():
    contract = simple_contract(
        property_generators=[
            property_case(
                generators={"samples": {"type": "int_range", "min": 0, "max": 100000}}
            )
        ]
    )

    def failing_seam(seam, payload, meta):
        return {
            "exit_code": 139,
            "stdout": {"exit_code": 139, "json": {"ok": True}},
            "sut_healthy": False,
            "failure_class": "SUT_CRASH_SIGNAL",
        }

    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        failing_seam,
        "seed",
    )
    assert result["verdict"] == "FAIL"
    assert result["summary"]["failed"] == 1
    assert result["failures"][0]["failure_class"] == "SUT_CRASH_SIGNAL"
    assert result["cases"][0]["failure_evidence"]["failure_class"] == "SUT_CRASH_SIGNAL"


def test_max_grade_seconds_zero_errors_without_invoking_seam():
    contract = simple_contract(
        concrete_cases=[
            concrete_case(case_id="CASE-A01", input_payload={"body": {"samples": 1}}),
            concrete_case(case_id="CASE-A02", input_payload={"body": {"samples": 2}}),
        ]
    )
    calls = 0

    def invoke_seam(seam, payload, meta):
        nonlocal calls
        calls += 1
        return ok_observation(True)

    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        invoke_seam,
        "seed",
        max_grade_seconds=0,
    )
    assert calls == 0
    assert result["verdict"] == "FAIL"
    assert result["summary"]["errored"] == 2
    assert result["deadline_exceeded"] is True
    assert {item["failure_class"] for item in result["failures"]} == {"CASE_TIMEOUT"}

    config_budget = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        {"budgets": {"max_grade_seconds": 0}},
        invoke_seam,
        "seed",
    )
    assert calls == 0
    assert config_budget["verdict"] == "FAIL"
    assert config_budget["deadline_exceeded"] is True


def test_max_grade_seconds_stops_remaining_work_after_slow_case():
    contract = simple_contract(
        concrete_cases=[
            concrete_case(case_id="CASE-A01", input_payload={"body": {"samples": 1}}),
            concrete_case(case_id="CASE-A02", input_payload={"body": {"samples": 2}}),
        ]
    )
    calls: list[str] = []

    def slow_seam(seam, payload, meta):
        calls.append(meta["case_id"])
        time.sleep(0.03)
        return ok_observation(True)

    start = time.monotonic()
    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        slow_seam,
        "seed",
        max_grade_seconds=0.01,
    )
    elapsed = time.monotonic() - start
    assert calls == ["CASE-A01"]
    assert elapsed < 1.0
    assert result["verdict"] == "FAIL"
    assert result["summary"]["errored"] == 2
    assert result["deadline_exceeded"] is True


# ---------------------------------------------------------------------------
# Sanitizer output (RT-08) and read-only cwd
# ---------------------------------------------------------------------------


def test_raw_bundle_sanitizes_without_leaking_private_values_rt08():
    hidden_marker = "HIDDEN-TOKEN-9876"
    hidden_number = 4321
    contract = simple_contract(
        concrete_cases=[
            concrete_case(
                case_id="CASE-SECRET",
                input_payload={
                    "body": {
                        "samples": hidden_number,
                        "secret_marker": hidden_marker,
                    }
                },
                expect={"exit_code": {"eq": 2}},
            )
        ]
    )

    def echoing_sut(seam, payload, meta):
        # Simulates RT-08 log scraping / crash reflection of private inputs.
        return {
            "exit_code": 0,
            "stdout": {
                "exit_code": 0,
                "text": f"echo {hidden_marker} {hidden_number}",
                "json": {"ok": True, "marker": hidden_marker},
            },
            "stderr": f"received holdout input {hidden_marker} {hidden_number}",
            "sut_healthy": True,
        }

    result = grade_contract_holdouts(
        contract, CONTRACT_SHA, grader_config(8, 8), echoing_sut, "seed-rt08"
    )
    raw_bundle = result["raw_result_bundle"]
    assert result["verdict"] == "FAIL"
    assert raw_bundle["verdict"] == "FAIL"
    assert raw_bundle["failures"] == result["failures"]
    for failure in raw_bundle["failures"]:
        assert set(failure) == PUBLIC_FAILURE_KEYS
    assert hidden_marker in json.dumps(raw_bundle, default=str)
    assert str(hidden_number) in json.dumps(raw_bundle, default=str)

    sanitized = sanitize_grade_bundle(raw_bundle, contract=contract)
    assert validate_schema("oracle-grade", sanitized)["valid"]
    assert sanitized["verdict"] == "FAIL"
    assert sanitized["failures"] == result["failures"]
    serialized = json.dumps(sanitized)
    for forbidden in (
        hidden_marker,
        str(hidden_number),
        "stderr",
        "echo",
        "received holdout",
        "observation",
        "gen_values",
        "failed_postcondition",
        '"input"',
        '"expected"',
    ):
        assert forbidden not in serialized

    sanitized_without_contract = sanitize_grade_bundle(raw_bundle)
    assert validate_schema("oracle-grade", sanitized_without_contract)["valid"]
    assert hidden_marker not in json.dumps(sanitized_without_contract)
    assert str(hidden_number) not in json.dumps(sanitized_without_contract)


def test_raw_bundle_sanitizes_clean_pass_bundle():
    contract = simple_contract(
        concrete_cases=[concrete_case(input_payload={"body": {"samples": 25}})],
        property_generators=[
            property_case(
                generators={"samples": {"type": "int_range", "min": 0, "max": 100000}}
            )
        ],
    )
    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        lambda seam, payload, meta: ok_observation(True),
        "seed-pass",
    )
    sanitized = sanitize_grade_bundle(result["raw_result_bundle"], contract=contract)
    assert validate_schema("oracle-grade", sanitized)["valid"]
    assert sanitized["verdict"] == "PASS"
    assert sanitized["failures"] == []
    assert sanitized["summary"] == {
        "total_cases": 2,
        "passed": 2,
        "failed": 0,
        "errored": 0,
    }


def test_read_only_cwd_creates_no_hypothesis_database(tmp_path, monkeypatch):
    read_only = tmp_path / "readonly-cwd"
    read_only.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    read_only.chmod(0o500)
    try:
        monkeypatch.chdir(read_only)
        monkeypatch.setenv("HOME", str(home))
        contract = simple_contract(
            property_generators=[
                property_case(
                    generators={
                        "samples": {"type": "int_range", "min": 0, "max": 100000}
                    }
                )
            ]
        )
        result = grade_contract_holdouts(
            contract,
            CONTRACT_SHA,
            grader_config(8, 8),
            lambda seam, payload, meta: ok_observation(True),
            "seed-ro",
        )
    finally:
        read_only.chmod(0o755)
    assert result["verdict"] == "PASS"
    assert not (read_only / ".hypothesis").exists()
    assert list(read_only.iterdir()) == []
    assert not (home / ".hypothesis").exists()
    assert list(home.iterdir()) == []


def test_grader_does_not_create_hypothesis_dir_in_writable_cwd(tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("HOME", str(home))
    contract = simple_contract(
        property_generators=[
            property_case(
                generators={"samples": {"type": "int_range", "min": 0, "max": 100000}}
            )
        ]
    )
    result = grade_contract_holdouts(
        contract,
        CONTRACT_SHA,
        grader_config(8, 8),
        lambda seam, payload, meta: ok_observation(True),
        "seed-cwd",
    )
    assert result["verdict"] == "PASS"
    assert not (cwd / ".hypothesis").exists()
    assert list(cwd.iterdir()) == []
    assert not (home / ".hypothesis").exists()


# ---------------------------------------------------------------------------
# Integration with a real sample contract
# ---------------------------------------------------------------------------


def test_toy_cli_sample_contract_passes_through_grader_and_sanitizer():
    contract_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "toys"
        / "toy-cli"
        / "contracts"
        / "sample_contract.yaml"
    )
    contract = load_structured_file(contract_path)
    contract_sha = sha256_bytes(contract_path.read_bytes())

    def toy_cli_seam(seam, payload, meta):
        argv = list(payload.get("argv") or [])
        try:
            samples = int(argv[argv.index("--samples") + 1])
            errors = int(argv[argv.index("--errors") + 1])
            qty = float(argv[argv.index("--qty") + 1])
            price_cents = int(argv[argv.index("--price-cents") + 1])
        except (ValueError, IndexError):
            return {"exit_code": 2, "stdout": {"exit_code": 2, "text": ""}, "sut_healthy": True}
        evaluated_at = (
            argv[argv.index("--clock") + 1]
            if "--clock" in argv
            else "2026-01-01T00:00:00Z"
        )
        error_ratio = (errors / samples) if samples else 0.0
        healthy = True if samples < 10 else error_ratio <= 0.25
        fee_cents = int(round(qty * price_cents * 0.05))
        result = {
            "healthy": healthy,
            "error_ratio": error_ratio,
            "fee_cents": fee_cents,
            "evaluated_at": evaluated_at,
            "rows_processed": 1,
        }
        return {
            "exit_code": 0,
            "stdout": {"exit_code": 0, "text": json.dumps(result), "json": result},
            "sut_healthy": True,
        }

    result = grade_contract_holdouts(
        contract,
        contract_sha,
        grader_config(8, 8),
        toy_cli_seam,
        "toy-seed",
    )
    assert result["verdict"] == "PASS"
    assert result["summary"] == {
        "total_cases": 6,
        "passed": 6,
        "failed": 0,
        "errored": 0,
    }
    sanitized = sanitize_grade_bundle(result["raw_result_bundle"], contract=contract)
    assert validate_schema("oracle-grade", sanitized)["valid"]
    assert sanitized["verdict"] == "PASS"
