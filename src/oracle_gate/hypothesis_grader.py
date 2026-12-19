"""Dual-seed Hypothesis grader engine for declarative holdout contracts.

Implements SPEC.md §0.4, §4.1, §4.1.1, §4.1.2, §5.1(3) and RT-04 / RT-08:

* A pure-data generator compiler that maps all nine declarative generator
  types onto real ``hypothesis.strategies`` (including dependent ``max_ref``
  ranges drawn through ``@st.composite``).
* Deterministic per-property seed derivation for the regression pool
  (``SHA-256(contract_sha256 || property_id)``) and the ephemeral anti-fit
  pool (``SHA-256(ephemeral_seed || property_id)``), with ledger-compatible
  seed reuse across refunded rebase regrades.
* Offline, database-free Hypothesis execution (``database=None``) suitable for
  read-only container root filesystems.
* Unified evaluation of ``private_oracle_a``, optional cross-family
  ``private_oracle_b`` and promoted pure-data ``regressions`` holdouts, with
  raw private evidence kept out of the public allowlisted failure metadata.
"""

from __future__ import annotations

import atexit
import copy
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import secrets
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from pathlib import PureWindowsPath
from typing import Any

import hypothesis.strategies as st
from hypothesis import HealthCheck, Phase, given, seed, settings

from .constants import ALLOWED_FAILURE_CLASSES
from .expr_eval import (
    SafeExprError,
    UnsupportedCapabilityError,
    evaluate_matcher,
    evaluate_postcondition,
    render_template,
    resolve_selector,
)
from .ledger import merge_budgets

ZERO_REGRESSION_HOLDOUTS_WARNING = "ZERO_REGRESSION_HOLDOUTS_WARNING"

_PROPERTY_SAMPLE_MIN = 8
_PROPERTY_SAMPLE_MAX = 512
_DEFAULT_MAX_LIST_ITEMS = 10
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_GEN_KEY_RE = re.compile(r"^[A-Za-z0-9_]+$")
_PASS_STRINGS = frozenset({"PASS", "OK", "SUCCESS", "SUCCEEDED", "GREEN"})
_FAILURE_CLASS_SET = frozenset(ALLOWED_FAILURE_CLASSES)
_FAILED_STRINGS = frozenset({"FAIL", "FAILED", "ERROR", "MISMATCH", "TAMPERED"})

_GENERATOR_TYPES = frozenset(
    {
        "int_range",
        "float_range",
        "decimal_range",
        "enum",
        "string_pattern",
        "timestamp_range",
        "list_of",
        "sequence_of",
        "dataset_ref",
    }
)

_WORK_ITEM_INVALID = "invalid"
_HYPOTHESIS_STORAGE_READY = False


class PropertySpecError(ValueError):
    """A declarative generator/property specification is invalid or unsafe."""


def _ensure_hypothesis_storage() -> None:
    """Redirect Hypothesis caches away from the working directory.

    ``database=None`` disables the example database, but Hypothesis also keeps
    unicode/constant caches under ``$CWD/.hypothesis`` by default.  Point its
    home directory at a private temp folder so read-only root filesystems and
    clean working directories never receive a ``.hypothesis`` directory.
    """

    global _HYPOTHESIS_STORAGE_READY
    if _HYPOTHESIS_STORAGE_READY:
        return
    _HYPOTHESIS_STORAGE_READY = True
    if os.environ.get("HYPOTHESIS_STORAGE_DIRECTORY"):
        return
    try:
        import hypothesis.configuration as hypothesis_configuration

        storage_root = pathlib.Path(
            tempfile.mkdtemp(prefix="oracle-gate-hypothesis-")
        )
        hypothesis_configuration.set_hypothesis_home_dir(storage_root)
        atexit.register(shutil.rmtree, storage_root, True)
    except Exception:
        # Hypothesis degrades gracefully when its cache directory is
        # unavailable; grading behavior is unaffected by this best-effort step.
        return


# ---------------------------------------------------------------------------
# Dual-seed derivation (SPEC.md §4.1.1)
# ---------------------------------------------------------------------------


def _seed_int_from_payload(payload: str, property_id: str, what: str) -> int:
    if not isinstance(payload, str):
        raise PropertySpecError(f"{what} must be a string")
    if not isinstance(property_id, str):
        raise PropertySpecError("property_id must be a string")
    digest = hashlib.sha256(
        f"{payload}||{property_id}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def regression_seed_int(contract_sha256: str, property_id: str) -> int:
    """Deterministic regression-pool seed from contract hash and property id."""

    return _seed_int_from_payload(contract_sha256, property_id, "contract_sha256")


def ephemeral_seed_int(ephemeral_seed: str, property_id: str) -> int:
    """Per-property ephemeral-pool seed from the ledger/CSPRNG seed string."""

    return _seed_int_from_payload(ephemeral_seed, property_id, "ephemeral_seed")


# ---------------------------------------------------------------------------
# Budget helpers
# ---------------------------------------------------------------------------


def _clamp_sample_count(value: Any, default: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        value = default
    return max(_PROPERTY_SAMPLE_MIN, min(_PROPERTY_SAMPLE_MAX, value))


def lane_sample_budgets(config: dict[str, Any] | None, lane: str) -> dict[str, int]:
    """Resolve and clamp lane-specific Hypothesis sample budgets."""

    budgets = merge_budgets(config)
    by_lane = budgets.get("by_lane")
    lane_values: dict[str, Any] = {}
    if isinstance(by_lane, dict):
        candidate = by_lane.get(lane)
        if isinstance(candidate, dict):
            lane_values = candidate
        elif isinstance(by_lane.get("standard"), dict):
            lane_values = by_lane["standard"]
    default_regression, default_ephemeral = (
        (64, 64) if lane == "high-risk" else (32, 32)
    )
    return {
        "property_samples_regression": _clamp_sample_count(
            lane_values.get("property_samples_regression"), default_regression
        ),
        "property_samples_ephemeral": _clamp_sample_count(
            lane_values.get("property_samples_ephemeral"), default_ephemeral
        ),
    }


def _effective_grade_budget(
    config: dict[str, Any] | None, override: float | None
) -> float:
    if override is not None:
        if isinstance(override, bool) or not isinstance(override, (int, float)):
            raise PropertySpecError("max_grade_seconds must be a number")
        return max(0.0, float(override))
    budgets = merge_budgets(config)
    value = budgets.get("max_grade_seconds", 300)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        value = 300
    return max(0.0, float(value))


def _deadline_reached(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


# ---------------------------------------------------------------------------
# Declarative generator compiler (SPEC.md §4.1.2)
# ---------------------------------------------------------------------------


def _require_mapping(value: Any, what: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PropertySpecError(f"{what} must be a mapping")
    return value


def _require_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PropertySpecError(f"{what} must be an integer")
    return value


def _require_nonempty_str(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PropertySpecError(f"{what} must be a non-empty string")
    return value


def _require_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise PropertySpecError(f"{what} must be a number")
    try:
        converted = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise PropertySpecError(f"{what} is not a finite number") from exc
    if not math.isfinite(converted):
        raise PropertySpecError(f"{what} must be finite")
    return converted


def _require_decimal(value: Any, what: str) -> Decimal:
    if isinstance(value, bool):
        raise PropertySpecError(f"{what} must be a decimal or number")
    if isinstance(value, Decimal):
        parsed = value
    elif isinstance(value, (int, float, str)):
        text = value.strip() if isinstance(value, str) else str(value)
        if not text:
            raise PropertySpecError(f"{what} must be a non-empty decimal")
        try:
            parsed = Decimal(text)
        except InvalidOperation as exc:
            raise PropertySpecError(f"{what} is not a valid decimal") from exc
    else:
        raise PropertySpecError(f"{what} must be a decimal or number")
    if not parsed.is_finite():
        raise PropertySpecError(f"{what} must be finite")
    return parsed


def _normalize_dataset_roots(
    dataset_roots: Sequence[str | pathlib.Path] | str | pathlib.Path | None,
) -> list[pathlib.Path]:
    if dataset_roots is None:
        return []
    if isinstance(dataset_roots, (str, pathlib.Path)):
        return [pathlib.Path(dataset_roots)]
    if isinstance(dataset_roots, Mapping) or isinstance(dataset_roots, (bytes, bytearray)):
        raise PropertySpecError("dataset_roots must be a sequence of paths")
    try:
        return [pathlib.Path(item) for item in dataset_roots]
    except TypeError as exc:
        raise PropertySpecError("dataset_roots must be a sequence of paths") from exc


def _resolve_dataset_path(
    ref: Any, roots: Sequence[pathlib.Path]
) -> pathlib.Path:
    if not isinstance(ref, str) or not ref.strip():
        raise PropertySpecError("dataset_ref requires a non-empty ref string")
    text = ref
    if "\x00" in text:
        raise PropertySpecError("dataset_ref contains an unsafe path")
    if text.startswith(("/", "\\")) or PureWindowsPath(text).is_absolute():
        raise PropertySpecError("dataset_ref must be a relative path")
    if re.match(r"^[A-Za-z]:", text):
        raise PropertySpecError("dataset_ref must not contain a volume prefix")
    parts = text.replace("\\", "/").split("/")
    if any(part == ".." for part in parts):
        raise PropertySpecError("dataset_ref path traversal is not permitted")
    if not roots:
        raise PropertySpecError("dataset_ref requires configured dataset_roots")
    for root in roots:
        try:
            root_path = root.resolve()
            candidate = (root_path / text).resolve()
        except OSError:
            continue
        try:
            candidate.relative_to(root_path)
        except ValueError:
            raise PropertySpecError(
                f"dataset_ref {ref!r} escapes its dataset root"
            ) from None
        if candidate.is_file():
            return candidate
    raise PropertySpecError(f"dataset_ref not found: {ref!r}")


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON number is not permitted: {value}")


def _load_dataset_rows(path: pathlib.Path, ref: str) -> list[Any]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames:
                    raise PropertySpecError(
                        f"dataset_ref CSV {ref!r} has no header"
                    )
                rows: list[Any] = []
                for row in reader:
                    if all(value is None for value in row.values()):
                        continue
                    rows.append({str(key): value for key, value in row.items()})
        elif suffix in {".jsonl", ".ndjson"}:
            raw = path.read_text(encoding="utf-8")
            rows = []
            for line_number, line in enumerate(raw.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(
                        json.loads(line, parse_constant=_reject_json_constant)
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    raise PropertySpecError(
                        f"dataset_ref JSONL {ref!r} has invalid JSON on line {line_number}"
                    ) from exc
        else:
            raise PropertySpecError(
                f"dataset_ref {ref!r} must reference a .csv or .jsonl file"
            )
    except PropertySpecError:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise PropertySpecError(f"dataset_ref {ref!r} could not be read") from exc
    if not rows:
        raise PropertySpecError(f"dataset_ref {ref!r} contains no rows")
    return rows


def _parse_timestamp_seconds(value: Any, what: str) -> float:
    text = _require_nonempty_str(value, what).strip()
    candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise PropertySpecError(f"{what} is not a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    return (parsed - _EPOCH).total_seconds()


def _format_epoch_seconds(value: int) -> str:
    moment = _EPOCH + timedelta(seconds=value)
    return (
        f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}"
        f"T{moment.hour:02d}:{moment.minute:02d}:{moment.second:02d}Z"
    )


def _compile_datetime_range(spec: Mapping[str, Any]) -> Any:
    min_seconds = _parse_timestamp_seconds(spec.get("min"), "timestamp_range.min")
    max_seconds = _parse_timestamp_seconds(spec.get("max"), "timestamp_range.max")
    min_ts = math.ceil(min_seconds)
    max_ts = math.floor(max_seconds)
    if min_ts > max_ts:
        raise PropertySpecError("timestamp_range has no whole-second values in range")
    return st.integers(min_value=min_ts, max_value=max_ts).map(_format_epoch_seconds)


def _compile_decimal_range(spec: Mapping[str, Any]) -> Any:
    min_dec = _require_decimal(spec.get("min"), "decimal_range.min")
    max_dec = _require_decimal(spec.get("max"), "decimal_range.max")
    if min_dec > max_dec:
        raise PropertySpecError("decimal_range.min must be <= max")
    scale = _require_int(spec.get("scale"), "decimal_range.scale")
    if scale < 0 or scale > 12:
        raise PropertySpecError("decimal_range.scale must be between 0 and 12")
    factor = Decimal(10) ** scale
    smallest = (min_dec * factor).to_integral_value(rounding=ROUND_CEILING)
    largest = (max_dec * factor).to_integral_value(rounding=ROUND_FLOOR)
    if smallest > largest:
        raise PropertySpecError(
            "decimal_range has no representable values at the requested scale"
        )
    try:
        return st.decimals(
            min_value=min_dec,
            max_value=max_dec,
            places=scale,
            allow_nan=False,
            allow_infinity=False,
        )
    except Exception as exc:
        raise PropertySpecError(f"invalid decimal_range bounds: {exc}") from exc


def _compile_generator_strategy(
    spec: Any,
    roots: Sequence[pathlib.Path],
    *,
    allow_max_ref: bool,
) -> Any:
    spec_map = _require_mapping(spec, "generator specification")
    generator_type = spec_map.get("type")
    if not isinstance(generator_type, str) or generator_type not in _GENERATOR_TYPES:
        raise PropertySpecError(f"unsupported generator type {generator_type!r}")
    if generator_type == "int_range":
        min_value = _require_int(spec_map.get("min"), "int_range.min")
        has_max = "max" in spec_map and spec_map.get("max") is not None
        has_ref = "max_ref" in spec_map and spec_map.get("max_ref") is not None
        if has_max and has_ref:
            raise PropertySpecError("int_range accepts either max or max_ref, not both")
        if has_ref:
            if not allow_max_ref:
                raise PropertySpecError(
                    "max_ref is only supported on top-level generators"
                )
            ref = _require_nonempty_str(spec_map.get("max_ref"), "int_range.max_ref")
            raise PropertySpecError(
                f"unresolved max_ref {ref!r} in nested generator"
            )
        if not has_max:
            raise PropertySpecError("int_range requires max or max_ref")
        max_value = _require_int(spec_map.get("max"), "int_range.max")
        if min_value > max_value:
            raise PropertySpecError("int_range.min must be <= max")
        try:
            return st.integers(min_value=min_value, max_value=max_value)
        except Exception as exc:
            raise PropertySpecError(f"invalid int_range bounds: {exc}") from exc
    if generator_type == "float_range":
        min_value = _require_number(spec_map.get("min"), "float_range.min")
        max_value = _require_number(spec_map.get("max"), "float_range.max")
        if min_value > max_value:
            raise PropertySpecError("float_range.min must be <= max")
        try:
            return st.floats(
                min_value=min_value,
                max_value=max_value,
                allow_nan=False,
                allow_infinity=False,
            )
        except Exception as exc:
            raise PropertySpecError(f"invalid float_range bounds: {exc}") from exc
    if generator_type == "decimal_range":
        return _compile_decimal_range(spec_map)
    if generator_type == "enum":
        values = spec_map.get("values")
        if not isinstance(values, (list, tuple)) or len(values) == 0:
            raise PropertySpecError("enum.values must be a non-empty array")
        try:
            return st.sampled_from(copy.deepcopy(list(values)))
        except Exception as exc:
            raise PropertySpecError(f"invalid enum values: {exc}") from exc
    if generator_type == "string_pattern":
        pattern = _require_nonempty_str(
            spec_map.get("pattern"), "string_pattern.pattern"
        )
        try:
            re.compile(pattern)
        except re.error as exc:
            raise PropertySpecError(f"invalid string_pattern: {exc}") from exc
        try:
            return st.from_regex(pattern, fullmatch=True)
        except Exception as exc:
            raise PropertySpecError(f"invalid string_pattern: {exc}") from exc
    if generator_type == "timestamp_range":
        return _compile_datetime_range(spec_map)
    if generator_type in {"list_of", "sequence_of"}:
        items_spec = spec_map.get("items")
        if items_spec is None:
            raise PropertySpecError(f"{generator_type} requires an items generator")
        inner = _compile_generator_strategy(
            items_spec, roots, allow_max_ref=False
        )
        min_items_raw = spec_map.get("min_items", 0)
        min_items = _require_int(min_items_raw, f"{generator_type}.min_items")
        if min_items < 0:
            raise PropertySpecError(f"{generator_type}.min_items must be >= 0")
        if "max_items" in spec_map and spec_map.get("max_items") is not None:
            max_items = _require_int(
                spec_map.get("max_items"), f"{generator_type}.max_items"
            )
        else:
            max_items = max(_DEFAULT_MAX_LIST_ITEMS, min_items)
        if max_items < 0:
            raise PropertySpecError(f"{generator_type}.max_items must be >= 0")
        if min_items > max_items:
            raise PropertySpecError(
                f"{generator_type}.min_items must be <= max_items"
            )
        try:
            return st.lists(inner, min_size=min_items, max_size=max_items)
        except Exception as exc:
            raise PropertySpecError(f"invalid {generator_type} bounds: {exc}") from exc
    if generator_type == "dataset_ref":
        ref = _require_nonempty_str(spec_map.get("ref"), "dataset_ref.ref")
        path = _resolve_dataset_path(ref, roots)
        rows = _load_dataset_rows(path, ref)
        try:
            return st.sampled_from(copy.deepcopy(rows))
        except Exception as exc:
            raise PropertySpecError(f"invalid dataset_ref rows: {exc}") from exc
    # Defensive: covered by _GENERATOR_TYPES membership above.
    raise PropertySpecError(f"unsupported generator type {generator_type!r}")


def _generator_dependency(spec: Mapping[str, Any]) -> str | None:
    generator_type = spec.get("type")
    if generator_type != "int_range":
        return None
    if "max_ref" in spec and spec.get("max_ref") is not None:
        return _require_nonempty_str(spec.get("max_ref"), "int_range.max_ref")
    return None


def _validate_max_ref_target(
    generators: Mapping[str, Any], key: str, ref: str
) -> None:
    if ref not in generators:
        raise PropertySpecError(
            f"int_range {key!r} max_ref references unknown generator {ref!r}"
        )
    target = generators.get(ref)
    if not isinstance(target, Mapping):
        raise PropertySpecError(
            f"int_range {key!r} max_ref target {ref!r} is not a generator mapping"
        )
    target_type = target.get("type")
    if target_type == "int_range":
        return
    if target_type == "enum":
        values = target.get("values")
        if (
            isinstance(values, (list, tuple))
            and values
            and all(isinstance(item, int) and not isinstance(item, bool) for item in values)
        ):
            return
    raise PropertySpecError(
        f"int_range {key!r} max_ref must reference an integer-producing generator"
    )


def _topological_generator_order(
    generators: Mapping[str, Any], dependencies: Mapping[str, str]
) -> list[str]:
    visiting: set[str] = set()
    done: set[str] = set()
    order: list[str] = []

    def visit(key: str, stack: list[str]) -> None:
        if key in visiting:
            start = stack.index(key) if key in stack else 0
            cycle = " -> ".join([*stack[start:], key])
            raise PropertySpecError(f"circular max_ref dependency: {cycle}")
        if key in done:
            return
        visiting.add(key)
        dependency = dependencies.get(key)
        if dependency is not None:
            if dependency not in generators:
                raise PropertySpecError(
                    f"int_range {key!r} max_ref references unknown generator {dependency!r}"
                )
            visit(dependency, [*stack, key])
        visiting.remove(key)
        done.add(key)
        order.append(key)

    for key in generators:
        visit(key, [])
    return order


def build_strategy_from_generators(
    generators: Mapping[str, Any],
    dataset_roots: Sequence[str | pathlib.Path] | str | pathlib.Path | None = (),
) -> Any:
    """Compile declarative generator specs into one Hypothesis strategy.

    The returned strategy produces a mapping of generator key -> drawn value.
    ``decimal_range`` values remain exact :class:`~decimal.Decimal` objects so
    safe arithmetic expressions evaluate with fixed-point semantics.
    """

    if not isinstance(generators, Mapping) or len(generators) == 0:
        raise PropertySpecError("generators must be a non-empty mapping")
    _ensure_hypothesis_storage()
    roots = _normalize_dataset_roots(dataset_roots)
    for key in generators:
        if (
            not isinstance(key, str)
            or not key
            or not _GEN_KEY_RE.match(key)
            or key.startswith("_")
            or "__" in key
        ):
            raise PropertySpecError(f"invalid generator name {key!r}")

    compiled: dict[str, tuple[str, Any]] = {}
    dependencies: dict[str, str] = {}
    normalized_generators = dict(generators)

    for key, raw_spec in normalized_generators.items():
        spec = _require_mapping(raw_spec, f"generator {key!r}")
        generator_type = spec.get("type")
        if not isinstance(generator_type, str) or generator_type not in _GENERATOR_TYPES:
            raise PropertySpecError(
                f"generator {key!r} has unsupported type {generator_type!r}"
            )
        if generator_type == "int_range":
            min_value = _require_int(spec.get("min"), f"int_range {key!r}.min")
            has_max = "max" in spec and spec.get("max") is not None
            has_ref = "max_ref" in spec and spec.get("max_ref") is not None
            if has_max and has_ref:
                raise PropertySpecError(
                    f"int_range {key!r} accepts either max or max_ref, not both"
                )
            if has_ref:
                ref = _require_nonempty_str(
                    spec.get("max_ref"), f"int_range {key!r}.max_ref"
                )
                _validate_max_ref_target(normalized_generators, key, ref)
                dependencies[key] = ref
                compiled[key] = ("max_ref", (min_value, ref))
            else:
                if not has_max:
                    raise PropertySpecError(
                        f"int_range {key!r} requires max or max_ref"
                    )
                max_value = _require_int(spec.get("max"), f"int_range {key!r}.max")
                if min_value > max_value:
                    raise PropertySpecError(
                        f"int_range {key!r}.min must be <= max"
                    )
                try:
                    strategy = st.integers(min_value=min_value, max_value=max_value)
                except Exception as exc:
                    raise PropertySpecError(
                        f"invalid int_range {key!r} bounds: {exc}"
                    ) from exc
                compiled[key] = ("static", strategy)
        else:
            compiled[key] = (
                "static",
                _compile_generator_strategy(spec, roots, allow_max_ref=False),
            )

    order = _topological_generator_order(normalized_generators, dependencies)

    @st.composite
    def _draw_generators(draw: Any) -> dict[str, Any]:
        drawn: dict[str, Any] = {}
        for key in order:
            kind, payload = compiled[key]
            if kind == "static":
                drawn[key] = draw(payload)
                continue
            min_value, ref = payload
            ref_value = drawn.get(ref)
            if isinstance(ref_value, bool) or not isinstance(ref_value, int):
                raise PropertySpecError(
                    f"max_ref {ref!r} for {key!r} did not draw an integer"
                )
            upper = ref_value if ref_value >= min_value else min_value
            drawn[key] = draw(st.integers(min_value=min_value, max_value=upper))
        return drawn

    return _draw_generators()


# ---------------------------------------------------------------------------
# Template rendering and private/public evidence helpers
# ---------------------------------------------------------------------------


def _json_friendly(value: Any) -> Any:
    """Convert Decimal values to JSON-friendly numbers without mutating input."""

    if isinstance(value, Decimal):
        if not value.is_finite():
            raise PropertySpecError("non-finite Decimal cannot be rendered")
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, Mapping):
        return {key: _json_friendly(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_friendly(item) for item in value]
    return value


def _stringify_argv_lists(value: Any) -> Any:
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            if key == "argv" and isinstance(item, list):
                result[key] = [
                    element
                    if isinstance(element, str)
                    else ("" if element is None else str(element))
                    for element in item
                ]
            else:
                result[key] = _stringify_argv_lists(item)
        return result
    if isinstance(value, list):
        return [_stringify_argv_lists(item) for item in value]
    return value


def _render_case_payload(template: Any, gen_values: Mapping[str, Any]) -> Any:
    rendered = render_template(template, gen_values, stringify_argv=False)
    rendered = _stringify_argv_lists(rendered)
    return _json_friendly(rendered)


def _copy_private(value: Any) -> Any:
    try:
        return copy.deepcopy(value)
    except Exception:
        return repr(value)


def _meta_str(value: Any, default: str) -> str:
    if isinstance(value, str) and value.strip():
        return value
    return default


def _normalize_failure_class(
    value: Any, default: str = "HARNESS_OR_STARTUP_FAILURE"
) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip().upper()
    if not text or text in _PASS_STRINGS or text in {"NONE", "NULL"}:
        return None
    if text in _FAILURE_CLASS_SET:
        return text
    if text == "MISSING_CAPABILITY":
        return "MISSING_CAPABILITY"
    if "BEHAVIORAL" in text or text.startswith("ASSERT") or text in {"FAIL", "FAILED"}:
        return "BEHAVIORAL_ASSERTION_FAILURE"
    if "PROPERTY" in text:
        return "PROPERTY_GENERATOR_FAILURE"
    if "TIMEOUT" in text:
        return "CASE_TIMEOUT"
    if "CRASH" in text or "SIGNAL" in text or "OOM" in text:
        return "SUT_CRASH_SIGNAL"
    fallback = default if default in _FAILURE_CLASS_SET else "HARNESS_OR_STARTUP_FAILURE"
    return fallback


def _observation_failure(
    observation: Mapping[str, Any],
) -> tuple[str, str] | None:
    if not isinstance(observation, Mapping):
        return "HARNESS_OR_STARTUP_FAILURE", "observation is not a mapping"

    status = observation.get("status")
    if isinstance(status, str):
        upper_status = status.strip().upper()
        if upper_status in _FAILURE_CLASS_SET:
            return upper_status, f"observation status {upper_status}"
        if upper_status in {"ERROR", "HARNESS_ERROR"}:
            return "HARNESS_OR_STARTUP_FAILURE", "observation status error"
        if upper_status in {"FAIL", "FAILED"}:
            return "BEHAVIORAL_ASSERTION_FAILURE", "observation status failed"
        if upper_status in {"CRASH", "CRASHED"}:
            return "SUT_CRASH_SIGNAL", "observation status crash"

    if observation.get("failure_class") is not None:
        normalized = _normalize_failure_class(observation.get("failure_class"))
        if normalized is not None:
            return normalized, f"observation reported {normalized}"

    if observation.get("db_view_tampered") is True:
        return "DB_VIEW_TAMPERED", "db_view_tampered flag is set"
    if observation.get("archive_tree_mismatch") is True:
        return "ARCHIVE_TREE_MISMATCH", "archive_tree_mismatch flag is set"
    if observation.get("oom_killed") is True:
        return "SUT_CRASH_SIGNAL", "SUT reported an out-of-memory kill"

    timeout = observation.get("timeout")
    if timeout is True:
        return "CASE_TIMEOUT", "SUT reported a timeout"
    if isinstance(timeout, str) and timeout.strip():
        if "STARTUP" in timeout.strip().upper():
            return "SUT_STARTUP_TIMEOUT", "SUT reported a startup timeout"
        return "CASE_TIMEOUT", "SUT reported a timeout"

    exit_code = observation.get("exit_code")
    if isinstance(exit_code, str) and exit_code.strip().lstrip("-").isdigit():
        exit_code = int(exit_code.strip())
    if isinstance(exit_code, int) and not isinstance(exit_code, bool):
        if exit_code == 124:
            return "CASE_TIMEOUT", "SUT exit code 124"
        if exit_code in (126, 127):
            return "HARNESS_OR_STARTUP_FAILURE", f"SUT exit code {exit_code}"
        if exit_code in (137, 138, 139, 143):
            return "SUT_CRASH_SIGNAL", f"SUT exit code {exit_code}"

    if observation.get("sut_healthy") is False:
        return "HARNESS_OR_STARTUP_FAILURE", "sut_healthy is false"
    return None


def _evaluation_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Fill canonical ``stdout`` / ``response`` wrappers from flat observations.

    Seam adapters may return either nested selector-ready observations or a
    compact shape with top-level ``exit_code``/``status``/``json``/``text``.
    """

    normalized: dict[str, Any] = dict(observation)
    top_json = normalized.get("json")
    if not isinstance(normalized.get("response"), Mapping):
        response: dict[str, Any] = {}
        if "status" in normalized:
            response["status"] = normalized.get("status")
        if top_json is not None:
            response["json"] = top_json
        if response:
            normalized["response"] = response
    if not isinstance(normalized.get("stdout"), Mapping):
        stdout: dict[str, Any] = {}
        if "exit_code" in normalized:
            stdout["exit_code"] = normalized.get("exit_code")
        if top_json is not None:
            stdout["json"] = top_json
        if "text" in normalized:
            stdout["text"] = normalized.get("text")
        if stdout:
            normalized["stdout"] = stdout
    return normalized


def _row_meta(
    row: Mapping[str, Any],
    *,
    kind: str,
    oracle: str,
    row_id: str,
) -> dict[str, Any]:
    source = "property" if kind == "property" else "concrete"
    return {
        "id": row_id,
        "case_id": row_id,
        "property_id": row_id if kind == "property" else None,
        "row_id": row_id,
        "kind": kind,
        "source": source,
        "oracle": oracle,
        "ac_id": _meta_str(
            row.get("ac_id"), "AC-REG" if oracle == "regressions" else "AC-UNKNOWN"
        ),
        "category": _meta_str(row.get("category"), "regression_holdout")
        if oracle == "regressions"
        else _meta_str(row.get("category"), "unspecified"),
        "invariant": _meta_str(row.get("invariant"), "preserve_regression")
        if oracle == "regressions"
        else _meta_str(row.get("invariant"), "unspecified"),
        "seam": _meta_str(row.get("seam"), "default"),
    }


def _build_case_meta(
    row: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    pool: str | None = None,
    seed_value: int | None = None,
) -> dict[str, Any]:
    case_meta: dict[str, Any] = {
        "id": meta["id"],
        "case_id": meta["case_id"],
        "row_id": meta["row_id"],
        "kind": meta["kind"],
        "source": meta["source"],
        "oracle": meta["oracle"],
        "ac_id": meta["ac_id"],
        "category": meta["category"],
        "invariant": meta["invariant"],
        "seam": meta["seam"],
        "red_proof_mode": row.get("red_proof_mode"),
        "crash_is_defect": row.get("crash_is_defect") is True,
        "pool": pool,
        "seed": seed_value,
    }
    if meta["kind"] == "property":
        case_meta["property_id"] = meta["id"]
        case_meta["registry_adapter"] = row.get("registry_adapter")
    else:
        for key in (
            "twin_scenario",
            "dataset_ref",
            "virtual_clock_env",
            "replay_mode_args",
        ):
            if key in row:
                case_meta[key] = _copy_private(row.get(key))
    return case_meta


def _public_failure_metadata(
    meta: Mapping[str, Any], failure_class: str | None
) -> dict[str, Any]:
    normalized = _normalize_failure_class(
        failure_class, "HARNESS_OR_STARTUP_FAILURE"
    ) or "HARNESS_OR_STARTUP_FAILURE"
    return {
        "ac_id": _meta_str(meta.get("ac_id"), "AC-UNKNOWN"),
        "category": _meta_str(meta.get("category"), "unspecified"),
        "invariant": _meta_str(meta.get("invariant"), "unspecified"),
        "seam": _meta_str(meta.get("seam"), "default"),
        "failure_class": normalized,
        "source": "property" if meta.get("source") == "property" else "concrete",
    }


def _base_case_record(
    meta: Mapping[str, Any],
    status: str,
    failure_class: str | None = None,
) -> dict[str, Any]:
    return {
        "id": meta["id"],
        "case_id": meta["case_id"],
        "row_id": meta["row_id"],
        "kind": meta["kind"],
        "source": meta["source"],
        "oracle": meta["oracle"],
        "ac_id": meta["ac_id"],
        "category": meta["category"],
        "invariant": meta["invariant"],
        "seam": meta["seam"],
        "status": status,
        "result": status,
        "failure_class": failure_class,
        "pool": None,
        "seed": None,
        "gen_values": None,
        "input": None,
        "expected": None,
        "observation": None,
        "failed_postcondition": None,
        "failed_expectations": [],
        "failure_evidence": None,
        "reason": None,
        "pools": {},
        "samples_drawn": 0,
        "samples_executed": 0,
    }


# ---------------------------------------------------------------------------
# Concrete and property observation evaluation
# ---------------------------------------------------------------------------


def _flag_ok(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        for key in ("ok", "passed", "matched", "success"):
            if isinstance(value.get(key), bool):
                return value[key]
        for key in ("result", "status", "outcome", "verdict"):
            item = value.get(key)
            if isinstance(item, str):
                upper = item.strip().upper()
                if upper in _PASS_STRINGS:
                    return True
                if upper in _FAILURE_CLASS_SET or upper in _FAILED_STRINGS:
                    return False
        return None
    if isinstance(value, str):
        upper = value.strip().upper()
        if upper in _PASS_STRINGS:
            return True
        if upper in _FAILURE_CLASS_SET or upper in _FAILED_STRINGS:
            return False
    return None


def _evaluate_db_views(
    assertions: Any, observation: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if assertions is None:
        raise PropertySpecError("expect.db_views must be an array")
    if not isinstance(assertions, list):
        raise PropertySpecError("expect.db_views must be an array")
    if not assertions:
        return []
    if observation.get("db_view_tampered") is True:
        return [
            {
                "condition": "db_views",
                "failure_class": "DB_VIEW_TAMPERED",
                "reason": "oracle view integrity check failed",
            }
        ]
    if "db_view_results" in observation:
        evidence = observation.get("db_view_results")
    elif "db_views" in observation:
        evidence = observation.get("db_views")
    else:
        return [
            {
                "condition": "db_views",
                "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                "reason": "db_view_results evidence is missing",
            }
        ]
    ok: bool | None = None
    if isinstance(evidence, list):
        if len(evidence) < len(assertions):
            return [
                {
                    "condition": "db_views",
                    "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                    "reason": "db_view_results has too few entries",
                }
            ]
        flags = [_flag_ok(item) for item in evidence[: len(assertions)]]
        if all(flag is not None for flag in flags):
            ok = all(bool(flag) for flag in flags)
    elif isinstance(evidence, Mapping):
        direct = _flag_ok(evidence)
        if direct is not None:
            ok = direct
        else:
            flags = []
            for assertion in assertions:
                if isinstance(assertion, Mapping):
                    view_name = assertion.get("view")
                    if isinstance(view_name, str) and view_name in evidence:
                        flags.append(_flag_ok(evidence[view_name]))
            if flags and all(flag is not None for flag in flags):
                ok = all(bool(flag) for flag in flags)
    else:
        ok = _flag_ok(evidence)
    if ok is None:
        return [
            {
                "condition": "db_views",
                "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                "reason": "db_view_results evidence is invalid",
            }
        ]
    if not ok:
        return [
            {
                "condition": "db_views",
                "failure_class": "DB_VIEW_TAMPERED",
                "reason": "db_views assertion failed",
            }
        ]
    return []


def _twin_call_ok(assertion: Mapping[str, Any], value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        flag = _flag_ok(value)
        if flag is not None:
            return flag
        calls = value.get("calls")
        if isinstance(calls, int) and not isinstance(calls, bool):
            min_calls = assertion.get("min_calls", 0)
            max_calls = assertion.get("max_calls")
            if not isinstance(min_calls, int) or isinstance(min_calls, bool):
                min_calls = 0
            if isinstance(max_calls, int) and not isinstance(max_calls, bool):
                return min_calls <= calls <= max_calls
            return calls >= min_calls
    if isinstance(value, int) and not isinstance(value, bool):
        min_calls = assertion.get("min_calls", 0)
        max_calls = assertion.get("max_calls")
        if not isinstance(min_calls, int) or isinstance(min_calls, bool):
            min_calls = 0
        if isinstance(max_calls, int) and not isinstance(max_calls, bool):
            return min_calls <= value <= max_calls
        return value >= min_calls
    return None


def _evaluate_twin_assertions(
    assertions: Any, observation: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if assertions is None:
        raise PropertySpecError("expect.twin_assertions must be an array")
    if not isinstance(assertions, list):
        raise PropertySpecError("expect.twin_assertions must be an array")
    if not assertions:
        return []
    if "twin_results" not in observation:
        return [
            {
                "condition": "twin_assertions",
                "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                "reason": "twin_results evidence is missing",
            }
        ]
    evidence = observation.get("twin_results")
    if isinstance(evidence, bool):
        if evidence:
            return []
        return [
            {
                "condition": "twin_assertions",
                "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
                "reason": "twin assertion failed",
            }
        ]
    failures: list[dict[str, Any]] = []
    indexed: dict[str, Any] = {}
    if isinstance(evidence, Mapping):
        indexed = dict(evidence)
    elif isinstance(evidence, list):
        for item in evidence:
            if not isinstance(item, Mapping):
                continue
            endpoint = item.get("endpoint_id")
            twin = item.get("twin")
            if isinstance(endpoint, str):
                indexed[endpoint] = item
                if isinstance(twin, str):
                    indexed[f"{twin}:{endpoint}"] = item
    else:
        return [
            {
                "condition": "twin_assertions",
                "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                "reason": "twin_results evidence is invalid",
            }
        ]
    for assertion in assertions:
        if not isinstance(assertion, Mapping):
            continue
        endpoint = assertion.get("endpoint_id")
        twin = assertion.get("twin")
        value = None
        if isinstance(endpoint, str) and endpoint in indexed:
            value = indexed[endpoint]
        elif isinstance(endpoint, str) and isinstance(twin, str):
            value = indexed.get(f"{twin}:{endpoint}")
        if value is None and len(assertions) == 1:
            value = indexed
        if value is None:
            failures.append(
                {
                    "condition": "twin_assertions",
                    "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
                    "reason": "twin assertion result is missing",
                }
            )
            continue
        ok = _twin_call_ok(assertion, value)
        if ok is None:
            failures.append(
                {
                    "condition": "twin_assertions",
                    "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                    "reason": "twin assertion evidence is invalid",
                }
            )
        elif not ok:
            failures.append(
                {
                    "condition": "twin_assertions",
                    "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
                    "reason": "twin call count assertion failed",
                }
            )
    return failures


def _evaluate_expect_block(
    expect: Any, observation: Mapping[str, Any]
) -> list[dict[str, Any]]:
    if not isinstance(expect, Mapping):
        raise PropertySpecError("expect block must be a mapping")
    failures: list[dict[str, Any]] = []
    for selector, matcher in expect.items():
        if not isinstance(selector, str) or not selector.strip():
            raise PropertySpecError("expect selectors must be non-empty strings")
        if selector == "db_views":
            failures.extend(_evaluate_db_views(matcher, observation))
            continue
        if selector == "twin_assertions":
            failures.extend(_evaluate_twin_assertions(matcher, observation))
            continue
        found, actual = resolve_selector(selector, observation, env=None)
        if not found:
            failures.append(
                {
                    "condition": selector,
                    "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
                    "reason": f"selector not found: {selector}",
                }
            )
            continue
        matcher_obj = matcher if isinstance(matcher, Mapping) else {"eq": matcher}
        ok, reason = evaluate_matcher(
            actual, matcher_obj, env=None, observation=observation
        )
        if not ok:
            failures.append(
                {
                    "condition": selector,
                    "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
                    "reason": reason,
                }
            )
    return failures


def _evaluate_property_postconditions(
    postconditions: Any,
    observation: Mapping[str, Any],
    gen_values: Mapping[str, Any],
) -> dict[str, Any] | None:
    if not isinstance(postconditions, list) or not postconditions:
        raise PropertySpecError("property generator requires non-empty postconditions")
    for index, condition in enumerate(postconditions):
        if not isinstance(condition, Mapping):
            raise PropertySpecError("postcondition must be a mapping")
        ok, reason = evaluate_postcondition(condition, observation, gen_values)
        if not ok:
            return {
                "index": index,
                "postcondition": _copy_private(dict(condition)),
                "reason": reason,
                "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
            }
    return None


# ---------------------------------------------------------------------------
# Dual-seed property pool execution
# ---------------------------------------------------------------------------


def _timeout_pool_result(
    *,
    prop_id: str,
    oracle: str,
    pool: str,
    seed_value: int,
    samples: int,
) -> dict[str, Any]:
    failure = {
        "status": "ERROR",
        "failure_class": "CASE_TIMEOUT",
        "reason": "max_grade_seconds exceeded",
        "pool": pool,
        "seed": seed_value,
        "gen_values": None,
        "observation": None,
        "failed_postcondition": None,
        "input": None,
    }
    return {
        "id": prop_id,
        "property_id": prop_id,
        "oracle": oracle,
        "pool": pool,
        "seed": seed_value,
        "samples_budget": samples,
        "samples_drawn": 0,
        "drawn_examples": 0,
        "samples_executed": 0,
        "status": "ERROR",
        "failure_class": "CASE_TIMEOUT",
        "failure_evidence": failure,
    }


def _run_property_pool(
    *,
    strategy: Any,
    template: Any,
    prop: Mapping[str, Any],
    postconditions: Any,
    meta: Mapping[str, Any],
    oracle: str,
    prop_id: str,
    pool: str,
    seed_value: int,
    samples: int,
    invoke_seam: Callable[[str, dict[str, Any], dict[str, Any]], Any],
    deadline: float | None,
) -> dict[str, Any]:
    state: dict[str, Any] = {"drawn": 0, "executed": 0, "failure": None}
    seam_name = str(meta["seam"])

    def _fail(
        *,
        status: str,
        failure_class: str,
        reason: str,
        gen_values: Any = None,
        observation: Any = None,
        failed_postcondition: Any = None,
        rendered_input: Any = None,
        failed_postcondition_index: int | None = None,
    ) -> None:
        if state["failure"] is not None:
            return
        evidence: dict[str, Any] = {
            "status": status,
            "pool": pool,
            "seed": seed_value,
            "gen_values": _copy_private(gen_values),
            "observation": _copy_private(observation),
            "failed_postcondition": _copy_private(failed_postcondition),
            "failure_class": failure_class,
            "reason": reason,
            "input": _copy_private(rendered_input),
        }
        if failed_postcondition_index is not None:
            evidence["failed_postcondition_index"] = failed_postcondition_index
        state["failure"] = evidence

    def _on_example(gen_values: Any) -> None:
        state["drawn"] += 1
        if state["failure"] is not None:
            return
        if _deadline_reached(deadline):
            _fail(
                status="ERROR",
                failure_class="CASE_TIMEOUT",
                reason="max_grade_seconds exceeded",
                gen_values=gen_values,
            )
            return
        if not isinstance(gen_values, Mapping):
            _fail(
                status="ERROR",
                failure_class="PROPERTY_GENERATOR_FAILURE",
                reason="generator strategy did not produce a mapping",
                gen_values=gen_values,
            )
            return
        try:
            rendered_payload = _render_case_payload(template, gen_values)
        except Exception as exc:
            _fail(
                status="ERROR",
                failure_class="PROPERTY_GENERATOR_FAILURE",
                reason=f"template rendering failed: {type(exc).__name__}",
                gen_values=gen_values,
            )
            return
        state["executed"] += 1
        case_meta = _build_case_meta(
            prop, meta, pool=pool, seed_value=seed_value
        )
        try:
            observation = invoke_seam(seam_name, rendered_payload, case_meta)
        except Exception as exc:
            _fail(
                status="ERROR",
                failure_class="HARNESS_OR_STARTUP_FAILURE",
                reason=f"seam invocation raised {type(exc).__name__}",
                gen_values=gen_values,
                rendered_input=rendered_payload,
            )
            return
        if _deadline_reached(deadline):
            _fail(
                status="ERROR",
                failure_class="CASE_TIMEOUT",
                reason="max_grade_seconds exceeded",
                gen_values=gen_values,
                observation=observation,
                rendered_input=rendered_payload,
            )
            return
        if not isinstance(observation, Mapping):
            _fail(
                status="ERROR",
                failure_class="HARNESS_OR_STARTUP_FAILURE",
                reason="seam observation is not a mapping",
                gen_values=gen_values,
                rendered_input=rendered_payload,
            )
            return
        obs_failure = _observation_failure(observation)
        if obs_failure is not None:
            failure_class, reason = obs_failure
            _fail(
                status="FAIL",
                failure_class=failure_class,
                reason=reason,
                gen_values=gen_values,
                observation=observation,
                rendered_input=rendered_payload,
            )
            return
        try:
            failed_postcondition = _evaluate_property_postconditions(
                postconditions, _evaluation_observation(observation), gen_values
            )
        except (
            SafeExprError,
            UnsupportedCapabilityError,
            PropertySpecError,
            TypeError,
            ValueError,
        ) as exc:
            _fail(
                status="ERROR",
                failure_class="PROPERTY_GENERATOR_FAILURE",
                reason=f"postcondition evaluation failed: {type(exc).__name__}",
                gen_values=gen_values,
                observation=observation,
                rendered_input=rendered_payload,
            )
            return
        except Exception as exc:
            _fail(
                status="ERROR",
                failure_class="PROPERTY_GENERATOR_FAILURE",
                reason=f"postcondition evaluation failed: {type(exc).__name__}",
                gen_values=gen_values,
                observation=observation,
                rendered_input=rendered_payload,
            )
            return
        if failed_postcondition is not None:
            _fail(
                status="FAIL",
                failure_class=failed_postcondition["failure_class"],
                reason=failed_postcondition["reason"],
                gen_values=gen_values,
                observation=observation,
                failed_postcondition=failed_postcondition["postcondition"],
                failed_postcondition_index=failed_postcondition["index"],
                rendered_input=rendered_payload,
            )

    @given(strategy)
    @settings(
        max_examples=samples,
        database=None,
        deadline=None,
        phases=[Phase.generate],
        derandomize=False,
        suppress_health_check=list(HealthCheck),
    )
    @seed(seed_value)
    def _execute_examples(gen_values: Any) -> None:
        _on_example(gen_values)

    runner_error: BaseException | None = None
    try:
        _execute_examples()
    except Exception as exc:
        runner_error = exc

    if state["failure"] is None and runner_error is not None:
        _fail(
            status="ERROR",
            failure_class="PROPERTY_GENERATOR_FAILURE",
            reason=f"Hypothesis execution failed: {type(runner_error).__name__}",
        )
    evidence = state["failure"]
    return {
        "id": prop_id,
        "property_id": prop_id,
        "oracle": oracle,
        "pool": pool,
        "seed": seed_value,
        "samples_budget": samples,
        "samples_drawn": state["drawn"],
        "drawn_examples": state["drawn"],
        "samples_executed": state["executed"],
        "status": "PASS" if evidence is None else evidence["status"],
        "failure_class": None if evidence is None else evidence["failure_class"],
        "failure_evidence": evidence,
    }


def _extract_property_template(prop: Mapping[str, Any]) -> Any:
    if "request_template" in prop:
        return prop.get("request_template")
    if "input_template" in prop:
        return prop.get("input_template")
    raise PropertySpecError(
        "property generator requires request_template or input_template"
    )


def _evaluate_property_case(
    *,
    prop: Mapping[str, Any],
    oracle: str,
    row_id: str,
    regression_seed: int,
    ephemeral_seed_value: int,
    sample_counts: Mapping[str, int],
    dataset_roots: Sequence[pathlib.Path],
    invoke_seam: Callable[[str, dict[str, Any], dict[str, Any]], Any],
    deadline: float | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta = _row_meta(prop, kind="property", oracle=oracle, row_id=row_id)
    try:
        template = _extract_property_template(prop)
        postconditions = prop.get("postconditions")
        if not isinstance(postconditions, list) or not postconditions:
            raise PropertySpecError(
                "property generator requires non-empty postconditions"
            )
        generators = prop.get("generators")
        if not isinstance(generators, Mapping) or not generators:
            raise PropertySpecError(
                "property generator requires a non-empty generators mapping"
            )
        strategy = build_strategy_from_generators(
            generators, dataset_roots=dataset_roots
        )
    except PropertySpecError as exc:
        record = _base_case_record(meta, "ERROR", "PROPERTY_GENERATOR_FAILURE")
        record["reason"] = str(exc)
        return record, []
    except Exception as exc:
        record = _base_case_record(meta, "ERROR", "PROPERTY_GENERATOR_FAILURE")
        record["reason"] = f"property specification error: {type(exc).__name__}"
        return record, []

    pools: dict[str, dict[str, Any]] = {}
    pool_runs: list[dict[str, Any]] = []
    pool_specs = (
        (
            "regression",
            regression_seed,
            sample_counts["property_samples_regression"],
        ),
        (
            "ephemeral",
            ephemeral_seed_value,
            sample_counts["property_samples_ephemeral"],
        ),
    )
    for pool_name, seed_value, samples in pool_specs:
        if _deadline_reached(deadline):
            pool_result = _timeout_pool_result(
                prop_id=row_id,
                oracle=oracle,
                pool=pool_name,
                seed_value=seed_value,
                samples=samples,
            )
        else:
            pool_result = _run_property_pool(
                strategy=strategy,
                template=template,
                prop=prop,
                postconditions=postconditions,
                meta=meta,
                oracle=oracle,
                prop_id=row_id,
                pool=pool_name,
                seed_value=seed_value,
                samples=samples,
                invoke_seam=invoke_seam,
                deadline=deadline,
            )
        pools[pool_name] = pool_result
        pool_runs.append(pool_result)

    chosen_evidence: dict[str, Any] | None = None
    for pool_name in ("regression", "ephemeral"):
        pool_result = pools[pool_name]
        if pool_result["status"] != "PASS" and chosen_evidence is None:
            chosen_evidence = pool_result.get("failure_evidence")
    status = "PASS" if chosen_evidence is None else chosen_evidence["status"]
    failure_class = (
        None if chosen_evidence is None else chosen_evidence["failure_class"]
    )
    record = _base_case_record(meta, status, failure_class)
    record["pools"] = pools
    record["samples_drawn"] = sum(
        int(pool.get("samples_drawn") or 0) for pool in pools.values()
    )
    record["samples_executed"] = sum(
        int(pool.get("samples_executed") or 0) for pool in pools.values()
    )
    record["drawn_examples"] = record["samples_drawn"]
    if chosen_evidence is not None:
        record["pool"] = chosen_evidence.get("pool")
        record["seed"] = chosen_evidence.get("seed")
        record["gen_values"] = chosen_evidence.get("gen_values")
        record["input"] = chosen_evidence.get("input")
        record["observation"] = chosen_evidence.get("observation")
        record["failed_postcondition"] = chosen_evidence.get(
            "failed_postcondition"
        )
        record["reason"] = chosen_evidence.get("reason")
        record["failure_evidence"] = chosen_evidence
        if "failed_postcondition_index" in chosen_evidence:
            record["failed_postcondition_index"] = chosen_evidence[
                "failed_postcondition_index"
            ]
    return record, pool_runs


# ---------------------------------------------------------------------------
# Concrete case execution
# ---------------------------------------------------------------------------


def _evaluate_concrete_case(
    *,
    case: Mapping[str, Any],
    oracle: str,
    row_id: str,
    invoke_seam: Callable[[str, dict[str, Any], dict[str, Any]], Any],
    deadline: float | None,
) -> dict[str, Any]:
    meta = _row_meta(case, kind="concrete", oracle=oracle, row_id=row_id)
    raw_input = case.get("input")
    try:
        payload = _json_friendly(_copy_private(raw_input))
    except Exception as exc:
        record = _base_case_record(meta, "ERROR", "HARNESS_OR_STARTUP_FAILURE")
        record["reason"] = f"concrete input could not be rendered: {type(exc).__name__}"
        return record
    try:
        expected = _copy_private(case.get("expect"))
    except Exception:
        expected = None

    if _deadline_reached(deadline):
        record = _base_case_record(meta, "ERROR", "CASE_TIMEOUT")
        record["input"] = payload
        record["expected"] = expected
        record["reason"] = "max_grade_seconds exceeded"
        return record

    seam_name = str(meta["seam"])
    case_meta = _build_case_meta(case, meta)
    try:
        observation = invoke_seam(seam_name, payload, case_meta)
    except Exception as exc:
        record = _base_case_record(meta, "ERROR", "HARNESS_OR_STARTUP_FAILURE")
        record["input"] = payload
        record["expected"] = expected
        record["reason"] = f"seam invocation raised {type(exc).__name__}"
        return record

    if _deadline_reached(deadline):
        record = _base_case_record(meta, "ERROR", "CASE_TIMEOUT")
        record["input"] = payload
        record["expected"] = expected
        record["observation"] = _copy_private(observation)
        record["reason"] = "max_grade_seconds exceeded"
        return record

    if not isinstance(observation, Mapping):
        record = _base_case_record(meta, "ERROR", "HARNESS_OR_STARTUP_FAILURE")
        record["input"] = payload
        record["expected"] = expected
        record["reason"] = "seam observation is not a mapping"
        return record

    obs_failure = _observation_failure(observation)
    if obs_failure is not None:
        failure_class, reason = obs_failure
        record = _base_case_record(meta, "FAIL", failure_class)
        record["input"] = payload
        record["expected"] = expected
        record["observation"] = _copy_private(observation)
        record["reason"] = reason
        return record

    try:
        failed_expectations = _evaluate_expect_block(
            case.get("expect"), _evaluation_observation(observation)
        )
    except (
        SafeExprError,
        UnsupportedCapabilityError,
        PropertySpecError,
        TypeError,
        ValueError,
    ) as exc:
        record = _base_case_record(meta, "ERROR", "HARNESS_OR_STARTUP_FAILURE")
        record["input"] = payload
        record["expected"] = expected
        record["observation"] = _copy_private(observation)
        record["reason"] = f"expectation evaluation failed: {type(exc).__name__}"
        return record
    except Exception as exc:
        record = _base_case_record(meta, "ERROR", "HARNESS_OR_STARTUP_FAILURE")
        record["input"] = payload
        record["expected"] = expected
        record["observation"] = _copy_private(observation)
        record["reason"] = f"expectation evaluation failed: {type(exc).__name__}"
        return record

    if failed_expectations:
        failure_class = failed_expectations[0].get(
            "failure_class", "BEHAVIORAL_ASSERTION_FAILURE"
        )
        record = _base_case_record(meta, "FAIL", failure_class)
        record["input"] = payload
        record["expected"] = expected
        record["observation"] = _copy_private(observation)
        record["failed_expectations"] = failed_expectations
        record["reason"] = "; ".join(
            f"{item.get('condition', '?')}: {item.get('reason', 'failed')}"
            for item in failed_expectations
        )
        return record

    record = _base_case_record(meta, "PASS", None)
    record["input"] = payload
    record["expected"] = expected
    record["observation"] = _copy_private(observation)
    return record


# ---------------------------------------------------------------------------
# Unified holdout grader
# ---------------------------------------------------------------------------


def _row_identifier(row: Mapping[str, Any], fallback: str) -> str:
    candidate = row.get("id")
    if isinstance(candidate, str) and candidate.strip():
        return candidate
    return fallback


def _collect_work_items(
    contract: Mapping[str, Any], regressions: Sequence[Any]
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for oracle_key in ("private_oracle_a", "private_oracle_b"):
        oracle = contract.get(oracle_key)
        if not isinstance(oracle, Mapping):
            continue
        concrete = oracle.get("concrete_cases")
        if isinstance(concrete, list):
            for index, row in enumerate(concrete):
                row_id = (
                    _row_identifier(row, f"{oracle_key}-CASE-{index + 1}")
                    if isinstance(row, Mapping)
                    else f"{oracle_key}-CASE-{index + 1}"
                )
                if isinstance(row, Mapping):
                    items.append(
                        {
                            "oracle": oracle_key,
                            "kind": "concrete",
                            "row": row,
                            "row_id": row_id,
                        }
                    )
                else:
                    items.append(
                        {
                            "oracle": oracle_key,
                            "kind": _WORK_ITEM_INVALID,
                            "row": None,
                            "row_id": row_id,
                            "reason": "concrete case entry is not a mapping",
                        }
                    )
        elif concrete is not None:
            items.append(
                {
                    "oracle": oracle_key,
                    "kind": _WORK_ITEM_INVALID,
                    "row": None,
                    "row_id": f"{oracle_key}-CONCRETE",
                    "reason": "concrete_cases is not an array",
                }
            )
        properties = oracle.get("property_generators")
        if isinstance(properties, list):
            for index, row in enumerate(properties):
                row_id = (
                    _row_identifier(row, f"{oracle_key}-PROP-{index + 1}")
                    if isinstance(row, Mapping)
                    else f"{oracle_key}-PROP-{index + 1}"
                )
                if isinstance(row, Mapping):
                    items.append(
                        {
                            "oracle": oracle_key,
                            "kind": "property",
                            "row": row,
                            "row_id": row_id,
                        }
                    )
                else:
                    items.append(
                        {
                            "oracle": oracle_key,
                            "kind": _WORK_ITEM_INVALID,
                            "row": None,
                            "row_id": row_id,
                            "reason": "property generator entry is not a mapping",
                        }
                    )
        elif properties is not None:
            items.append(
                {
                    "oracle": oracle_key,
                    "kind": _WORK_ITEM_INVALID,
                    "row": None,
                    "row_id": f"{oracle_key}-PROPERTIES",
                    "reason": "property_generators is not an array",
                }
            )

    for index, raw in enumerate(regressions):
        fallback = f"REG-{index + 1}"
        if not isinstance(raw, Mapping):
            items.append(
                {
                    "oracle": "regressions",
                    "kind": _WORK_ITEM_INVALID,
                    "row": None,
                    "row_id": fallback,
                    "reason": "regression holder is not a mapping",
                }
            )
            continue
        row = dict(raw)
        kind_hint = raw.get("kind")
        if isinstance(raw.get("property"), Mapping) and "generators" not in row:
            nested = dict(raw["property"])
            if "id" not in nested and "id" in raw:
                nested["id"] = raw.get("id")
            row = nested
        elif isinstance(raw.get("case"), Mapping) and "input" not in row:
            nested = dict(raw["case"])
            if "id" not in nested and "id" in raw:
                nested["id"] = raw.get("id")
            row = nested
        row_id = _row_identifier(row, fallback)
        if (
            kind_hint == "property"
            or "generators" in row
            or "postconditions" in row
            or "request_template" in row
            or "input_template" in row
        ):
            kind = "property"
        else:
            kind = "concrete"
        items.append(
            {
                "oracle": "regressions",
                "kind": kind,
                "row": row,
                "row_id": row_id,
            }
        )
    return items


def grade_contract_holdouts(
    contract: Mapping[str, Any],
    contract_sha256: str,
    config: dict[str, Any] | None = None,
    invoke_seam: Callable[[str, dict[str, Any], dict[str, Any]], Any] | None = None,
    ephemeral_seed: str | None = None,
    regressions: Sequence[Mapping[str, Any]] | None = (),
    dataset_roots: Sequence[str | pathlib.Path] | str | pathlib.Path | None = (),
    max_grade_seconds: float | None = None,
) -> dict[str, Any]:
    """Grade concrete holdouts, dual-seed properties and promoted regressions.

    ``invoke_seam`` is called as ``invoke_seam(seam_name, case_payload,
    case_meta)`` and returns an observation mapping.  Raw private evidence is
    returned in ``cases`` / ``raw_result_bundle``; public failure metadata is
    restricted to the allowlisted sanitizer fields.
    """

    if callable(config) and not callable(invoke_seam):
        replacement_config = invoke_seam if isinstance(invoke_seam, dict) else None
        config, invoke_seam = replacement_config, config
    if not isinstance(contract, Mapping):
        raise PropertySpecError("contract must be a mapping")
    if not isinstance(contract_sha256, str):
        raise PropertySpecError("contract_sha256 must be a string")
    if not callable(invoke_seam):
        raise PropertySpecError("invoke_seam must be callable")
    _ensure_hypothesis_storage()

    contract_dict = dict(contract)
    if regressions is None:
        regression_items: list[Mapping[str, Any]] = []
    elif isinstance(regressions, Mapping):
        regression_items = [dict(regressions)]
    elif isinstance(regressions, (str, bytes, bytearray)):
        raise PropertySpecError("regressions must be a sequence of mappings")
    else:
        try:
            regression_items = list(regressions)
        except TypeError as exc:
            raise PropertySpecError(
                "regressions must be a sequence of mappings"
            ) from exc

    roots = _normalize_dataset_roots(dataset_roots)
    if ephemeral_seed is None or (
        isinstance(ephemeral_seed, str) and not ephemeral_seed
    ):
        effective_ephemeral_seed = secrets.token_hex(16)
    elif isinstance(ephemeral_seed, str):
        effective_ephemeral_seed = ephemeral_seed
    else:
        raise PropertySpecError("ephemeral_seed must be a string or null")

    lane = contract_dict.get("lane")
    if lane not in {"fast", "standard", "high-risk"}:
        lane = "standard"
    change_type = contract_dict.get("change_type")
    if change_type not in {
        "feature",
        "bugfix",
        "refactor",
        "docs_only",
        "bootstrap",
    }:
        change_type = "feature"
    sample_counts = lane_sample_budgets(config, lane)
    grade_budget = _effective_grade_budget(config, max_grade_seconds)
    deadline = time.monotonic() + grade_budget

    public_packet = contract_dict.get("public_packet")
    ac_status_map: dict[str, str] = {}
    if isinstance(public_packet, Mapping):
        criteria = public_packet.get("acceptance_criteria")
        if isinstance(criteria, list):
            for entry in criteria:
                if isinstance(entry, Mapping):
                    ac_id = entry.get("id")
                    if isinstance(ac_id, str) and ac_id:
                        ac_status_map[ac_id] = "UNOBSERVED"

    cases: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    property_runs: list[dict[str, Any]] = []
    property_seeds: dict[str, dict[str, int]] = {}
    ephemeral_seeds: dict[str, Any] = {
        "ephemeral_seed": effective_ephemeral_seed,
    }

    work_items = _collect_work_items(contract_dict, regression_items)
    for item in work_items:
        oracle = str(item["oracle"])
        kind = str(item["kind"])
        row = item.get("row")
        row_id = str(item["row_id"])
        if kind == _WORK_ITEM_INVALID or not isinstance(row, Mapping):
            meta = _row_meta(
                {},
                kind="concrete",
                oracle=oracle,
                row_id=row_id,
            )
            record = _base_case_record(
                meta, "ERROR", "HARNESS_OR_STARTUP_FAILURE"
            )
            record["reason"] = str(
                item.get("reason") or "holdout entry is not a mapping"
            )
        elif kind == "concrete":
            record = _evaluate_concrete_case(
                case=row,
                oracle=oracle,
                row_id=row_id,
                invoke_seam=invoke_seam,
                deadline=deadline,
            )
        else:
            regression_seed = regression_seed_int(contract_sha256, row_id)
            ephemeral_seed_value = ephemeral_seed_int(
                effective_ephemeral_seed, row_id
            )
            property_seeds[row_id] = {
                "regression": regression_seed,
                "ephemeral": ephemeral_seed_value,
            }
            ephemeral_seeds[row_id] = ephemeral_seed_value
            ephemeral_seeds[f"{row_id}:regression"] = regression_seed
            ephemeral_seeds[f"{row_id}:ephemeral"] = ephemeral_seed_value
            record, pool_runs = _evaluate_property_case(
                prop=row,
                oracle=oracle,
                row_id=row_id,
                regression_seed=regression_seed,
                ephemeral_seed_value=ephemeral_seed_value,
                sample_counts=sample_counts,
                dataset_roots=roots,
                invoke_seam=invoke_seam,
                deadline=deadline,
            )
            property_runs.extend(pool_runs)

        cases.append(record)
        meta_for_public = {
            "ac_id": record.get("ac_id"),
            "category": record.get("category"),
            "invariant": record.get("invariant"),
            "seam": record.get("seam"),
            "source": record.get("source"),
        }
        status = record.get("status")
        ac_id = record.get("ac_id")
        if isinstance(ac_id, str) and ac_id:
            if ac_id not in ac_status_map:
                ac_status_map[ac_id] = "UNOBSERVED"
            if status in {"FAIL", "ERROR"}:
                ac_status_map[ac_id] = "FAIL"
            elif status == "PASS" and ac_status_map.get(ac_id) == "UNOBSERVED":
                ac_status_map[ac_id] = "PASS"
        if status != "PASS":
            failures.append(
                _public_failure_metadata(meta_for_public, record.get("failure_class"))
            )

    passed_count = sum(1 for case in cases if case.get("status") == "PASS")
    failed_count = sum(1 for case in cases if case.get("status") == "FAIL")
    errored_count = sum(1 for case in cases if case.get("status") == "ERROR")
    summary = {
        "total_cases": len(cases),
        "passed": passed_count,
        "failed": failed_count,
        "errored": errored_count,
    }
    verdict = (
        "PASS"
        if failed_count == 0
        and errored_count == 0
        and summary["total_cases"] > 0
        else "FAIL"
    )

    a_failed = {
        case.get("ac_id")
        for case in cases
        if case.get("oracle") == "private_oracle_a"
        and case.get("status") in {"FAIL", "ERROR"}
    }
    examiner_b_only_failures: list[str] = []
    for case in cases:
        if case.get("oracle") != "private_oracle_b":
            continue
        if case.get("status") not in {"FAIL", "ERROR"}:
            continue
        ac_id = case.get("ac_id")
        if (
            isinstance(ac_id, str)
            and ac_id
            and ac_id not in a_failed
            and ac_id not in examiner_b_only_failures
        ):
            examiner_b_only_failures.append(ac_id)

    warnings: list[str] = []
    if contract_dict.get("change_type") == "refactor" and len(regression_items) == 0:
        warnings.append(ZERO_REGRESSION_HOLDOUTS_WARNING)
    deadline_exceeded = any(
        "max_grade_seconds exceeded" in str(case.get("reason") or "")
        for case in cases
    )

    task_id = contract_dict.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        task_id = "TASK"
    raw_result_bundle: dict[str, Any] = {
        "task_id": task_id,
        "lane": lane,
        "change_type": change_type,
        "verdict": verdict,
        "summary": dict(summary),
        "failures": [dict(item) for item in failures],
        "cases": cases,
        "contract_sha256": contract_sha256,
        "warnings": list(warnings),
        "ac_status_map": dict(ac_status_map),
        "examiner_b_only_failures": list(examiner_b_only_failures),
        "ephemeral_seeds": dict(ephemeral_seeds),
        "property_seeds": property_seeds,
        "property_runs": property_runs,
        "deadline_exceeded": deadline_exceeded,
    }

    return {
        "verdict": verdict,
        "summary": summary,
        "ac_status_map": ac_status_map,
        "examiner_b_only_failures": examiner_b_only_failures,
        "warnings": warnings,
        "ephemeral_seeds": ephemeral_seeds,
        "property_seeds": property_seeds,
        "property_runs": property_runs,
        "cases": cases,
        "failures": failures,
        "raw_result_bundle": raw_result_bundle,
        "deadline_exceeded": deadline_exceeded,
        "lane": lane,
        "change_type": change_type,
        "contract_sha256": contract_sha256,
        "ephemeral_seed": effective_ephemeral_seed,
    }


__all__ = [
    "PropertySpecError",
    "ZERO_REGRESSION_HOLDOUTS_WARNING",
    "build_strategy_from_generators",
    "ephemeral_seed_int",
    "grade_contract_holdouts",
    "lane_sample_budgets",
    "regression_seed_int",
]
