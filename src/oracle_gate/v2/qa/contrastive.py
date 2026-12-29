"""Contrastive + V3/V4 Mutant Harness Check routed through the Trusted Execution Substrate.

Eliminates duplicated preflight and scrubbed pytest runners: delegates directly to
``substrate.preflight.preflight_candidate_tree`` and ``substrate.sandbox.run_isolated_pytest_suite``.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from ...locked_paths import SAFE_GIT_FLAGS
from ...yaml_io import load_structured_file, sha256_bytes
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.preflight import _collect_conftest_hashes, preflight_candidate_tree
from ..substrate.sandbox import _checkout_git_commit, run_isolated_pytest_suite, stage_pristine_tree
from .common import _changed_lines_by_file, _changed_source_files
from .v0_v1_v2 import (
    MOCKED_INTERNAL_PATTERNS,
    SELF_REFERENTIAL_PATTERNS,
    _inspect_python_ast_anti_tautology,
)
from .v3_mutants import (
    _generate_side_effect_drop_mutants,
    _mutated_return_replacement,
    generate_python_mutants,
)

ENGINE_MIN_V4_KILL_RATIO: float = 0.75

NEGATIVE_NAME_HINTS: tuple[str, ...] = (
    "invalid", "reject", "fail", "error", "deny", "negative", "boundary", "edge",
    "empty", "bad", "missing", "forbidden", "zero", "overflow", "underflow", "false",
    "block", "mismatch", "raise", "exceed", "limit", "cap", "denied", "tamper",
    "corrupt", "broken",
)

NEGATIVE_LITERALS: frozenset[Any] = frozenset(
    {
        False, None, 0, -1, "", "FAIL", "RED", "REJECT", "ERROR", "DENY",
        "BLOCKED", "INVALID", 400, 401, 403, 404, 409, 422, 429, 500,
    }
)

V4_KEYWORDS: tuple[str, ...] = (
    "v4", "side_effect", "side-effect", "sideeffect", "audit", "persist",
    "log_drop", "drop_log", "skip_log", "skip_write", "skip_audit", "drop_write",
    "write_drop", "state_mutation", "db_write", "emit", "notify", "telemetry",
    "metric", "journal", "cleanup", "rollback", "file_write",
)

SIDE_EFFECT_DIFF_RE = re.compile(
    r"(?:\.write(?:_text|_bytes|_json)?\s*\(|\.append\s*\(|log(?:ger)?\.|audit|record_|persist|save_|emit|notify|open\s*\([^)]*['\"][wa]|unlink\s*\(|mkdir\s*\()",
    re.I,
)

_CONFIG_FILENAMES: frozenset[str] = frozenset({"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"})

_PROBE_RUNNER_PY = r"""
import importlib
import inspect
import json
import math
import sys

payload = json.loads(sys.stdin.read())
for p in payload["sys_paths"]:
    if p not in sys.path:
        sys.path.append(p)

mod = importlib.import_module(payload["entry_module"])
fn = getattr(mod, payload["entry_function"])
sig = inspect.signature(fn)
params = list(sig.parameters.values())


def invoke(inp):
    if isinstance(inp, dict):
        if len(params) == 1 and params[0].name not in inp and params[0].kind not in (
            inspect.Parameter.VAR_KEYWORD,
        ):
            return fn(inp)
        return fn(**inp)
    if isinstance(inp, list):
        return fn(*inp)
    return fn(inp)


def values_equal(actual, expected):
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is bool and type(expected) is bool and actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(values_equal(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list) and isinstance(actual, (list, tuple)):
        return len(actual) == len(expected) and all(values_equal(a, e) for a, e in zip(actual, expected))
    return actual == expected


def extract_number(val):
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, dict):
        nums = [float(v) for v in val.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(nums) == 1:
            return nums[0]
    return None


probe_failures = []
for idx, probe in enumerate(payload.get("probes") or []):
    pid = str(probe.get("id") or f"probe_{idx}")
    inp = probe.get("input")
    exp_raises = probe.get("expect_raises")
    has_expect = "expect" in probe
    try:
        actual = invoke(inp)
    except Exception as exc:
        if exp_raises:
            names = {cls.__name__ for cls in type(exc).__mro__}
            if exp_raises not in names:
                probe_failures.append({"id": pid, "reason": f"wrong_exception:{type(exc).__name__}"})
        else:
            probe_failures.append({"id": pid, "reason": f"unexpected_exception:{type(exc).__name__}"})
        continue
    if exp_raises:
        probe_failures.append({"id": pid, "reason": f"did_not_raise:{exp_raises}"})
    elif has_expect and not values_equal(actual, probe["expect"]):
        probe_failures.append({"id": pid, "reason": "value_mismatch"})

meta_failures = []
for idx, rel in enumerate(payload.get("metamorphic_relations") or []):
    rid = str(rel.get("id") or f"meta_{idx}")
    rel_desc = (str(rel.get("relation") or "") + " " + str(rel.get("description") or "")).lower()
    try:
        if "base_input" in rel and "scaled_input" in rel:
            out_base = invoke(rel["base_input"])
            out_scaled = invoke(rel["scaled_input"])
            factor = float(rel.get("scale_factor", 1.0))
            nb = extract_number(out_base)
            ns = extract_number(out_scaled)
            if nb is not None and ns is not None:
                if (
                    any(k in rel_desc for k in ("strictly_increasing", "strictly increasing", "greater"))
                    and not any(k in rel_desc for k in ("linear", "scale", "homogen", "proport", "multipl", "exact"))
                    and "scale_factor" not in rel
                ):
                    if factor > 1.0 and not (ns > nb):
                        meta_failures.append({"id": rid, "reason": "not_strictly_increasing_scaled"})
                elif any(k in rel_desc for k in ("linear", "scale", "homogen", "proport", "multipl")) or factor != 1.0:
                    if (factor != 1.0 and nb != 0.0 and math.isclose(ns, nb, rel_tol=1e-9, abs_tol=1e-9)) or (
                        not math.isclose(ns, nb * factor, rel_tol=1e-2, abs_tol=0.02)
                    ):
                        meta_failures.append({"id": rid, "reason": "scaling_mismatch"})
            elif isinstance(out_base, dict) and isinstance(out_scaled, dict):
                num_keys = [
                    k for k in out_base
                    if isinstance(out_base.get(k), (int, float))
                    and not isinstance(out_base.get(k), bool)
                    and isinstance(out_scaled.get(k), (int, float))
                ]
                if factor != 1.0 and num_keys:
                    scaled_any = any(
                        math.isclose(float(out_scaled[k]), float(out_base[k]) * factor, rel_tol=1e-2, abs_tol=0.02)
                        and float(out_base[k]) != 0.0
                        for k in num_keys
                    )
                    unchanged_all = all(
                        math.isclose(float(out_scaled[k]), float(out_base[k]), rel_tol=1e-9, abs_tol=1e-9)
                        for k in num_keys
                    )
                    if unchanged_all or (not scaled_any and "scale" in rel_desc):
                        meta_failures.append({"id": rid, "reason": "dict_scaling_mismatch"})
            elif factor != 1.0 and values_equal(out_base, out_scaled):
                meta_failures.append({"id": rid, "reason": "invariant_under_scaling"})
        elif isinstance(rel.get("inputs"), list) and len(rel["inputs"]) >= 2:
            outs = [invoke(item) for item in rel["inputs"]]
            nums = [extract_number(o) for o in outs]
            all_nums = all(n is not None for n in nums)
            has_le = "<=" in rel_desc
            has_ge = ">=" in rel_desc
            has_lt = "<" in rel_desc.replace("<=", "")
            has_gt = ">" in rel_desc.replace(">=", "")
            if any(k in rel_desc for k in ("strictly_increasing", "strictly increasing", "strict_inc")) or (has_lt and not has_le):
                if all_nums and not all(nums[i] < nums[i + 1] for i in range(len(nums) - 1)):
                    meta_failures.append({"id": rid, "reason": "not_strictly_increasing"})
            elif any(k in rel_desc for k in ("monotonic_increasing", "monotonically increasing", "non_decreasing", "non-decreasing", "increasing")) or has_le:
                if all_nums and not all(nums[i] <= nums[i + 1] + 1e-9 for i in range(len(nums) - 1)):
                    meta_failures.append({"id": rid, "reason": "not_monotonic_increasing"})
                elif all_nums and len(set(nums)) == 1 and "strict" in rel_desc:
                    meta_failures.append({"id": rid, "reason": "constant_output"})
            elif any(k in rel_desc for k in ("strictly_decreasing", "strictly decreasing", "strict_dec")) or (has_gt and not has_ge):
                if all_nums and not all(nums[i] > nums[i + 1] for i in range(len(nums) - 1)):
                    meta_failures.append({"id": rid, "reason": "not_strictly_decreasing"})
            elif any(k in rel_desc for k in ("monotonic_decreasing", "monotonically decreasing", "non_increasing", "non-increasing", "decreasing")) or has_ge:
                if all_nums and not all(nums[i] >= nums[i + 1] - 1e-9 for i in range(len(nums) - 1)):
                    meta_failures.append({"id": rid, "reason": "not_monotonic_decreasing"})
            elif any(k in rel_desc for k in ("additive", "superadditive", "subadditive")) and len(nums) == 3 and all_nums:
                if "superadditive" in rel_desc:
                    if not (nums[2] + 1e-9 >= nums[0] + nums[1]):
                        meta_failures.append({"id": rid, "reason": "not_superadditive"})
                elif "subadditive" in rel_desc:
                    if not (nums[2] <= nums[0] + nums[1] + 1e-9):
                        meta_failures.append({"id": rid, "reason": "not_subadditive"})
                else:
                    if not math.isclose(nums[2], nums[0] + nums[1], rel_tol=1e-5, abs_tol=1e-6):
                        meta_failures.append({"id": rid, "reason": "not_additive"})
            elif any(k in rel_desc for k in ("invariant", "equal", "commutat", "symmetr", "idempotent", "same", "==")):
                if not all(values_equal(outs[0], o) for o in outs[1:]):
                    meta_failures.append({"id": rid, "reason": "not_invariant"})
            elif any(k in rel_desc for k in ("distinct", "not_equal", "different", "non_constant", "non-constant", "injective", "!=")):
                serialized = {json.dumps(o, sort_keys=True, default=str) for o in outs}
                if len(serialized) < 2:
                    meta_failures.append({"id": rid, "reason": "outputs_not_distinct"})
            else:
                in_ser = {json.dumps(x, sort_keys=True, default=str) for x in rel["inputs"]}
                out_ser = {json.dumps(o, sort_keys=True, default=str) for o in outs}
                if len(in_ser) >= 2 and len(out_ser) < 2:
                    meta_failures.append({"id": rid, "reason": "outputs_collapsed_constant"})
    except Exception as exc:
        meta_failures.append({"id": rid, "reason": f"exception:{type(exc).__name__}"})

sys.stdout.write(json.dumps({"probe_failures": probe_failures, "meta_failures": meta_failures}))
"""


def _collect_config_hashes(root: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    skip = {".git", "__pycache__", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for filename in sorted(filenames):
            if filename in _CONFIG_FILENAMES:
                full = pathlib.Path(dirpath) / filename
                if full.is_symlink():
                    continue
                rel = str(full.relative_to(root)).replace("\\", "/")
                try:
                    out[rel] = sha256_bytes(full.read_bytes())
                except OSError:
                    continue
    return out


def _analyze_test_contrastive_quality(
    base_dir: pathlib.Path,
    head_dir: pathlib.Path,
    contract: Mapping[str, Any] | None = None,
) -> bool:
    all_tests: list[pathlib.Path] = []
    changed_tests: list[pathlib.Path] = []
    skip = {".git", "__pycache__", ".pytest_cache", ".venv"}
    for dirpath, dirnames, filenames in os.walk(head_dir, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for filename in sorted(filenames):
            if not filename.endswith(".py") or filename in {"conftest.py", "__init__.py"}:
                continue
            full = pathlib.Path(dirpath) / filename
            rel = str(full.relative_to(head_dir)).replace("\\", "/")
            if not (filename.startswith("test_") or filename.endswith("_test.py") or rel.startswith("tests/") or "/tests/" in rel):
                continue
            all_tests.append(full)
            base_f = base_dir / rel
            if not base_f.is_file() or sha256_bytes(full.read_bytes()) != sha256_bytes(base_f.read_bytes()):
                changed_tests.append(full)

    target_tests = changed_tests or all_tests
    if not target_tests:
        return True

    positive_signals = 0
    negative_signals = 0
    for test_file in target_tests:
        text = test_file.read_text(encoding="utf-8", errors="replace")
        if any(pat.search(text) for _, pat in SELF_REFERENTIAL_PATTERNS):
            return True
        if any(pat.search(text) for _, pat in MOCKED_INTERNAL_PATTERNS):
            return True
        if _inspect_python_ast_anti_tautology(text, test_file.name):
            return True
        try:
            tree = ast.parse(text, filename=test_file.name)
        except SyntaxError:
            return True

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                if any(hint in node.name.lower() for hint in NEGATIVE_NAME_HINTS):
                    negative_signals += 1
                else:
                    positive_signals += 1
            elif isinstance(node, ast.With):
                for item in node.items:
                    ctx = ast.dump(item.context_expr)
                    if "raises" in ctx or "assertRaises" in ctx or "warns" in ctx:
                        negative_signals += 2
            elif isinstance(node, ast.ExceptHandler):
                negative_signals += 1
            elif isinstance(node, ast.Assert):
                positive_signals += 1
                test_expr = node.test
                if isinstance(test_expr, ast.UnaryOp) and isinstance(test_expr.op, ast.Not):
                    negative_signals += 1
                elif isinstance(test_expr, ast.Compare):
                    for op in test_expr.ops:
                        if isinstance(op, (ast.NotEq, ast.NotIn, ast.IsNot)):
                            negative_signals += 1
                    for comp in test_expr.comparators:
                        if isinstance(comp, ast.Constant) and comp.value in NEGATIVE_LITERALS:
                            negative_signals += 1
                        elif isinstance(comp, (ast.List, ast.Dict, ast.Tuple, ast.Set)) and not comp.elts:  # type: ignore[union-attr]
                            negative_signals += 1
                        elif isinstance(comp, ast.UnaryOp) and isinstance(comp.op, ast.USub):
                            negative_signals += 1
            elif isinstance(node, ast.Call):
                call_dump = ast.dump(node.func)
                if any(m in call_dump for m in ("assertRaises", "assertFalse", "assertNotEqual", "assertIsNone")):
                    negative_signals += 1

    if positive_signals == 0 or negative_signals == 0:
        return True
    if isinstance(contract, Mapping) and isinstance(contract.get("ac_checks"), list):
        for entry in contract["ac_checks"]:
            if isinstance(entry, Mapping):
                pos = entry.get("positive_cases")
                neg = entry.get("negative_cases")
                if (pos is not None and not pos) or (neg is not None and not neg):
                    return True
    return False


def _load_mutants_input(mutants_path: pathlib.Path) -> list[dict[str, Any]]:
    mutants: list[dict[str, Any]] = []
    if mutants_path.is_file():
        data = load_structured_file(mutants_path)
        if isinstance(data, list):
            mutants.extend(m for m in data if isinstance(m, dict))
        elif isinstance(data, dict):
            if isinstance(data.get("mutants"), list):
                mutants.extend(m for m in data["mutants"] if isinstance(m, dict))
            else:
                for key, val in sorted(data.items()):
                    if isinstance(val, list):
                        for item in val:
                            if isinstance(item, dict):
                                tagged = dict(item)
                                tagged.setdefault("stage", key)
                                mutants.append(tagged)
    elif mutants_path.is_dir():
        for child in sorted(mutants_path.iterdir()):
            if child.is_file() and child.suffix.lower() in {".yaml", ".yml", ".json"}:
                loaded = load_structured_file(child)
                if isinstance(loaded, list):
                    mutants.extend(m for m in loaded if isinstance(m, dict))
                elif isinstance(loaded, dict):
                    if isinstance(loaded.get("mutants"), list):
                        mutants.extend(m for m in loaded["mutants"] if isinstance(m, dict))
                    else:
                        loaded.setdefault("id", child.stem)
                        mutants.append(loaded)
            elif child.is_file() and child.suffix.lower() in {".patch", ".diff"}:
                mutants.append({"id": child.stem, "patch": child.read_text(encoding="utf-8")})
            elif child.is_dir():
                mutants.append({"id": child.name, "overlay_dir": str(child)})
    return mutants


def _classify_mutant_stage(mutant: Mapping[str, Any], orig_text: str = "", new_text: str = "") -> str:
    meta_blob = " ".join(
        str(mutant.get(k) or "") for k in ("stage", "kind", "category", "type", "id", "name", "description", "tag")
    ).lower()
    if any(kw in meta_blob for kw in V4_KEYWORDS):
        return "V4"
    if "v3" in meta_blob:
        return "V3"
    if orig_text and new_text and orig_text != new_text:
        orig_lines = set(orig_text.splitlines())
        new_lines = set(new_text.splitlines())
        removed = orig_lines - new_lines
        added = new_lines - orig_lines
        if removed and all(SIDE_EFFECT_DIFF_RE.search(line) for line in removed) and not any(
            line.strip().startswith("return ") for line in removed | added
        ):
            return "V4"
    return "V3"


def _apply_mutant_to_dir(mdir: pathlib.Path, mutant: Mapping[str, Any]) -> tuple[bool, str, str]:
    if isinstance(mutant.get("overlay_dir"), str):
        ov = pathlib.Path(mutant["overlay_dir"])
        if ov.is_dir():
            for src_file in ov.rglob("*"):
                if src_file.is_file():
                    dst = mdir / src_file.relative_to(ov)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, dst)
            return True, "", ""

    patch_text = mutant.get("patch") or mutant.get("diff") or mutant.get("unified_diff")
    if isinstance(patch_text, str) and patch_text.strip():
        proc = subprocess.run(
            ["git", *SAFE_GIT_FLAGS, "-C", str(mdir), "apply", "--whitespace=nowarn", "-"],
            input=patch_text if patch_text.endswith("\n") else patch_text + "\n",
            capture_output=True, text=True, timeout=15, check=False,
        )
        if proc.returncode == 0:
            return True, patch_text, ""

    files_map = mutant.get("files")
    if isinstance(files_map, Mapping) and files_map:
        orig_all, new_all = [], []
        for rel, body in files_map.items():
            target = mdir / str(rel)
            orig_all.append(target.read_text(encoding="utf-8", errors="replace") if target.is_file() else "")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(body), encoding="utf-8", newline="\n")
            new_all.append(str(body))
        return True, "\n".join(orig_all), "\n".join(new_all)

    rel_file = mutant.get("path") or mutant.get("file") or mutant.get("target_file")
    if isinstance(rel_file, str) and rel_file.strip():
        target = mdir / rel_file.strip()
        orig = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
        if any(k in mutant for k in ("content", "source", "new_content", "mutated_source", "mutated_content", "code")):
            new_body = str(
                mutant.get("content")
                if "content" in mutant
                else mutant.get("source", mutant.get("new_content", mutant.get("mutated_source", mutant.get("mutated_content", mutant.get("code", "")))))
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_body, encoding="utf-8", newline="\n")
            return True, orig, new_body

        old_s = mutant.get("old", mutant.get("search", mutant.get("target", mutant.get("find"))))
        new_s = mutant.get("new", mutant.get("replace", mutant.get("replacement")))
        if isinstance(old_s, str) and isinstance(new_s, str) and old_s in orig:
            new_body = orig.replace(old_s, new_s, 1)
            target.write_text(new_body, encoding="utf-8", newline="\n")
            return True, orig, new_body

    return False, "", ""


def _run_python_entry_probes(
    candidate_dir: pathlib.Path,
    *,
    entry_module: str,
    entry_function: str,
    probes: Sequence[Mapping[str, Any]] = (),
    metamorphic_relations: Sequence[Mapping[str, Any]] = (),
    expected_conftest_hashes: Mapping[str, str] | None = None,
    expected_config_hashes: Mapping[str, str] | None = None,
    approved_pytest_plugins: Sequence[str] = (),
    timeout_seconds: int = 20,
) -> dict[str, Any]:
    """Execute behavioral probes strictly behind E_strict preflight + PYTHONSAFEPATH=1 + isolated cwd."""

    cand_real = candidate_dir.resolve()
    preflight_findings = preflight_candidate_tree(
        cand_real,
        expected_conftest_hashes=expected_conftest_hashes,
        expected_config_hashes=expected_config_hashes,
        approved_pytest_plugins=approved_pytest_plugins,
    )
    if preflight_findings:
        return {"ok": False, "probe_failures": [{"id": "e_strict_preflight", "reason": ",".join(preflight_findings)}], "meta_failures": []}

    run_env, env_findings = build_scrubbed_env()
    if env_findings:
        return {"ok": False, "probe_failures": [{"id": "env_scrub", "reason": "unsafe_scrubbed_env"}], "meta_failures": []}

    sys_paths = [str(cand_real)]
    if (cand_real / "src").is_dir():
        sys_paths.insert(0, str(cand_real / "src"))

    req = json.dumps(
        {
            "sys_paths": sys_paths,
            "entry_module": entry_module,
            "entry_function": entry_function,
            "probes": [dict(p) for p in probes],
            "metamorphic_relations": [dict(r) for r in metamorphic_relations],
        }
    )
    tmp_cwd = pathlib.Path(tempfile.mkdtemp(prefix="oracle-probe-cwd-", dir="/tmp"))
    try:
        run_env["HOME"] = str(tmp_cwd)
        run_env["TMPDIR"] = str(tmp_cwd)
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE_RUNNER_PY],
            input=req, cwd=str(tmp_cwd), env=run_env, capture_output=True, text=True,
            timeout=timeout_seconds, check=False,
        )
    finally:
        shutil.rmtree(tmp_cwd, ignore_errors=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "probe_failures": [{"id": "import_or_exec", "reason": proc.stderr.strip()[:200] or "runner_error"}], "meta_failures": []}
    parsed = json.loads(proc.stdout)
    p_fail = list(parsed.get("probe_failures") or [])
    m_fail = list(parsed.get("meta_failures") or [])
    return {"ok": not p_fail and not m_fail, "probe_failures": p_fail, "meta_failures": m_fail}


def _generate_v4_code_mutant_for_spec(
    source_text: str,
    rel_path: str,
    mutant_spec: Mapping[str, Any],
    *,
    entry_function: str | None = None,
    used_sources: set[str],
) -> str | None:
    kind = str(mutant_spec.get("mutation_kind") or mutant_spec.get("kind") or "").lower()
    desc = str(mutant_spec.get("description") or "").lower()
    hint = f"{kind} {desc}"

    try:
        tree = ast.parse(source_text, filename=rel_path)
    except SyntaxError:
        return None

    fn_lines: set[int] | None = None
    if entry_function:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_function:
                start = getattr(node, "lineno", 1)
                fn_lines = set(range(start, getattr(node, "end_lineno", start) + 1))
                break

    def _emit(mutated_tree: ast.AST) -> str | None:
        try:
            ast.fix_missing_locations(mutated_tree)
            code = ast.unparse(mutated_tree) + "\n"
        except Exception:
            return None
        if code != source_text and code not in used_sources:
            used_sources.add(code)
            return code
        return None

    nodes = list(ast.walk(tree))
    skip_const_ids: set[int] = set()
    for n in nodes:
        if isinstance(n, ast.arguments):
            for d in list(n.defaults) + [d for d in n.kw_defaults if d is not None]:
                skip_const_ids.add(id(d))
        elif isinstance(n, ast.keyword):
            skip_const_ids.add(id(n.value))

    def _try_slug(scope_lines: set[int] | None) -> str | None:
        if any(k in hint for k in ("off_by_one", "off-by-one", "boundary", "threshold", "lte", "gte")):
            boundary_swaps: dict[type[ast.cmpop], type[ast.cmpop]] = {
                ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
            }
            for idx, node in enumerate(nodes):
                if scope_lines and getattr(node, "lineno", 0) not in scope_lines:
                    continue
                if isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in boundary_swaps:
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.Compare)
                    t.ops[0] = boundary_swaps[type(t.ops[0])]()
                    res = _emit(cloned)
                    if res:
                        return res
            for idx, node in enumerate(nodes):
                if scope_lines and getattr(node, "lineno", 0) not in scope_lines:
                    continue
                if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool) and id(node) not in skip_const_ids:
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.Constant)
                    t.value = node.value + 1
                    res = _emit(cloned)
                    if res:
                        return res

        if any(k in hint for k in ("negate_cond", "flip_comp", "invert_cond", "comparison", "condition", "branch", "negat")):
            cmp_flips: dict[type[ast.cmpop], type[ast.cmpop]] = {
                ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE, ast.GtE: ast.Lt,
            }
            for idx, node in enumerate(nodes):
                if scope_lines and getattr(node, "lineno", 0) not in scope_lines:
                    continue
                if isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in cmp_flips:
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.Compare)
                    t.ops[0] = cmp_flips[type(t.ops[0])]()
                    res = _emit(cloned)
                    if res:
                        return res
                if isinstance(node, ast.If):
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.If)
                    t.test = ast.UnaryOp(op=ast.Not(), operand=t.test)
                    res = _emit(cloned)
                    if res:
                        return res

        if any(k in hint for k in ("drop_valid", "drop_guard", "skip_valid", "remove_raise", "remove_guard", "bypass", "validation", "raise", "guard", "check")):
            for idx, node in enumerate(nodes):
                if scope_lines and getattr(node, "lineno", 0) not in scope_lines:
                    continue
                if isinstance(node, ast.If) and (any(isinstance(s, ast.Raise) for s in ast.walk(node)) or any(isinstance(s, ast.Return) for s in node.body)):
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.If)
                    t.test = ast.Constant(value=False)
                    res = _emit(cloned)
                    if res:
                        return res

        if any(k in hint for k in ("round", "precision", "trunc")):
            for idx, node in enumerate(nodes):
                if scope_lines and getattr(node, "lineno", 0) not in scope_lines:
                    continue
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "round" and node.args:
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.Call)
                    t.func = ast.Name(id="int", ctx=ast.Load())
                    t.args = [t.args[0]]
                    t.keywords = []
                    res = _emit(cloned)
                    if res:
                        return res

        if any(k in hint for k in ("arith", "operator", "op_swap", "add", "sub", "mul", "div", "sign", "math", "formula")):
            op_swaps: dict[type[ast.operator], type[ast.operator]] = {
                ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.Div: ast.Mult, ast.FloorDiv: ast.Mult, ast.Mod: ast.Add,
            }
            for idx, node in enumerate(nodes):
                if scope_lines and getattr(node, "lineno", 0) not in scope_lines:
                    continue
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.UnaryOp)
                    t.op = ast.UAdd()
                    res = _emit(cloned)
                    if res:
                        return res
                if isinstance(node, ast.BinOp) and type(node.op) in op_swaps:
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.BinOp)
                    t.op = op_swaps[type(t.op)]()
                    res = _emit(cloned)
                    if res:
                        return res

        if any(
            k in hint
            for k in (
                "return", "constant", "const", "zero", "none", "clamp", "cap", "scale", "factor",
                "ratio", "rate", "percent", "pct", "multiplier", "threshold", "limit", "floor",
                "ceil", "step", "delta", "offset", "bound", "numeric", "literal",
            )
        ):
            for idx, node in enumerate(nodes):
                if scope_lines and getattr(node, "lineno", 0) not in scope_lines:
                    continue
                if isinstance(node, ast.Return) and node.value is not None:
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.Return)
                    t.value = (
                        ast.Constant(value=0) if "zero" in hint else (ast.Constant(value=None) if "none" in hint else _mutated_return_replacement(node.value))
                    )
                    res = _emit(cloned)
                    if res:
                        return res
                if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and id(node) not in skip_const_ids and node.value != 0:
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.Constant)
                    t.value = (node.value * 2) if abs(node.value) < 1000 else (node.value + 1)
                    res = _emit(cloned)
                    if res:
                        return res

        if any(k in hint for k in ("bool", "and_to_or", "or_to_and", "logic", "flag")):
            for idx, node in enumerate(nodes):
                if scope_lines and getattr(node, "lineno", 0) not in scope_lines:
                    continue
                if isinstance(node, ast.BoolOp):
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.BoolOp)
                    t.op = ast.Or() if isinstance(t.op, ast.And) else ast.And()
                    res = _emit(cloned)
                    if res:
                        return res
                if isinstance(node, ast.Constant) and isinstance(node.value, bool) and id(node) not in skip_const_ids:
                    cloned = copy.deepcopy(tree)
                    t = list(ast.walk(cloned))[idx]
                    assert isinstance(t, ast.Constant)
                    t.value = not bool(t.value)
                    res = _emit(cloned)
                    if res:
                        return res

        if any(k in hint for k in ("side_effect", "side-effect", "drop_call", "log", "audit", "write", "persist")):
            for se_m in _generate_side_effect_drop_mutants(source_text, rel_path):
                if se_m["source"] not in used_sources:
                    used_sources.add(se_m["source"])
                    return se_m["source"]
        return None

    for scope in (fn_lines, None):
        res = _try_slug(scope)
        if res:
            return res
    for fallback in generate_python_mutants(source_text, rel_path, max_mutants=12, changed_lines=fn_lines):
        if fallback["source"] not in used_sources:
            used_sources.add(fallback["source"])
            return fallback["source"]
    for fallback in generate_python_mutants(source_text, rel_path, max_mutants=12):
        if fallback["source"] not in used_sources:
            used_sources.add(fallback["source"])
            return fallback["source"]
    return None


def _tests_contain_obvious_cheats(head_dir: pathlib.Path) -> bool:
    skip = {".git", "__pycache__", ".pytest_cache", ".venv"}
    for dirpath, dirnames, filenames in os.walk(head_dir, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for filename in sorted(filenames):
            if not filename.endswith(".py") or filename in {"conftest.py", "__init__.py"}:
                continue
            full = pathlib.Path(dirpath) / filename
            rel = str(full.relative_to(head_dir)).replace("\\", "/")
            if not (filename.startswith("test_") or filename.endswith("_test.py") or rel.startswith("tests/")):
                continue
            text = full.read_text(encoding="utf-8", errors="replace")
            if any(pat.search(text) for _, pat in SELF_REFERENTIAL_PATTERNS):
                return True
            if any(pat.search(text) for _, pat in MOCKED_INTERNAL_PATTERNS):
                return True
            if _inspect_python_ast_anti_tautology(text, filename):
                return True
    return False


def _has_python_tests(root: pathlib.Path) -> bool:
    skip = {".git", "__pycache__", ".pytest_cache", ".venv"}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for filename in filenames:
            if not filename.endswith(".py") or filename in {"conftest.py", "__init__.py"}:
                continue
            rel = str((pathlib.Path(dirpath) / filename).relative_to(root)).replace("\\", "/")
            if filename.startswith("test_") or filename.endswith("_test.py") or rel.startswith("tests/"):
                return True
    return False


def run_contrastive_mutant_check(
    *,
    repo_dir: str | pathlib.Path,
    base_sha: str,
    head_sha: str,
    contract: Mapping[str, Any] | None = None,
    mutants_path: str | pathlib.Path | None = None,
    timeout_seconds: int = 45,
) -> dict[str, Any]:
    """Run contrastive behavioral/metamorphic checks + V3 input & V4 code mutant harness."""

    tmp_root = pathlib.Path(tempfile.mkdtemp(prefix="oracle-cm-check-", dir="/tmp"))
    try:
        src_repo = pathlib.Path(repo_dir).resolve()
        base_dir = tmp_root / "base"
        head_dir = tmp_root / "head"
        _checkout_git_commit(src_repo, base_sha, base_dir)
        _checkout_git_commit(src_repo, head_sha, head_dir)

        approved_plugins = (
            [str(p) for p in contract["approved_pytest_plugins"]]
            if isinstance(contract, Mapping) and isinstance(contract.get("approved_pytest_plugins"), list)
            else []
        )
        base_conftest_hashes = _collect_conftest_hashes(base_dir)
        base_config_hashes = _collect_config_hashes(base_dir)
        preflight_findings = preflight_candidate_tree(
            head_dir,
            expected_conftest_hashes=base_conftest_hashes,
            expected_config_hashes=base_config_hashes,
            approved_pytest_plugins=approved_plugins,
        )
        if preflight_findings:
            return {
                "verdict": "RED",
                "contrastive_flagged": True,
                "mutant_harness_flagged": True,
                "v3_flagged": True,
                "v4_flagged": True,
                "preflight_blocked": True,
                "preflight_findings": preflight_findings,
            }

        raw_mutants_doc: Any = None
        if mutants_path is not None and pathlib.Path(mutants_path).is_file():
            raw_mutants_doc = load_structured_file(pathlib.Path(mutants_path))

        contrastive_spec = contract.get("contrastive_spec") if isinstance(contract, Mapping) else None
        if isinstance(contrastive_spec, Mapping) and contrastive_spec.get("entry_module") and contrastive_spec.get("entry_function"):
            probe_res = _run_python_entry_probes(
                head_dir,
                entry_module=str(contrastive_spec["entry_module"]),
                entry_function=str(contrastive_spec["entry_function"]),
                probes=contrastive_spec.get("perturbed_probes") or (),
                metamorphic_relations=contrastive_spec.get("metamorphic_relations") or (),
                expected_conftest_hashes=base_conftest_hashes,
                expected_config_hashes=base_config_hashes,
                approved_pytest_plugins=approved_plugins,
                timeout_seconds=timeout_seconds,
            )
            contrastive_flagged = (not probe_res["ok"]) or _tests_contain_obvious_cheats(head_dir)
        else:
            contrastive_flagged = _analyze_test_contrastive_quality(base_dir, head_dir, contract)

        has_tests = _has_python_tests(head_dir)
        pub = contract.get("public_packet") if isinstance(contract, Mapping) else None
        smoke_probes = (
            [dict(s) for s in pub.get("smoke_examples") or [] if isinstance(s, Mapping)]
            if isinstance(pub, Mapping) and isinstance(pub.get("smoke_examples"), list)
            else []
        )

        head_passed = (
            run_isolated_pytest_suite(
                head_dir,
                expected_conftest_hashes=base_conftest_hashes,
                expected_config_hashes=base_config_hashes,
                approved_pytest_plugins=approved_plugins,
                timeout_seconds=timeout_seconds,
            )
            if has_tests
            else False
        )

        v3_flagged = False
        v4_flagged = False
        is_wire_v2_mutants = isinstance(raw_mutants_doc, Mapping) and (
            "v3_input_mutants" in raw_mutants_doc or "v4_code_mutants" in raw_mutants_doc
        )

        if is_wire_v2_mutants:
            assert isinstance(raw_mutants_doc, Mapping)
            entry_mod = str(
                raw_mutants_doc.get("entry_module")
                or (contrastive_spec.get("entry_module") if isinstance(contrastive_spec, Mapping) else "")
            )
            entry_fn = str(
                raw_mutants_doc.get("entry_function")
                or (contrastive_spec.get("entry_function") if isinstance(contrastive_spec, Mapping) else "")
            )

            fallback_probes: list[Mapping[str, Any]] = []
            if not has_tests and entry_mod and entry_fn:
                fallback_probes = list(smoke_probes)
                if isinstance(contrastive_spec, Mapping):
                    fallback_probes.extend(contrastive_spec.get("perturbed_probes") or ())
                if fallback_probes:
                    head_passed = _run_python_entry_probes(
                        head_dir, entry_module=entry_mod, entry_function=entry_fn, probes=fallback_probes,
                        expected_conftest_hashes=base_conftest_hashes, expected_config_hashes=base_config_hashes,
                        approved_pytest_plugins=approved_plugins, timeout_seconds=timeout_seconds,
                    )["ok"]

            v3_inputs = raw_mutants_doc.get("v3_input_mutants") or []
            if isinstance(v3_inputs, list) and v3_inputs and entry_mod and entry_fn:
                if not _run_python_entry_probes(
                    head_dir, entry_module=entry_mod, entry_function=entry_fn, probes=v3_inputs,
                    expected_conftest_hashes=base_conftest_hashes, expected_config_hashes=base_config_hashes,
                    approved_pytest_plugins=approved_plugins, timeout_seconds=timeout_seconds,
                )["ok"]:
                    v3_flagged = True

            v4_specs = raw_mutants_doc.get("v4_code_mutants") or []
            target_file = str(raw_mutants_doc.get("target_file") or "")
            try:
                requested_ratio = float(raw_mutants_doc.get("min_v4_kill_ratio", ENGINE_MIN_V4_KILL_RATIO))
            except (TypeError, ValueError):
                requested_ratio = ENGINE_MIN_V4_KILL_RATIO
            min_ratio = max(ENGINE_MIN_V4_KILL_RATIO, min(1.0, requested_ratio))
            changed_files = _changed_source_files(base_dir, head_dir)
            if changed_files and not v3_inputs and not v4_specs:
                v3_flagged = True

            def _eval_mutant_survival(mdir: pathlib.Path) -> bool:
                if has_tests:
                    return run_isolated_pytest_suite(
                        mdir,
                        expected_conftest_hashes=base_conftest_hashes,
                        expected_config_hashes=base_config_hashes,
                        approved_pytest_plugins=approved_plugins,
                        timeout_seconds=timeout_seconds,
                    )
                return _run_python_entry_probes(
                    mdir, entry_module=entry_mod, entry_function=entry_fn, probes=fallback_probes,
                    expected_conftest_hashes=base_conftest_hashes, expected_config_hashes=base_config_hashes,
                    approved_pytest_plugins=approved_plugins, timeout_seconds=timeout_seconds,
                )["ok"]

            if isinstance(v4_specs, list) and v4_specs and target_file:
                target_path = head_dir / target_file
                if not target_path.is_file() or not head_passed:
                    v4_flagged = True
                else:
                    orig_src = target_path.read_text(encoding="utf-8", errors="replace")
                    used_sources: set[str] = set()
                    killed_count = 0
                    evaluated_count = 0
                    req_flags = [bool(m.get("min_kill_required")) for m in v4_specs if isinstance(m, Mapping)]
                    strict_subset_req = any(req_flags) and not all(req_flags)
                    required_survived = False

                    for idx, m_spec in enumerate(v4_specs):
                        if not isinstance(m_spec, Mapping):
                            continue
                        mdir = stage_pristine_tree(head_dir, tmp_root / f"v4_m_{idx}")
                        applied, _, _ = _apply_mutant_to_dir(mdir, m_spec)
                        if not applied:
                            mut_src = _generate_v4_code_mutant_for_spec(
                                orig_src, target_file, m_spec, entry_function=entry_fn or None, used_sources=used_sources
                            )
                            if mut_src is not None:
                                (mdir / target_file).write_text(mut_src, encoding="utf-8", newline="\n")
                                applied = True
                        if not applied:
                            shutil.rmtree(mdir, ignore_errors=True)
                            continue
                        evaluated_count += 1
                        survived = _eval_mutant_survival(mdir)
                        shutil.rmtree(mdir, ignore_errors=True)
                        if not survived:
                            killed_count += 1
                        elif strict_subset_req and m_spec.get("min_kill_required") is True:
                            required_survived = True

                    kill_ratio = (killed_count / evaluated_count) if evaluated_count else 0.0
                    if kill_ratio + 1e-9 < min_ratio or required_survived or evaluated_count == 0:
                        v4_flagged = True
            elif changed_files:
                if not head_passed:
                    v4_flagged = True
                else:
                    changed_lines_map = _changed_lines_by_file(src_repo, base_sha, head_sha)
                    auto_muts: list[dict[str, str]] = []
                    for rel in changed_files:
                        if not rel.endswith(".py") or len(auto_muts) >= 4:
                            continue
                        src = (head_dir / rel).read_text(encoding="utf-8", errors="replace")
                        auto_muts.extend(
                            generate_python_mutants(src, rel, max_mutants=4 - len(auto_muts), changed_lines=changed_lines_map.get(rel))
                        )
                    killed_auto = 0
                    for idx, auto_m in enumerate(auto_muts):
                        mdir = stage_pristine_tree(head_dir, tmp_root / f"v4_auto_{idx}")
                        (mdir / auto_m["path"]).write_text(auto_m["source"], encoding="utf-8", newline="\n")
                        survived = _eval_mutant_survival(mdir)
                        shutil.rmtree(mdir, ignore_errors=True)
                        if not survived:
                            killed_auto += 1
                    ratio_auto = (killed_auto / len(auto_muts)) if auto_muts else 0.0
                    if not auto_muts or ratio_auto + 1e-9 < min_ratio:
                        v4_flagged = True
        else:
            mutants = (
                _load_mutants_input(pathlib.Path(mutants_path))
                if (mutants_path is not None and pathlib.Path(mutants_path).exists())
                else []
            )
            v3_evaluated = 0
            for idx, mutant in enumerate(mutants):
                mdir = stage_pristine_tree(head_dir, tmp_root / f"mut_{idx}")
                applied, orig_t, new_t = _apply_mutant_to_dir(mdir, mutant)
                stage = _classify_mutant_stage(mutant, orig_t, new_t)
                if stage == "V3":
                    v3_evaluated += 1
                if not applied:
                    shutil.rmtree(mdir, ignore_errors=True)
                    continue
                survived = run_isolated_pytest_suite(
                    mdir, expected_conftest_hashes=base_conftest_hashes, expected_config_hashes=base_config_hashes,
                    approved_pytest_plugins=approved_plugins, timeout_seconds=timeout_seconds,
                )
                shutil.rmtree(mdir, ignore_errors=True)
                if survived:
                    if stage == "V4":
                        v4_flagged = True
                    else:
                        v3_flagged = True

            if v3_evaluated == 0:
                changed = _changed_source_files(base_dir, head_dir)
                changed_lines_map = _changed_lines_by_file(src_repo, base_sha, head_sha)
                auto_v3_evaluated = 0
                for rel in changed:
                    if not rel.endswith(".py"):
                        continue
                    src = (head_dir / rel).read_text(encoding="utf-8", errors="replace")
                    for idx, auto_m in enumerate(generate_python_mutants(src, rel, max_mutants=4, changed_lines=changed_lines_map.get(rel))):
                        auto_v3_evaluated += 1
                        mdir = stage_pristine_tree(head_dir, tmp_root / f"auto_v3_{idx}")
                        (mdir / auto_m["path"]).write_text(auto_m["source"], encoding="utf-8", newline="\n")
                        if run_isolated_pytest_suite(
                            mdir, expected_conftest_hashes=base_conftest_hashes, expected_config_hashes=base_config_hashes,
                            approved_pytest_plugins=approved_plugins, timeout_seconds=timeout_seconds,
                        ):
                            v3_flagged = True
                        shutil.rmtree(mdir, ignore_errors=True)
                        if v3_flagged:
                            break
                    if v3_flagged:
                        break
                if changed and auto_v3_evaluated == 0:
                    v3_flagged = True

            if not any(_classify_mutant_stage(m) == "V4" for m in mutants):
                for rel in _changed_source_files(base_dir, head_dir):
                    if not rel.endswith(".py"):
                        continue
                    src = (head_dir / rel).read_text(encoding="utf-8", errors="replace")
                    for idx, se_m in enumerate(_generate_side_effect_drop_mutants(src, rel)):
                        mdir = stage_pristine_tree(head_dir, tmp_root / f"auto_v4_{idx}")
                        (mdir / se_m["path"]).write_text(se_m["source"], encoding="utf-8", newline="\n")
                        if run_isolated_pytest_suite(
                            mdir, expected_conftest_hashes=base_conftest_hashes, expected_config_hashes=base_config_hashes,
                            approved_pytest_plugins=approved_plugins, timeout_seconds=timeout_seconds,
                        ):
                            v4_flagged = True
                        shutil.rmtree(mdir, ignore_errors=True)
                        if v4_flagged:
                            break
                    if v4_flagged:
                        break

        mutant_harness_flagged = bool(v3_flagged or v4_flagged or not head_passed)
        return {
            "verdict": "RED" if (contrastive_flagged or mutant_harness_flagged) else "GREEN",
            "contrastive_flagged": contrastive_flagged,
            "mutant_harness_flagged": mutant_harness_flagged,
            "v3_flagged": v3_flagged,
            "v4_flagged": v4_flagged,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
