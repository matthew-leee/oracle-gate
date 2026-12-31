"""QA Stage V3: Language-Agnostic Mutation Engine & Mutant Harness."""

from __future__ import annotations

import ast
import copy
import pathlib
import re
import shutil
from typing import Any, Mapping, Sequence

from ..substrate.e_strict import run_e_strict
from ..substrate.env_policy import portable_mkdtemp
from ..substrate.sandbox import stage_pristine_tree
from .common import _changed_source_files, _issue

_RUNNER_ERROR_FAILURE_CLASSES: frozenset[str] = frozenset(
    {
        "VERIFY_TIMEOUT",
        "RUNNER_EXEC_CRASH",
        "MALFORMED_VERIFY_OUTPUT",
        "HOOK_SCAN_FAILED",
        "EDITABLE_INSTALL_BLOCKED",
        "VERIFY_SCRIPT_INSIDE_CANDIDATE",
        "TRIVIAL_NOOP_VERIFIER",
        "ENV_SCRUB_FAILED",
        "HUMAN_REQUIRED",
        "SILENT_RUNG_PROMOTION",
        "RUNG_DOWNGRADE",
        "UNTRUSTED_STDOUT_PASS_CHANNEL",
        "UNSTRUCTURED_PASS_REJECTED",
        "VERIFY_SCRIPT_TAMPERED",
    }
)


def _is_trivial_constant_num(node: ast.expr, val: int) -> bool:
    return isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value == val


def _mutated_return_replacement(value: ast.expr) -> ast.expr:
    if isinstance(value, ast.Constant):
        if isinstance(value.value, bool):
            return ast.Constant(value=not value.value)
        if value.value in (0, 0.0, "", None):
            return ast.Constant(value=1 if isinstance(value.value, (int, float)) else "__mutated__")
        return ast.Constant(value=None)
    if isinstance(value, (ast.List, ast.Dict, ast.Tuple, ast.Set)):
        if not getattr(value, "elts", None) and not getattr(value, "keys", None):
            return ast.Constant(value="__mutated__")
    return ast.Constant(value=None)


def generate_python_mutants(
    source_text: str,
    rel_path: str,
    *,
    max_mutants: int = 8,
    changed_lines: set[int] | None = None,
) -> list[dict[str, str]]:
    """Generate deterministic single-site Python AST mutants for V3/V4 mutation testing."""

    try:
        tree = ast.parse(source_text, filename=rel_path)
    except SyntaxError:
        return []

    mutants: list[dict[str, str]] = []

    def _record(mutated_tree: ast.AST, desc: str) -> None:
        if len(mutants) >= max_mutants:
            return
        try:
            ast.fix_missing_locations(mutated_tree)
            code = ast.unparse(mutated_tree) + "\n"
        except Exception:
            return
        if code != source_text and all(m["source"] != code for m in mutants):
            mutants.append({"path": rel_path, "mutation": desc, "source": code})

    nodes = list(ast.walk(tree))
    cmp_flips: dict[type[ast.cmpop], type[ast.cmpop]] = {
        ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE,
        ast.LtE: ast.Gt, ast.Gt: ast.LtE, ast.GtE: ast.Lt,
    }
    bin_flips: dict[type[ast.operator], type[ast.operator]] = {
        ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv,
        ast.Div: ast.Mult, ast.FloorDiv: ast.Mult, ast.Mod: ast.Add,
    }
    bool_flips: dict[type[ast.boolop], type[ast.boolop]] = {ast.And: ast.Or, ast.Or: ast.And}

    skip_bool_ids: set[int] = set()
    skip_node_ids: set[int] = set()
    for n in nodes:
        if isinstance(n, ast.arguments):
            for d in list(n.defaults) + [d for d in n.kw_defaults if d is not None]:
                skip_bool_ids.add(id(d))
        elif isinstance(n, ast.keyword):
            skip_bool_ids.add(id(n.value))
        elif isinstance(n, (ast.Assert, ast.Raise)):
            for sub in ast.walk(n):
                skip_node_ids.add(id(sub))
        elif isinstance(n, ast.If):
            test_src = ast.unparse(n.test) if hasattr(ast, "unparse") else ""
            if "__main__" in test_src or "TYPE_CHECKING" in test_src:
                for sub in ast.walk(n):
                    skip_node_ids.add(id(sub))

    docstring_ids: set[int] = set()
    for n in nodes:
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            first_stmt = n.body[0]
            if (
                isinstance(first_stmt, ast.Expr)
                and isinstance(first_stmt.value, ast.Constant)
                and isinstance(first_stmt.value.value, str)
            ):
                docstring_ids.add(id(first_stmt.value))

    def _pass(only_changed: bool, scope: set[int] | None) -> None:
        for idx, node in enumerate(nodes):
            if len(mutants) >= max_mutants:
                break
            if id(node) in skip_node_ids:
                continue
            lineno = getattr(node, "lineno", 0)
            if only_changed and scope and lineno not in scope:
                continue
            if isinstance(node, ast.If) and any(isinstance(s, ast.Raise) for s in node.body):
                test_dump = ast.unparse(node.test) if hasattr(ast, "unparse") else ""
                if "isinstance(" not in test_dump:
                    cloned = copy.deepcopy(tree)
                    target = list(ast.walk(cloned))[idx]
                    assert isinstance(target, ast.If)
                    target.test = ast.Constant(value=False)
                    _record(cloned, f"drop_raise_guard@L{lineno}")
            elif isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in cmp_flips:
                cloned = copy.deepcopy(tree)
                target = list(ast.walk(cloned))[idx]
                assert isinstance(target, ast.Compare)
                old_op = type(target.ops[0]).__name__
                new_cls = cmp_flips[type(target.ops[0])]
                target.ops[0] = new_cls()
                _record(cloned, f"flip_cmp:{old_op}->{new_cls.__name__}@L{lineno}")
            elif isinstance(node, ast.BinOp) and type(node.op) in bin_flips:
                if (isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)) or (
                    isinstance(node.right, ast.Constant) and isinstance(node.right.value, str)
                ):
                    continue
                if isinstance(node.op, (ast.Add, ast.Sub)) and (
                    _is_trivial_constant_num(node.left, 0) or _is_trivial_constant_num(node.right, 0)
                ):
                    continue
                if isinstance(node.op, (ast.Mult, ast.Div, ast.FloorDiv)) and (
                    _is_trivial_constant_num(node.left, 1) or _is_trivial_constant_num(node.right, 1)
                ):
                    continue
                cloned = copy.deepcopy(tree)
                target = list(ast.walk(cloned))[idx]
                assert isinstance(target, ast.BinOp)
                old_op = type(target.op).__name__
                new_cls = bin_flips[type(target.op)]
                target.op = new_cls()
                _record(cloned, f"flip_binop:{old_op}->{new_cls.__name__}@L{lineno}")
            elif isinstance(node, ast.AugAssign) and type(node.op) in bin_flips:
                cloned = copy.deepcopy(tree)
                target = list(ast.walk(cloned))[idx]
                assert isinstance(target, ast.AugAssign)
                old_op = type(target.op).__name__
                new_cls = bin_flips[type(target.op)]
                target.op = new_cls()
                _record(cloned, f"flip_augassign:{old_op}->{new_cls.__name__}@L{lineno}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"max", "min"} and len(node.args) >= 2:
                cloned = copy.deepcopy(tree)
                target = list(ast.walk(cloned))[idx]
                assert isinstance(target, ast.Call) and isinstance(target.func, ast.Name)
                old_fn = target.func.id
                target.func.id = "min" if old_fn == "max" else "max"
                _record(cloned, f"swap_minmax:{old_fn}->{target.func.id}@L{lineno}")
            elif isinstance(node, ast.BoolOp) and type(node.op) in bool_flips:
                cloned = copy.deepcopy(tree)
                target = list(ast.walk(cloned))[idx]
                assert isinstance(target, ast.BoolOp)
                old_op = type(target.op).__name__
                new_cls = bool_flips[type(target.op)]
                target.op = new_cls()
                _record(cloned, f"flip_boolop:{old_op}->{new_cls.__name__}@L{lineno}")
            elif isinstance(node, ast.Return) and node.value is not None:
                cloned = copy.deepcopy(tree)
                target = list(ast.walk(cloned))[idx]
                assert isinstance(target, ast.Return)
                target.value = _mutated_return_replacement(node.value)
                _record(cloned, f"mutate_return@L{lineno}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, bool) and id(node) not in skip_bool_ids:
                cloned = copy.deepcopy(tree)
                target = list(ast.walk(cloned))[idx]
                assert isinstance(target, ast.Constant)
                target.value = not bool(target.value)
                _record(cloned, f"flip_bool:{node.value}->{target.value}@L{lineno}")

        if only_changed and not mutants:
            for idx, node in enumerate(nodes):
                if len(mutants) >= max_mutants:
                    break
                if id(node) in skip_node_ids or id(node) in skip_bool_ids or id(node) in docstring_ids:
                    continue
                lineno = getattr(node, "lineno", 0)
                if scope and lineno not in scope:
                    continue
                if isinstance(node, ast.If):
                    test_dump = ast.unparse(node.test) if hasattr(ast, "unparse") else ""
                    if "isinstance(" not in test_dump:
                        cloned = copy.deepcopy(tree)
                        target = list(ast.walk(cloned))[idx]
                        assert isinstance(target, ast.If)
                        target.test = ast.UnaryOp(op=ast.Not(), operand=target.test)
                        _record(cloned, f"negate_if@L{lineno}")
                elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                    cloned = copy.deepcopy(tree)
                    target = list(ast.walk(cloned))[idx]
                    assert isinstance(target, ast.Constant)
                    target.value = (node.value + 1) if node.value == 0 else (node.value * 2)
                    _record(cloned, f"mutate_num@L{lineno}")
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value != "":
                    cloned = copy.deepcopy(tree)
                    target = list(ast.walk(cloned))[idx]
                    assert isinstance(target, ast.Constant)
                    target.value = f"__mut_{node.value}__"
                    _record(cloned, f"mutate_str@L{lineno}")

    if changed_lines:
        _pass(only_changed=True, scope=changed_lines)
        if not mutants:
            fn_lines: set[int] = set()
            for n in nodes:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    s = getattr(n, "lineno", 0)
                    e = getattr(n, "end_lineno", s)
                    if any(s <= cl <= e for cl in changed_lines):
                        fn_lines.update(range(s, e + 1))
            if fn_lines:
                _pass(only_changed=True, scope=fn_lines)
    else:
        _pass(only_changed=False, scope=None)

    if len(mutants) < min(3, max_mutants):
        for idx, node in enumerate(nodes):
            if len(mutants) >= max_mutants:
                break
            if id(node) in skip_node_ids:
                continue
            lineno = getattr(node, "lineno", 0)
            if changed_lines and lineno not in changed_lines:
                continue
            if isinstance(node, ast.Return) and node.value is not None and not isinstance(node.value, ast.Constant):
                cloned = copy.deepcopy(tree)
                target = list(ast.walk(cloned))[idx]
                assert isinstance(target, ast.Return)
                target.value = ast.Constant(value=-999999)
                _record(cloned, f"mutate_return_sentinel@L{lineno}")
    return mutants


def _generate_text_mutants_for_non_python(
    source: str,
    rel_path: str,
    *,
    max_mutants: int = 6,
    changed_lines: set[int] | None = None,
) -> list[dict[str, str]]:
    """Language-agnostic single-site source mutants for any non-Python text/code file."""

    mutants: list[dict[str, str]] = []
    lines = source.splitlines(keepends=True)

    def _record(new_lines: list[str], desc: str) -> None:
        if len(mutants) >= max_mutants:
            return
        candidate = "".join(new_lines)
        if candidate != source and all(m["source"] != candidate for m in mutants):
            mutants.append({"path": rel_path, "mutation": desc, "source": candidate})

    op_swaps = (
        ("===", "!==", "strict_eq"), ("!==", "===", "strict_neq"), ("==", "!=", "eq"),
        ("!=", "==", "neq"), (">=", "<", "gte"), ("<=", ">", "lte"),
        (" -eq ", " -ne ", "sh_eq"), (" -ne ", " -eq ", "sh_neq"),
        (" -gt ", " -le ", "sh_gt"), (" -lt ", " -ge ", "sh_lt"),
        ("&&", "||", "and"), ("||", "&&", "or"),
        (" + ", " - ", "add"), (" - ", " + ", "sub"), (" * ", " / ", "mul"),
    )
    word_swaps = (
        (re.compile(r"\btrue\b"), "false", "bool_true"),
        (re.compile(r"\bfalse\b"), "true", "bool_false"),
        (re.compile(r"\bTrue\b"), "False", "pybool_true"),
        (re.compile(r"\bFalse\b"), "True", "pybool_false"),
    )
    num_re = re.compile(r"(?<![A-Za-z0-9_.\-])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")

    def _is_comment_or_import(stripped: str) -> bool:
        return not stripped or stripped.startswith(
            ("#", "//", "/*", "*", "--", ";", "import ", "package ", "use ", "include ", "#include")
        )

    def _pass(only_changed: bool) -> None:
        for idx, raw_line in enumerate(lines):
            if len(mutants) >= max_mutants:
                break
            lineno = idx + 1
            if only_changed and changed_lines and lineno not in changed_lines:
                continue
            if _is_comment_or_import(raw_line.strip()):
                continue
            for old, new, label in op_swaps:
                if len(mutants) >= max_mutants:
                    break
                if old in raw_line:
                    patched = list(lines)
                    patched[idx] = raw_line.replace(old, new, 1)
                    _record(patched, f"swap_{label}@L{lineno}")
            for pat, repl, label in word_swaps:
                if len(mutants) >= max_mutants:
                    break
                if pat.search(raw_line):
                    patched = list(lines)
                    patched[idx] = pat.sub(repl, raw_line, count=1)
                    _record(patched, f"swap_{label}@L{lineno}")

        if len(mutants) < max_mutants:
            for idx, raw_line in enumerate(lines):
                if len(mutants) >= max_mutants:
                    break
                lineno = idx + 1
                if only_changed and changed_lines and lineno not in changed_lines:
                    continue
                if _is_comment_or_import(raw_line.strip()):
                    continue
                m_num = num_re.search(raw_line)
                if m_num:
                    val_s = m_num.group(1)
                    try:
                        new_val = str(float(val_s) + 1.0) if "." in val_s else str(int(val_s) + 1)
                    except ValueError:
                        continue
                    patched = list(lines)
                    patched[idx] = raw_line[: m_num.start(1)] + new_val + raw_line[m_num.end(1) :]
                    _record(patched, f"mutate_num@L{lineno}")
                    continue
                if len(mutants) < 2:
                    m_str = re.search(r'"([^"\\]{1,64})"', raw_line)
                    if m_str:
                        patched = list(lines)
                        patched[idx] = (
                            raw_line[: m_str.start(1)]
                            + f"__mut_{m_str.group(1)}__"
                            + raw_line[m_str.end(1) :]
                        )
                        _record(patched, f"mutate_str@L{lineno}")

    if changed_lines:
        _pass(only_changed=True)
    if not mutants:
        _pass(only_changed=False)
    return mutants


def _generate_side_effect_drop_mutants(source_text: str, rel_path: str) -> list[dict[str, str]]:
    if not rel_path.endswith(".py"):
        return []
    side_effect_re = re.compile(
        r"^\s*(?!return\b|def\b|class\b|if\b|elif\b|else\b|for\b|while\b|with\b|try\b|except\b|import\b|from\b|#)"
        r".*(?:\.write(?:_text|_bytes|_json)?\s*\(|\.append\s*\(|log(?:ger)?\.|audit|record_|persist|save_|emit|notify|open\s*\([^)]*['\"][wa]|unlink\s*\()",
        re.I,
    )
    lines = source_text.splitlines()
    mutants: list[dict[str, str]] = []
    for idx, line in enumerate(lines):
        if side_effect_re.search(line):
            indent = line[: len(line) - len(line.lstrip())]
            patched = list(lines)
            patched[idx] = f"{indent}pass  # v4_side_effect_dropped"
            candidate = "\n".join(patched) + "\n"
            try:
                ast.parse(candidate)
            except SyntaxError:
                continue
            mutants.append({"path": rel_path, "mutation": f"v4_drop_side_effect@L{idx + 1}", "source": candidate})
            if len(mutants) >= 4:
                break
    return mutants


def _classify_v3_mutant_result(res: Mapping[str, Any]) -> tuple[bool, bool, str]:
    """Return ``(killed_by_behavioral_fail, is_runner_error, detail)`` for a V3 mutant run.

    ``BLOCKED`` and ``ERROR`` outcomes NEVER count as genuinely killed mutants.
    """

    if not res.get("hook_scan", {}).get("clean", False):
        return False, True, "hook_scan_blocked"
    ac_results = res.get("ac_results") or []
    if not ac_results:
        return False, True, "missing_ac_results"
    for rec in ac_results:
        st = rec.get("status")
        fc = rec.get("failure_class")
        if st in {"ERROR", "BLOCKED"} or fc in _RUNNER_ERROR_FAILURE_CLASSES:
            return False, True, f"{st}:{fc}"
    if any(rec.get("status") == "FAIL" for rec in ac_results):
        return True, False, "behavioral_fail"
    return False, False, "survived"


def run_v3_mutant_harness(
    *,
    task_id: str,
    verify_script_path: pathlib.Path,
    base_dir: pathlib.Path,
    reference_dir: pathlib.Path,
    declared_rung: str,
    runner_profile: str,
    expected_ac_ids: Sequence[str],
    explicit_mutant_dirs: Sequence[pathlib.Path] = (),
    max_auto_mutants: int = 6,
    achieved_rung_override: str | None = None,
    expected_conftest_hashes: Mapping[str, str] | None = None,
    changed_lines_map: Mapping[str, set[int]] | None = None,
    extra_path_entries: Sequence[str] = (),
    container_image: str | None = None,
    container_runtime: str = "docker",
    require_container: bool = False,
    require_structured_results: bool = False,
    timeout_seconds: int = 60,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """V3: Apply targeted language-agnostic mutants; surviving or runner-errored mutants route as INSUFFICIENT_EVIDENCE."""

    issues: list[dict[str, Any]] = []
    mutant_records: list[dict[str, Any]] = []

    def _eval_dir(label: str, mdir: pathlib.Path) -> None:
        res = run_e_strict(
            task_id=task_id,
            candidate_dir=mdir,
            verify_script=verify_script_path,
            declared_rung=declared_rung,
            runner_profile=runner_profile,
            achieved_rung_override=achieved_rung_override,
            expected_conftest_hashes=expected_conftest_hashes,
            extra_path_entries=extra_path_entries,
            expected_ac_ids=expected_ac_ids,
            container_image=container_image,
            container_runtime=container_runtime,
            require_container=require_container,
            require_structured_results=require_structured_results,
            timeout_seconds=timeout_seconds,
        )
        killed, is_runner_error, detail = _classify_v3_mutant_result(res)
        mutant_records.append({"mutant": label, "killed": killed, "runner_error": is_runner_error, "outcome": detail})
        if is_runner_error:
            issues.append(
                _issue("V3", "INSUFFICIENT_EVIDENCE", "V3_MUTANT_RUNNER_ERROR", f"mutant {label!r} hit runner {detail} (BLOCKED/ERROR never counts as a killed mutant)", path=label)
            )
        elif not killed:
            issues.append(
                _issue("V3", "INSUFFICIENT_EVIDENCE", "V3_SURVIVING_MUTANT", f"mutant {label!r} survived verify.sh (oracle evidence insufficient; never downgraded to PASS)", path=label)
            )

    if explicit_mutant_dirs:
        for mdir in explicit_mutant_dirs:
            _eval_dir(mdir.name, mdir)
    else:
        changed = _changed_source_files(base_dir, reference_dir)
        generated: list[dict[str, str]] = []
        for rel in changed:
            if len(generated) >= max_auto_mutants:
                break
            src = (reference_dir / rel).read_text(encoding="utf-8", errors="replace")
            rel_lines = changed_lines_map.get(rel) if isinstance(changed_lines_map, Mapping) else None
            if rel.endswith(".py"):
                generated.extend(
                    generate_python_mutants(src, rel, max_mutants=max_auto_mutants - len(generated), changed_lines=rel_lines or None)
                )
            else:
                generated.extend(
                    _generate_text_mutants_for_non_python(src, rel, max_mutants=max_auto_mutants - len(generated), changed_lines=rel_lines or None)
                )

        for item in generated:
            tmp = portable_mkdtemp(prefix="oracle-qa-v3-")
            try:
                mdir = stage_pristine_tree(reference_dir, tmp / "mutant")
                (mdir / item["path"]).write_text(item["source"], encoding="utf-8", newline="\n")
                _eval_dir(f"{item['path']}:{item['mutation']}", mdir)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

    if not mutant_records:
        issues.append(
            _issue("V3", "INSUFFICIENT_EVIDENCE", "V3_NO_MUTANTS_EVALUATED", "no mutants were supplied or auto-generated for V3 coverage proof")
        )

    killed_cnt = sum(1 for m in mutant_records if m["killed"])
    return issues, {
        "total_mutants": len(mutant_records),
        "killed": killed_cnt,
        "survived": len(mutant_records) - killed_cnt,
        "mutants": mutant_records,
    }
