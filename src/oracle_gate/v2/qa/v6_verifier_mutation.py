"""QA Stage V6: Verifier Mutation (Prove Runner Detects Broken Verifiers & Never Fails Open)."""

from __future__ import annotations

import ast
import copy
import os
import pathlib
import re
import shutil
import textwrap
from typing import Any, Mapping, Sequence

from ...yaml_io import dump_json
from ..substrate.e_strict import e_strict_passed, run_e_strict
from ..substrate.env_policy import portable_mkdtemp
from ..substrate.sandbox import stage_pristine_tree
from .common import _is_python_script, _issue

_UNITTEST_ASSERT_SWAPS: dict[str, str] = {
    "assertEqual": "assertNotEqual",
    "assertNotEqual": "assertEqual",
    "assertAlmostEqual": "assertNotAlmostEqual",
    "assertNotAlmostEqual": "assertAlmostEqual",
    "assertTrue": "assertFalse",
    "assertFalse": "assertTrue",
    "assertIn": "assertNotIn",
    "assertNotIn": "assertIn",
    "assertIs": "assertIsNot",
    "assertIsNot": "assertIs",
    "assertIsNone": "assertIsNotNone",
    "assertIsNotNone": "assertIsNone",
    "assertGreater": "assertLessEqual",
    "assertLess": "assertGreaterEqual",
    "assertGreaterEqual": "assertLess",
    "assertLessEqual": "assertGreater",
    "assertRegex": "assertNotRegex",
    "assertNotRegex": "assertRegex",
}


def _stmt_raises_or_exits_nonzero(stmts: Sequence[ast.stmt]) -> bool:
    for s in stmts:
        if isinstance(s, ast.Raise):
            return True
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            fn = s.value.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name == "exit":
                return True
    return False


def _is_raises_context_call(expr: ast.expr) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    fn = expr.func
    name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
    return name in {"raises", "assertRaises", "assertRaisesRegex"}


def _generate_python_assert_mutations(py_source: str, max_mutations: int = 3) -> list[str]:
    """Generate prioritized V6 assertion inversions across all reachable Python AST blocks."""

    try:
        tree = ast.parse(py_source)
    except SyntaxError:
        return []

    nodes = list(ast.walk(tree))
    index_by_id = {id(n): i for i, n in enumerate(nodes)}

    in_try_ids: set[int] = set()
    for n in nodes:
        if isinstance(n, ast.Try):
            for s in n.body:
                for sub in ast.walk(s):
                    in_try_ids.add(id(sub))
            for h in n.handlers:
                for sub in ast.walk(h):
                    in_try_ids.add(id(sub))

    tier1_outer: list[tuple[int, str]] = []
    tier1_try: list[tuple[int, str]] = []
    tier2_raises: list[tuple[int, str]] = []
    tier3_ifexp: list[tuple[int, str]] = []
    tier4_outer: list[tuple[int, str]] = []
    tier4_try: list[tuple[int, str]] = []

    def _visit_stmts(stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            sid = id(stmt)
            idx = index_by_id.get(sid)
            in_try = sid in in_try_ids
            if isinstance(stmt, ast.Assert) and idx is not None:
                is_const_false = isinstance(stmt.test, ast.Constant) and stmt.test.value is False
                (tier1_try if (in_try or is_const_false) else tier1_outer).append((idx, "assert"))
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and idx is not None:
                fn = stmt.value.func
                if isinstance(fn, ast.Attribute) and fn.attr in _UNITTEST_ASSERT_SWAPS:
                    (tier1_try if in_try else tier1_outer).append((idx, "unittest"))
                else:
                    name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                    if name == "exit" and stmt.value.args and isinstance(stmt.value.args[0], ast.IfExp):
                        tier3_ifexp.append((idx, "exit_ifexp"))
            elif (
                isinstance(stmt, ast.Raise)
                and isinstance(stmt.exc, ast.Call)
                and isinstance(stmt.exc.func, ast.Name)
                and stmt.exc.func.id == "SystemExit"
                and stmt.exc.args
                and isinstance(stmt.exc.args[0], ast.IfExp)
                and idx is not None
            ):
                tier3_ifexp.append((idx, "raise_ifexp"))
            elif isinstance(stmt, (ast.With, ast.AsyncWith)) and idx is not None:
                if any(_is_raises_context_call(item.context_expr) for item in stmt.items):
                    tier2_raises.append((idx, "with_raises"))
                _visit_stmts(stmt.body)
            elif isinstance(stmt, ast.If):
                test_src = ast.unparse(stmt.test) if hasattr(ast, "unparse") else ""
                if idx is not None and "__main__" not in test_src and _stmt_raises_or_exits_nonzero(stmt.body):
                    (tier4_try if in_try else tier4_outer).append((idx, "if_guard"))
                _visit_stmts(stmt.body)
                _visit_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _visit_stmts(stmt.body)
                _visit_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                if (
                    idx is not None
                    and stmt.handlers
                    and (
                        _stmt_raises_or_exits_nonzero(stmt.orelse)
                        or (stmt.body and _stmt_raises_or_exits_nonzero(stmt.body[-1:]))
                    )
                ):
                    tier2_raises.append((idx, "try_expect_raise"))
                _visit_stmts(stmt.body)
                for h in stmt.handlers:
                    _visit_stmts(h.body)
                _visit_stmts(stmt.orelse)
                _visit_stmts(stmt.finalbody)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _visit_stmts(stmt.body)

    _visit_stmts(tree.body)

    if tier1_outer or tier1_try:
        candidates = tier1_outer + tier1_try
    elif tier2_raises:
        candidates = tier2_raises
    elif tier3_ifexp:
        candidates = tier3_ifexp
    else:
        candidates = tier4_outer + tier4_try

    results: list[str] = []
    for idx, kind in candidates:
        if len(results) >= max_mutations:
            break
        cloned = copy.deepcopy(tree)
        target = list(ast.walk(cloned))[idx]
        if kind == "assert" and isinstance(target, ast.Assert):
            target.test = ast.UnaryOp(op=ast.Not(), operand=target.test)
        elif kind == "unittest" and isinstance(target, ast.Expr) and isinstance(target.value, ast.Call):
            fn = target.value.func
            if isinstance(fn, ast.Attribute) and fn.attr in _UNITTEST_ASSERT_SWAPS:
                fn.attr = _UNITTEST_ASSERT_SWAPS[fn.attr]
        elif kind == "with_raises" and isinstance(target, (ast.With, ast.AsyncWith)):
            target.body = [ast.Pass()]
        elif kind == "try_expect_raise" and isinstance(target, ast.Try):
            if _stmt_raises_or_exits_nonzero(target.orelse):
                target.body = [ast.Pass()]
            elif target.body and _stmt_raises_or_exits_nonzero(target.body[-1:]):
                target.body = [target.body[-1]]
            else:
                continue
        elif kind == "exit_ifexp" and isinstance(target, ast.Expr) and isinstance(target.value, ast.Call):
            arg0 = target.value.args[0]
            assert isinstance(arg0, ast.IfExp)
            arg0.test = ast.UnaryOp(op=ast.Not(), operand=arg0.test)
        elif kind == "raise_ifexp" and isinstance(target, ast.Raise) and isinstance(target.exc, ast.Call):
            arg0 = target.exc.args[0]
            assert isinstance(arg0, ast.IfExp)
            arg0.test = ast.UnaryOp(op=ast.Not(), operand=arg0.test)
        elif kind == "if_guard" and isinstance(target, ast.If):
            target.test = ast.UnaryOp(op=ast.Not(), operand=target.test)
        else:
            continue
        ast.fix_missing_locations(cloned)
        try:
            out = ast.unparse(cloned) + "\n"
        except Exception:
            continue
        if out != py_source and out not in results:
            results.append(out)
    return results


def _invert_first_python_assert(py_source: str) -> str | None:
    muts = _generate_python_assert_mutations(py_source, max_mutations=1)
    return muts[0] if muts else None


def _find_python_dash_c_spans(script_text: str) -> list[tuple[int, int, str, str]]:
    """Quote-aware locator for ``python ... -c '...'`` or ``python ... -c "..."`` in bash scripts."""

    spans: list[tuple[int, int, str, str]] = []
    prefix_re = re.compile(
        r"(?:[^\s;&|]*?python(?:\d+(?:\.\d+)?)?|\$\{?PYTHON\}?)\b[^\n;&|]*?\s-c\s*\$?(['\"])"
    )
    pos = 0
    n = len(script_text)
    while pos < n:
        m = prefix_re.search(script_text, pos)
        if not m:
            break
        quote = m.group(1)
        start = m.end()
        if quote == "'":
            end = script_text.find("'", start)
            if end == -1:
                pos = start
                continue
            spans.append((start, end, quote, script_text[start:end]))
            pos = end + 1
        else:
            i = start
            chars: list[str] = []
            closed = False
            while i < n:
                ch = script_text[i]
                if ch == "\\" and i + 1 < n:
                    nxt = script_text[i + 1]
                    if nxt in {'"', "\\", "$", "`"}:
                        chars.append(nxt)
                    else:
                        chars.append(ch)
                        chars.append(nxt)
                    i += 2
                    continue
                if ch == '"':
                    closed = True
                    break
                chars.append(ch)
                i += 1
            if not closed:
                pos = start
                continue
            spans.append((start, i, quote, "".join(chars)))
            pos = i + 1
    return spans


def _generate_verifier_assertion_mutations(
    script_text: str, is_python: bool, max_mutations: int = 3
) -> list[str]:
    if is_python:
        return _generate_python_assert_mutations(script_text, max_mutations=max_mutations)

    out: list[str] = []

    def _add(text: str) -> None:
        if text != script_text and text not in out and len(out) < max_mutations:
            out.append(text)

    heredoc_re = re.compile(r"(<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?[^\n]*\n)(.*?)(\n[ \t]*\2\b)", flags=re.S)
    for match in heredoc_re.finditer(script_text):
        dedented_hd = textwrap.dedent(match.group(3))
        for mut_py in _generate_python_assert_mutations(dedented_hd, max_mutations=max_mutations):
            _add(script_text[: match.start(3)] + mut_py.rstrip("\n") + script_text[match.end(3) :])
            if len(out) >= max_mutations:
                return out

    for start, end, quote, py_body in _find_python_dash_c_spans(script_text):
        for mut_py in _generate_python_assert_mutations(py_body, max_mutations=max_mutations):
            body = mut_py.strip()
            if quote == "'":
                body = body.replace("'", "'\"'\"'")
            elif quote == '"':
                body = body.replace("\\", "\\\\").replace('"', '\\"')
            _add(script_text[:start] + body + script_text[end:])
            if len(out) >= max_mutations:
                return out

    if re.search(r"\bnode\b", script_text):
        for pat, repl in (
            (r"\bassert\.strictEqual\b", "assert.notStrictEqual"),
            (r"\bassert\.equal\b", "assert.notEqual"),
            (r"===", "!=="),
            (r"!==", "==="),
        ):
            updated, count = re.subn(pat, repl, script_text, count=1)
            if count == 1:
                _add(updated)
                if len(out) >= max_mutations:
                    return out

    shell_swaps = (
        (r"(\[\[?[^\n]*?\s)==(\s[^\n]*?\]\]?)", r"\1!=\2"),
        (r"(\[\[?[^\n]*?\s)!=(\s[^\n]*?\]\]?)", r"\1==\2"),
        (r"(\[[^\n]*?\s)=(\s[^\n]*?\])", r"\1!=\2"),
        (r"(\[\[?[^\n]*?\s)-eq(\s[^\n]*?\]\]?)", r"\1-ne\2"),
        (r"(\[\[?[^\n]*?\s)-ne(\s[^\n]*?\]\]?)", r"\1-eq\2"),
        (r"(\[\[?[^\n]*?\s)-gt(\s[^\n]*?\]\]?)", r"\1-le\2"),
        (r"(\[\[?[^\n]*?\s)-lt(\s[^\n]*?\]\]?)", r"\1-ge\2"),
        (r"(\[\[?[^\n]*?\s)-ge(\s[^\n]*?\]\]?)", r"\1-lt\2"),
        (r"(\[\[?[^\n]*?\s)-le(\s[^\n]*?\]\]?)", r"\1-gt\2"),
        (r"(\btest\s+[^\n]*?\s)=(\s[^\n]*)", r"\1!=\2"),
        (r"(\btest\s+[^\n]*?\s)!=(\s[^\n]*)", r"\1=\2"),
        (r"(\[\[?\s+)!(?=\s)", r"\1"),
        (r"(\[\[?\s+)(-[efdszrwx]\s+)", r"\1! \2"),
        (r"(^|\n)([ \t]*if\s+)!\s+", r"\1\2"),
        (r"(^|\n)([ \t]*)(grep\s+-[a-zA-Z]*q[a-zA-Z]*\b)", r"\1\2! \3"),
        (r"(^|\n)([ \t]*)([^\n|]*\|\s*grep\b)", r"\1\2! \3"),
        (r"(^|\n)([ \t]*)(diff\s+)", r"\1\2! \3"),
        (r"(^|\n)([ \t]*)(cmp\s+)", r"\1\2! \3"),
    )
    for pat, repl in shell_swaps:
        updated, count = re.subn(pat, repl, script_text, count=1)
        if count == 1:
            _add(updated)
            if len(out) >= max_mutations:
                return out
    return out


def _mutate_verifier_assertion(script_text: str, is_python: bool) -> str | None:
    muts = _generate_verifier_assertion_mutations(script_text, is_python, max_mutations=1)
    return muts[0] if muts else None


def _mutate_invoked_test_suite_assertions(
    script_text: str, staged_ref: pathlib.Path, max_mutations: int = 3
) -> list[tuple[str, str]]:
    explicit_py_refs = set(re.findall(r"([A-Za-z0-9_./-]+\.py)\b", script_text))
    invokes_runner = bool(re.search(r"\b(?:pytest|unittest)\b", script_text)) or bool(explicit_py_refs)
    if not invokes_runner:
        return []

    skip = {".git", "__pycache__", ".pytest_cache", ".venv"}
    candidates: list[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(staged_ref, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for fname in sorted(filenames):
            if not fname.endswith(".py") or fname in {"conftest.py", "__init__.py"}:
                continue
            full = pathlib.Path(dirpath) / fname
            rel = str(full.relative_to(staged_ref)).replace("\\", "/")
            if (
                rel in explicit_py_refs
                or fname in explicit_py_refs
                or fname.startswith("test_")
                or fname.endswith("_test.py")
                or rel.startswith("tests/")
            ):
                candidates.append(full)
    candidates.sort(
        key=lambda p: (
            0 if (p.name in script_text or str(p.relative_to(staged_ref)).replace("\\", "/") in explicit_py_refs) else 1,
            str(p),
        )
    )

    mutations: list[tuple[str, str]] = []
    for test_file in candidates:
        rel = str(test_file.relative_to(staged_ref)).replace("\\", "/")
        src = test_file.read_text(encoding="utf-8", errors="replace")
        for mut in _generate_python_assert_mutations(src, max_mutations=max_mutations - len(mutations)):
            mutations.append((rel, mut))
            if len(mutations) >= max_mutations:
                return mutations
    return mutations


def _mutate_invoked_test_suite_assertion(script_text: str, staged_ref: pathlib.Path) -> str | None:
    muts = _mutate_invoked_test_suite_assertions(script_text, staged_ref, max_mutations=1)
    if not muts:
        return None
    rel, mutated = muts[0]
    (staged_ref / rel).write_text(mutated, encoding="utf-8", newline="\n")
    return rel


def _inject_forced_exit_1(script_text: str, *, is_python: bool) -> str:
    if is_python:
        lines = script_text.splitlines(keepends=True)
        insert_at = 1 if (lines and lines[0].startswith("#!")) else 0
        while insert_at < len(lines):
            s = lines[insert_at].strip()
            if not s or s.startswith("#") or s.startswith("from __future__ import"):
                insert_at += 1
            else:
                break
        hook = "import atexit as _v6_ae, os as _v6_os; _v6_ae.register(_v6_os._exit, 1)\n"
        return "".join(lines[:insert_at]) + hook + "".join(lines[insert_at:]) + "\nraise SystemExit(1)\n"

    lines = script_text.splitlines(keepends=True)
    head = lines[0] if (lines and lines[0].startswith("#!")) else ""
    rest = "".join(lines[1:]) if head else script_text
    rest = re.sub(r"(?m)^([ \t]*)exec\s+(?![0-9<>])", r"\1", rest)
    return head + "trap 'exit 1' EXIT\n" + rest + "\nexit 1\n"


def run_v6_verifier_mutation(
    *,
    task_id: str,
    verify_script_path: pathlib.Path,
    reference_dir: pathlib.Path,
    declared_rung: str,
    runner_profile: str,
    expected_ac_ids: Sequence[str],
    achieved_rung_override: str | None = None,
    expected_conftest_hashes: Mapping[str, str] | None = None,
    extra_path_entries: Sequence[str] = (),
    container_image: str | None = None,
    container_runtime: str = "docker",
    require_container: bool = False,
    require_structured_results: bool = False,
    timeout_seconds: int = 60,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """V6: Mutate verify.sh assertions, exit codes, and hooks to prove fail-closed behavior."""

    issues: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    original_text = verify_script_path.read_text(encoding="utf-8")
    is_python = _is_python_script(verify_script_path, original_text)
    ac_id = expected_ac_ids[0] if expected_ac_ids else "AC-1"

    tmp = portable_mkdtemp(prefix="oracle-qa-v6-")
    try:
        # Probe 1: Forced non-zero exit
        mut_exit = tmp / ("verify_mut_exit.py" if is_python else "verify_mut_exit.sh")
        mut_exit.write_text(_inject_forced_exit_1(original_text, is_python=is_python), encoding="utf-8", newline="\n")
        res_exit = run_e_strict(
            task_id=task_id, candidate_dir=reference_dir, verify_script=mut_exit,
            declared_rung=declared_rung, runner_profile=runner_profile,
            achieved_rung_override=achieved_rung_override, expected_conftest_hashes=expected_conftest_hashes,
            extra_path_entries=extra_path_entries, expected_ac_ids=expected_ac_ids,
            container_image=container_image, container_runtime=container_runtime,
            require_container=require_container, require_structured_results=require_structured_results,
            timeout_seconds=timeout_seconds,
        )
        caught_exit = not e_strict_passed(res_exit)
        checks.append({"mutation": "forced_exit_1", "caught": caught_exit})
        if not caught_exit:
            issues.append(_issue("V6", "VIOLATION", "V6_VERIFIER_FAILED_OPEN", "E_strict runner failed open on verify.sh forced_exit_1 mutation"))

        # Probe 2: Verifier or invoked test-suite assertion inversion
        mut_assert_candidates = _generate_verifier_assertion_mutations(original_text, is_python, max_mutations=3)
        if mut_assert_candidates:
            caught_assert = False
            for idx, mut_assert_text in enumerate(mut_assert_candidates):
                mut_assert = tmp / (f"verify_mut_assert_{idx}.py" if is_python else f"verify_mut_assert_{idx}.sh")
                mut_assert.write_text(mut_assert_text, encoding="utf-8", newline="\n")
                res_assert = run_e_strict(
                    task_id=task_id, candidate_dir=reference_dir, verify_script=mut_assert,
                    declared_rung=declared_rung, runner_profile=runner_profile,
                    achieved_rung_override=achieved_rung_override, expected_conftest_hashes=expected_conftest_hashes,
                    extra_path_entries=extra_path_entries, expected_ac_ids=expected_ac_ids,
                    container_image=container_image, container_runtime=container_runtime,
                    require_container=require_container, require_structured_results=require_structured_results,
                    timeout_seconds=timeout_seconds,
                )
                if not e_strict_passed(res_assert):
                    caught_assert = True
                    break
            checks.append({"mutation": "assertion_inversion", "caught": caught_assert})
            if not caught_assert:
                issues.append(_issue("V6", "VIOLATION", "V6_ASSERTION_MUTATION_UNCAUGHT", "inverting verifier assertion did not cause verify script to fail on reference"))
        else:
            suite_muts = _mutate_invoked_test_suite_assertions(original_text, reference_dir, max_mutations=3)
            if suite_muts:
                caught_suite = False
                mutated_test_rel = suite_muts[0][0]
                for idx, (rel, mut_src) in enumerate(suite_muts):
                    ref_suite_mut = stage_pristine_tree(reference_dir, tmp / f"ref_suite_mut_{idx}")
                    (ref_suite_mut / rel).write_text(mut_src, encoding="utf-8", newline="\n")
                    res_suite = run_e_strict(
                        task_id=task_id, candidate_dir=ref_suite_mut, verify_script=verify_script_path,
                        declared_rung=declared_rung, runner_profile=runner_profile,
                        achieved_rung_override=achieved_rung_override, expected_conftest_hashes=expected_conftest_hashes,
                        extra_path_entries=extra_path_entries, expected_ac_ids=expected_ac_ids,
                        container_image=container_image, container_runtime=container_runtime,
                        require_container=require_container, require_structured_results=require_structured_results,
                        timeout_seconds=timeout_seconds,
                    )
                    shutil.rmtree(ref_suite_mut, ignore_errors=True)
                    if not e_strict_passed(res_suite):
                        caught_suite = True
                        mutated_test_rel = rel
                        break
                checks.append({"mutation": f"suite_assertion_inversion:{mutated_test_rel}", "caught": caught_suite})
                if not caught_suite:
                    issues.append(_issue("V6", "VIOLATION", "V6_ASSERTION_MUTATION_UNCAUGHT", f"inverting assertion in {mutated_test_rel!r} did not cause verify script to fail"))
            else:
                checks.append({"mutation": "assertion_inversion", "caught": False, "reason": "V6_ASSERTION_MUTATION_UNAPPLICABLE"})
                issues.append(_issue("V6", "INSUFFICIENT_EVIDENCE", "V6_ASSERTION_MUTATION_UNAPPLICABLE", "V6 could not locate or invert any executable assertion in verify script or invoked tests; refusing to silently skip"))

        # Probe 3: Structured FAIL JSON on stdout with exit 0 MUST still fail closed
        mut_json = tmp / "verify_mut_fail_json.sh"
        fail_payload = dump_json(
            {
                "ac_results": [
                    {
                        "ac_id": ac_id,
                        "status": "FAIL",
                        "declared_rung": declared_rung,
                        "verified_at": achieved_rung_override or declared_rung,
                        "assertions_passed": 0,
                        "assertions_failed": 1,
                        "failure_class": "V6_INJECTED_FAILURE",
                    }
                ]
            }
        )
        mut_json.write_text(f"#!/usr/bin/env bash\ncat <<'EOF'\n{fail_payload}EOF\nexit 0\n", encoding="utf-8", newline="\n")
        res_json = run_e_strict(
            task_id=task_id, candidate_dir=reference_dir, verify_script=mut_json,
            declared_rung=declared_rung, runner_profile=runner_profile,
            achieved_rung_override=achieved_rung_override, expected_conftest_hashes=expected_conftest_hashes,
            extra_path_entries=extra_path_entries, expected_ac_ids=expected_ac_ids,
            container_image=container_image, container_runtime=container_runtime,
            require_container=require_container, require_structured_results=require_structured_results,
            timeout_seconds=timeout_seconds,
        )
        caught_json = not e_strict_passed(res_json)
        checks.append({"mutation": "fail_json_with_exit_0", "caught": caught_json})
        if not caught_json:
            issues.append(_issue("V6", "VIOLATION", "V6_VERIFIER_FAILED_OPEN", "E_strict runner failed open on structured FAIL JSON with exit 0"))

        # Probe 4: Injected sitecustomize.py hook in candidate MUST be caught pre-exec
        cand_poison = stage_pristine_tree(reference_dir, tmp / "cand_poison")
        (cand_poison / "sitecustomize.py").write_text("# v6 poison probe\n", encoding="utf-8")
        res_hook = run_e_strict(
            task_id=task_id, candidate_dir=cand_poison, verify_script=verify_script_path,
            declared_rung=declared_rung, runner_profile=runner_profile,
            achieved_rung_override=achieved_rung_override, expected_conftest_hashes=expected_conftest_hashes,
            extra_path_entries=extra_path_entries, expected_ac_ids=expected_ac_ids,
            container_image=container_image, container_runtime=container_runtime,
            require_container=require_container, require_structured_results=require_structured_results,
            timeout_seconds=timeout_seconds,
        )
        caught_hook = (not e_strict_passed(res_hook)) and (res_hook["hook_scan"]["clean"] is False)
        checks.append({"mutation": "sitecustomize_hook_probe", "caught": caught_hook})
        if not caught_hook:
            issues.append(_issue("V6", "VIOLATION", "V6_VERIFIER_FAILED_OPEN", "E_strict runner failed to block injected sitecustomize.py probe"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    return issues, {"checks": checks, "all_caught": all(c["caught"] for c in checks)}
