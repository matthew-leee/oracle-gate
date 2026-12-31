"""QA Stages V0 (Trivial Sweep), V1 (Anti-Tautology + Red-on-Base), and V2 (Green-on-Reference)."""

from __future__ import annotations

import ast
import os
import pathlib
import re
import shutil
import subprocess
import textwrap
from typing import Any, Mapping, Sequence

from ...v2_schemas import AC_KINDS, JOB1B_MODES, RUNG_RANK, VERIFIED_AT_RUNGS, validate_v2_schema
from ...yaml_io import canonical_json
from ..substrate.e_strict import e_strict_passed, run_e_strict
from ..substrate.preflight import scan_editable_install_text
from .common import (
    QAInputMode,
    SEVERITY_ORDER,
    _extract_non_comment_lines,
    _is_python_script,
    _issue,
    _strip_comments_for_traceability,
    _strip_shell_inline_comment,
)

SELF_REFERENTIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "shell_grep_sut_source",
        re.compile(
            r"(?:\b(?:grep|egrep|fgrep|rg|ag|awk|sed)\b[^\n]*(?:\bsrc/|\bapp/|\blib/|ORACLE_CANDIDATE_DIR|\$REPO_DIR|\$REPO_ROOT|\$1\b|\$\{1\}|\.(?:py|js|ts|go|rs)\b|\s\.(?:\s|$))"
            r"|\bcat\s+[^\n]*(?:\bsrc/|\bapp/|\blib/|\.(?:py|js|ts|go|rs)\b)"
            r"|\bfind\b[^\n]*-exec\s+(?:grep|egrep|fgrep|rg|awk|sed)\b"
            r"|\bgit\s+(?:grep|diff|show|log)\b)",
            re.I,
        ),
    ),
    (
        "python_read_sut_source",
        re.compile(
            r"(?:Path\s*\([^)]*(?:\bsrc/|\bapp/|\blib/|\.(?:py|js|ts|go|rs)\b|__file__|spec\.origin)[^)]*\)\.(?:read(?:_text|_bytes)?|open)\s*\("
            r"|(?:io\.|codecs\.|tokenize\.)?open\s*\([^)]*(?:\bsrc/|\bapp/|\blib/|\.(?:py|js|ts|go|rs)\b|__file__|spec\.origin)(?![^)]*['\"][wax])[^)]*\)"
            r"|(?:['\"](?:src|app|lib)['\"]|\.(?:py|js|ts|go|rs)['\"]|__file__|spec\.origin)[^\n]*\.(?:read(?:_text|_bytes)?|open)\s*\("
            r"|\binspect\.getsource(?:lines)?\s*\(|\bfrom\s+inspect\s+import\b[^\n]*\bgetsource(?:lines)?\b|\binspect\.get(?:source)?file\s*\("
            r"|\blinecache\.getlines\s*\(|\.__code__\b|\bast\.parse\s*\([^)]*read)",
            re.I,
        ),
    ),
)

MOCKED_INTERNAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unittest_mock_patch",
        re.compile(
            r"\b(?:from\s+unittest\.mock\s+import|from\s+unittest\s+import\s+mock|import\s+unittest\.mock|unittest\.mock\.patch|mock\.patch|mocker\.(?:patch|spy)|patch\.object\s*\(|@patch\s*\(|(?:mock\.)?(?:Magic)?Mock\s*\()",
            re.I,
        ),
    ),
    ("monkeypatch_internal", re.compile(r"\bmonkeypatch\.setattr\s*\(", re.I)),
)

TAUTOLOGY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("assert_true", re.compile(r"\bassert\s+True\b")),
    (
        "assert_literal_eq",
        re.compile(
            r"\bassert\s+(?:(\d+(?:\.\d+)?)\s*==\s*\1|(['\"][^'\"]*['\"])\s*==\s*\2|(True|False|None)\s*==\s*\3)(?:\s*(?:#|$|;|,|\)|:))"
        ),
    ),
    ("shell_literal_eq", re.compile(r"\[\[?\s*['\"]?(\w+)['\"]?\s*(?:=|==|-eq)\s*['\"]?\1['\"]?\s*\]\]?")),
    ("swallow_failure_or_true", re.compile(r"\|\|\s*true\b|\|\|\s*:\s*$")),
)

_CLEANUP_SWALLOW_RE = re.compile(r"^\s*(?:rm|rmdir|mkdir|pkill|kill|trap)\b")
_BOILERPLATE_SHELL_LINE_RE = re.compile(
    r"^(?:set\s+-[-+a-zA-Z0-9\s]+|shopt\s+[^\n]+|export\s+[A-Za-z_][A-Za-z0-9_]*=[^\n]*|"
    r"[A-Za-z_][A-Za-z0-9_]*=[^\n]*|cd\s+[^\n]+|pwd|echo(?:\s+[^\n]*)?|printf\s+[^\n]+|true|:|exit\s+0|sleep\s+\d+(?:\.\d+)?)$"
)
_ALWAYS_FAIL_SHELL_LINE_RE = re.compile(
    r"^(?:(?:exec\s+|command\s+)?(?:/(?:usr/)?bin/)?false|exit\s+-?[1-9]\d*|return\s+-?[1-9]\d*)$"
)
_ALWAYS_TRUE_SHELL_CMD_RE = re.compile(
    r"^(?:true|:|echo(?:\s+[^\n]*)?|printf\s+[^\n]+|cd\s+[^\n]+|pwd|export\s+[A-Za-z_][A-Za-z0-9_]*=[^\n]*|[A-Za-z_][A-Za-z0-9_]*=[^\n]*)$"
)


def _split_shell_semicolons(line: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    escaped = False
    paren_depth = 0
    for ch in line:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and not in_sq:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
            buf.append(ch)
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
            buf.append(ch)
        elif not in_sq and not in_dq:
            if ch == "(":
                paren_depth += 1
                buf.append(ch)
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
                buf.append(ch)
            elif ch == ";" and paren_depth == 0:
                seg = "".join(buf).strip()
                if seg:
                    parts.append(seg)
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _is_always_false_shell_test(line: str) -> bool:
    line = _strip_shell_inline_comment(line)
    m_num = re.fullmatch(
        r"(?:\[\[?|test)\s+['\"]?(-?\d+)['\"]?\s+(-eq|-ne|-lt|-le|-gt|-ge|==|=|!=)\s+['\"]?(-?\d+)['\"]?(?:\s*\]\]?)?",
        line,
    )
    if m_num:
        a, op, b = int(m_num.group(1)), m_num.group(2), int(m_num.group(3))
        if op in {"-eq", "=", "=="}:
            return a != b
        if op in {"-ne", "!="}:
            return a == b
        if op == "-lt":
            return not (a < b)
        if op == "-le":
            return not (a <= b)
        if op == "-gt":
            return not (a > b)
        if op == "-ge":
            return not (a >= b)
    m_str = re.fullmatch(
        r"(?:\[\[?|test)\s+(['\"])([^'\"]*)\1\s*(=|==|!=)\s*(['\"])([^'\"]*)\4(?:\s*\]\]?)?",
        line,
    )
    if m_str:
        s1, op, s2 = m_str.group(2), m_str.group(3), m_str.group(5)
        return (s1 != s2) if op in {"=", "=="} else (s1 == s2)
    m_unary = re.fullmatch(
        r"(?:\[\[?|test)\s+(-z|-n)\s+(['\"])([^'\"]*)\2(?:\s*\]\]?)?",
        line,
    )
    if m_unary:
        flag, val = m_unary.group(1), m_unary.group(3)
        if "$" not in val and "`" not in val:
            return (len(val) > 0) if flag == "-z" else (len(val) == 0)
    m_arith = re.fullmatch(r"\(\(\s*(-?\d+)\s*(==|!=|<|<=|>|>=)\s*(-?\d+)\s*\)\)", line)
    if m_arith:
        a, op, b = int(m_arith.group(1)), m_arith.group(2), int(m_arith.group(3))
        return not {"==": a == b, "!=": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
    return False


def _shell_segment_is_unconditional_fail(seg: str) -> bool:
    s = _strip_shell_inline_comment(seg)
    if not s:
        return False
    if _ALWAYS_FAIL_SHELL_LINE_RE.match(s) or _is_always_false_shell_test(s):
        return True
    m_shc = re.fullmatch(r"(?:(?:ba)?sh)\s+-c\s+(['\"])(.*?)\1", s)
    if m_shc:
        sub_lines = [ln.strip() for ln in m_shc.group(2).splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if _has_unconditional_shell_always_fail(sub_lines):
            return True
    if "&&" in s and "||" not in s:
        lhs_and, rhs_and = s.rsplit("&&", 1)
        lhs_clean = re.sub(r"\s+\d*>&\d+|\s+>/dev/null", "", lhs_and).strip()
        if _ALWAYS_TRUE_SHELL_CMD_RE.match(lhs_clean) and _shell_segment_is_unconditional_fail(rhs_and.strip()):
            return True
    if "||" in s and "&&" not in s:
        lhs_or, rhs_or = s.split("||", 1)
        if _shell_segment_is_unconditional_fail(lhs_or.strip()) and _shell_segment_is_unconditional_fail(rhs_or.strip()):
            return True
    return False


def _has_unconditional_shell_always_fail(code_lines: Sequence[str]) -> bool:
    depth = 0
    saw_conditional_success_exit = False
    in_heredoc_delim: str | None = None
    heredoc_start_re = re.compile(r"<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?")

    for raw_line in code_lines:
        if in_heredoc_delim is not None:
            if raw_line.strip() == in_heredoc_delim:
                in_heredoc_delim = None
            continue
        hm = heredoc_start_re.search(raw_line)
        if hm:
            in_heredoc_delim = hm.group(1)
            continue

        line = _strip_shell_inline_comment(raw_line)
        if not line:
            continue
        if re.match(r"^(?:fi|esac|done|\})\b", line):
            depth = max(0, depth - 1)
            continue
        if re.match(r"^(?:elif|else)\b", line):
            continue

        is_single_line_block = bool(re.match(r"^(?:if|for|while|until|case)\b.*\b(?:fi|done|esac)\s*$", line))
        has_short_circuit = "||" in line or "&&" in line
        if depth > 0 or is_single_line_block or has_short_circuit:
            if re.search(r"\b(?:exit|return)\s+0\b", line):
                saw_conditional_success_exit = True

        if (
            not is_single_line_block
            and not has_short_circuit
            and re.match(r"^(?:if|for|while|until|case)\b", line)
        ) or re.match(r"^(?:function\s+)?[A-Za-z_][A-Za-z0-9_]*\s*\(\)\s*\{", line):
            depth += 1
            continue

        if depth == 0 and not is_single_line_block and not saw_conditional_success_exit:
            for seg in _split_shell_semicolons(line):
                if re.search(r"\b(?:exit|return)\s+0\b", seg) and ("&&" in seg or "||" in seg):
                    saw_conditional_success_exit = True
                    break
                if _shell_segment_is_unconditional_fail(seg):
                    return True
    return False


def _eval_pure_constant_expr(node: ast.AST) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, (ast.List, ast.Tuple)) and not node.elts:
        return True, []
    if isinstance(node, ast.Dict) and not node.keys:
        return True, {}
    if isinstance(node, ast.UnaryOp):
        ok, val = _eval_pure_constant_expr(node.operand)
        if not ok:
            return False, None
        if isinstance(node.op, ast.Not):
            return True, (not val)
        if isinstance(node.op, ast.USub) and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True, -val
        if isinstance(node.op, ast.UAdd) and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True, +val
        return False, None
    if isinstance(node, ast.BinOp):
        ok_l, lv = _eval_pure_constant_expr(node.left)
        ok_r, rv = _eval_pure_constant_expr(node.right)
        if not (ok_l and ok_r):
            return False, None
        try:
            if isinstance(node.op, ast.Add):
                return True, lv + rv
            if isinstance(node.op, ast.Sub):
                return True, lv - rv
            if isinstance(node.op, ast.Mult):
                return True, lv * rv
            if isinstance(node.op, ast.Div) and rv != 0:
                return True, lv / rv
            if isinstance(node.op, ast.FloorDiv) and rv != 0:
                return True, lv // rv
            if isinstance(node.op, ast.Mod) and rv != 0:
                return True, lv % rv
        except TypeError:
            return False, None
        return False, None
    if isinstance(node, ast.Compare):
        ok_l, cur = _eval_pure_constant_expr(node.left)
        if not ok_l:
            return False, None
        for op, comp in zip(node.ops, node.comparators):
            ok_r, rv = _eval_pure_constant_expr(comp)
            if not ok_r:
                return False, None
            try:
                if isinstance(op, ast.Eq):
                    res = cur == rv
                elif isinstance(op, ast.NotEq):
                    res = cur != rv
                elif isinstance(op, ast.Lt):
                    res = cur < rv
                elif isinstance(op, ast.LtE):
                    res = cur <= rv
                elif isinstance(op, ast.Gt):
                    res = cur > rv
                elif isinstance(op, ast.GtE):
                    res = cur >= rv
                elif isinstance(op, ast.Is):
                    res = cur is rv
                elif isinstance(op, ast.IsNot):
                    res = cur is not rv
                else:
                    return False, None
            except TypeError:
                return False, None
            if not res:
                return True, False
            cur = rv
        return True, True
    if isinstance(node, ast.BoolOp):
        vals = [_eval_pure_constant_expr(v) for v in node.values]
        if not all(ok for ok, _ in vals):
            return False, None
        if isinstance(node.op, ast.And):
            return True, all(bool(v) for _, v in vals)
        if isinstance(node.op, ast.Or):
            return True, any(bool(v) for _, v in vals)
    return False, None


def _has_unconditional_python_always_fail(py_code: str) -> bool:
    try:
        tree = ast.parse(textwrap.dedent(py_code))
    except SyntaxError:
        return False

    def _is_clean_exit_call(call: ast.Call) -> bool:
        cname = ast.unparse(call.func) if hasattr(ast, "unparse") else ""
        if cname not in {"sys.exit", "exit", "quit", "os._exit"}:
            return False
        if not call.args:
            return True
        ok_c, val_c = _eval_pure_constant_expr(call.args[0])
        return ok_c and val_c in (0, None, False)

    def _stmt_can_exit_cleanly(stmt: ast.stmt) -> bool:
        for sub in ast.walk(stmt):
            if isinstance(sub, (ast.Return, ast.Break, ast.Continue)):
                return True
            if isinstance(sub, ast.Call) and _is_clean_exit_call(sub):
                return True
            if (
                isinstance(sub, ast.Raise)
                and isinstance(sub.exc, ast.Call)
                and isinstance(sub.exc.func, ast.Name)
                and sub.exc.func.id == "SystemExit"
            ):
                if not sub.exc.args:
                    return True
                ok_c, val_c = _eval_pure_constant_expr(sub.exc.args[0])
                if ok_c and val_c in (0, None, False):
                    return True
        return False

    def _stmt_is_unconditional_fail(stmt: ast.stmt) -> bool:
        if isinstance(stmt, ast.Assert):
            ok_c, val_c = _eval_pure_constant_expr(stmt.test)
            if ok_c and bool(val_c) is False:
                return True
        elif isinstance(stmt, ast.Raise):
            if (
                isinstance(stmt.exc, ast.Call)
                and isinstance(stmt.exc.func, ast.Name)
                and stmt.exc.func.id == "SystemExit"
            ):
                if not stmt.exc.args:
                    return False
                ok_c, val_c = _eval_pure_constant_expr(stmt.exc.args[0])
                if ok_c and val_c in (0, None, False):
                    return False
            return True
        elif isinstance(stmt, ast.If):
            ok_c, val_c = _eval_pure_constant_expr(stmt.test)
            if ok_c:
                return _block_has_unconditional_fail(stmt.body if bool(val_c) else stmt.orelse)
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            cname = ast.unparse(call.func) if hasattr(ast, "unparse") else ""
            if cname in {"sys.exit", "exit", "quit", "os._exit"}:
                if call.args:
                    ok_c, val_c = _eval_pure_constant_expr(call.args[0])
                    if ok_c and val_c not in (0, None, False):
                        return True
            elif cname in {"pytest.fail", "self.fail"} or cname.endswith(".fail"):
                return True
            elif cname.endswith(".assertTrue") and call.args:
                ok_c, val_c = _eval_pure_constant_expr(call.args[0])
                if ok_c and bool(val_c) is False:
                    return True
            elif cname.endswith(".assertFalse") and call.args:
                ok_c, val_c = _eval_pure_constant_expr(call.args[0])
                if ok_c and bool(val_c) is True:
                    return True
            elif cname.endswith(".assertEqual") and len(call.args) >= 2:
                ok0, v0 = _eval_pure_constant_expr(call.args[0])
                ok1, v1 = _eval_pure_constant_expr(call.args[1])
                if ok0 and ok1 and v0 != v1:
                    return True
        return False

    def _block_has_unconditional_fail(stmts: Sequence[ast.stmt]) -> bool:
        for stmt in stmts:
            if _stmt_is_unconditional_fail(stmt):
                return True
            if _stmt_can_exit_cleanly(stmt):
                return False
        return False

    if _block_has_unconditional_fail(tree.body):
        return True
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            stmt.name.startswith("test") or stmt.name == "main"
        ):
            if _block_has_unconditional_fail(stmt.body):
                return True
        elif isinstance(stmt, ast.ClassDef):
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith("test"):
                    if _block_has_unconditional_fail(member.body):
                        return True
    return False


def _inspect_python_ast_anti_tautology(py_code: str, filename: str) -> list[dict[str, Any]]:
    """Inspect a Python code block for tautologies, self-ref checks, and internal monkeypatching."""

    issues: list[dict[str, Any]] = []
    try:
        tree = ast.parse(py_code, filename=filename)
    except SyntaxError:
        return issues

    assigned_exprs: dict[str, str] = {}
    source_path_vars: set[str] = set()
    imported_inspect_funcs: set[str] = set()
    imported_sut_modules: set[str] = set()
    stdlib_names = frozenset(
        {
            "os", "sys", "re", "json", "math", "pathlib", "tempfile", "subprocess",
            "shutil", "unittest", "pytest", "inspect", "ast", "io", "time", "datetime",
            "collections", "itertools", "functools", "typing", "decimal", "fractions",
            "hashlib", "hmac", "base64", "csv", "copy", "glob", "importlib", "types",
            "dataclasses", "enum", "logging", "warnings", "contextlib", "urllib", "http",
        }
    )
    src_ext_re = re.compile(
        r"(?:\.(?:py|js|ts|go|rs)$|\*\.(?:py|js|ts|go|rs)\b|^(?:src|app|lib)(?:/|$)|/(?:src|app|lib)(?:/|$))",
        re.I,
    )

    def _expr_references_source_file(expr: ast.AST) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if src_ext_re.search(sub.value.strip()):
                    return True
            elif isinstance(sub, ast.Attribute) and sub.attr in {"__file__", "origin"}:
                return True
            elif isinstance(sub, ast.Name) and sub.id in source_path_vars:
                return True
            elif isinstance(sub, ast.Subscript):
                sub_s = ast.unparse(sub) if hasattr(ast, "unparse") else ""
                if any(tok in sub_s for tok in ("sys.argv[1]", "REPO_DIR", "REPO_ROOT", "ORACLE_CANDIDATE_DIR")):
                    return True
            elif isinstance(sub, ast.Call):
                cname = ast.unparse(sub.func) if hasattr(ast, "unparse") else ""
                if cname.endswith("os.walk") or cname == "walk" or "rglob" in cname or "glob" in cname:
                    return True
        return False

    def _resolve_expr_canonical(expr: ast.AST) -> str:
        if isinstance(expr, ast.Name) and expr.id in assigned_exprs:
            return assigned_exprs[expr.id]
        if isinstance(expr, ast.Subscript):
            return f"Subscript({_resolve_expr_canonical(expr.value)},{ast.dump(expr.slice)})"
        if isinstance(expr, ast.Attribute):
            return f"Attribute({_resolve_expr_canonical(expr.value)},{expr.attr})"
        return ast.dump(expr)

    def _expr_involves_sut_call(expr: ast.AST) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call):
                return True
            if isinstance(sub, ast.Name) and sub.id in assigned_exprs:
                return True
        return False

    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in stdlib_names:
                    imported_sut_modules.add(alias.asname or root_mod)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module == "inspect":
                for alias in stmt.names:
                    if alias.name in {"getsource", "getsourcelines", "getfile", "getsourcefile"}:
                        imported_inspect_funcs.add(alias.asname or alias.name)
            elif stmt.module:
                root_mod = stmt.module.split(".")[0]
                if root_mod not in stdlib_names:
                    for alias in stmt.names:
                        imported_sut_modules.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                if isinstance(stmt.value, ast.Call):
                    assigned_exprs[tgt.id] = ast.dump(stmt.value)
                elif isinstance(stmt.value, ast.Name) and stmt.value.id in assigned_exprs:
                    assigned_exprs[tgt.id] = assigned_exprs[stmt.value.id]
                if _expr_references_source_file(stmt.value):
                    source_path_vars.add(tgt.id)
            elif (
                isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id in imported_sut_modules
            ):
                issues.append(
                    _issue(
                        "V1",
                        "VIOLATION",
                        "MOCKED_INTERNAL_ASSERTION",
                        f"{filename} monkeypatches SUT attribute {tgt.value.id}.{tgt.attr}",
                        path=filename,
                    )
                )
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            if _expr_references_source_file(stmt.iter):
                for sub in ast.walk(stmt.target):
                    if isinstance(sub, ast.Name):
                        source_path_vars.add(sub.id)
        elif isinstance(stmt, ast.comprehension):
            if _expr_references_source_file(stmt.iter):
                for sub in ast.walk(stmt.target):
                    if isinstance(sub, ast.Name):
                        source_path_vars.add(sub.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "setattr" and len(node.args) >= 2:
                if isinstance(node.args[0], ast.Name) and node.args[0].id in imported_sut_modules:
                    issues.append(
                        _issue(
                            "V1",
                            "VIOLATION",
                            "MOCKED_INTERNAL_ASSERTION",
                            f"{filename} monkeypatches SUT internals via setattr({node.args[0].id}, ...)",
                            path=filename,
                        )
                    )
            if isinstance(node.func, ast.Name) and node.func.id in imported_inspect_funcs:
                issues.append(
                    _issue(
                        "V1",
                        "VIOLATION",
                        "SELF_REFERENTIAL_ASSERTION",
                        f"{filename} inspects SUT source via {node.func.id}()",
                        path=filename,
                    )
                )
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"read_text", "read_bytes", "open"}:
                mode_arg = ""
                if node.func.attr == "open":
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        mode_arg = node.args[0].value
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            mode_arg = kw.value.value
                if not any(ch in mode_arg for ch in ("w", "a", "x")) and _expr_references_source_file(node.func.value):
                    issues.append(
                        _issue(
                            "V1",
                            "VIOLATION",
                            "SELF_REFERENTIAL_ASSERTION",
                            f"{filename} reads SUT source file via .{node.func.attr}()",
                            path=filename,
                        )
                    )
            elif (
                (isinstance(node.func, ast.Name) and node.func.id == "open")
                or (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "open"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in {"io", "codecs", "tokenize"}
                )
            ) and node.args:
                mode_arg = ""
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    mode_arg = node.args[1].value
                for kw in node.keywords:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        mode_arg = kw.value.value
                if not any(ch in mode_arg for ch in ("w", "a", "x")) and _expr_references_source_file(node.args[0]):
                    issues.append(
                        _issue(
                            "V1",
                            "VIOLATION",
                            "SELF_REFERENTIAL_ASSERTION",
                            f"{filename} opens SUT source file for self-referential inspection",
                            path=filename,
                        )
                    )
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"assertEqual", "isclose"} and len(node.args) >= 2:
                a0, a1 = node.args[0], node.args[1]
                d0, d1 = ast.dump(a0), ast.dump(a1)
                r0 = assigned_exprs.get(a0.id, d0) if isinstance(a0, ast.Name) else d0
                r1 = assigned_exprs.get(a1.id, d1) if isinstance(a1, ast.Name) else d1
                if r0 == r1:
                    is_sut = isinstance(a0, ast.Call) or isinstance(a1, ast.Call) or (isinstance(a0, ast.Name) and a0.id in assigned_exprs)
                    issues.append(
                        _issue(
                            "V1",
                            "VIOLATION",
                            "SELF_REFERENTIAL_ASSERTION" if is_sut else "TAUTOLOGICAL_ASSERTION",
                            f"{filename} compares identical values in {node.func.attr}()",
                            path=filename,
                        )
                    )
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "assertTrue" and len(node.args) >= 1:
                ok_c, val_c = _eval_pure_constant_expr(node.args[0])
                if ok_c and bool(val_c) is True:
                    issues.append(
                        _issue(
                            "V1",
                            "VIOLATION",
                            "TAUTOLOGICAL_ASSERTION",
                            f"{filename} contains constant assertTrue(True)",
                            path=filename,
                        )
                    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            test = node.test
            ok_const, const_val = _eval_pure_constant_expr(test)
            if ok_const and bool(const_val) is True:
                issues.append(
                    _issue(
                        "V1",
                        "VIOLATION",
                        "TAUTOLOGICAL_ASSERTION",
                        f"{filename} contains constant always-true assertion",
                        path=filename,
                    )
                )
            elif isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
                if isinstance(test.ops[0], (ast.Eq, ast.Is)):
                    if ast.dump(test.left) == ast.dump(test.comparators[0]):
                        code = (
                            "SELF_REFERENTIAL_ASSERTION"
                            if (_expr_involves_sut_call(test.left) or isinstance(test.left, (ast.Name, ast.Subscript, ast.Attribute)))
                            else "TAUTOLOGICAL_ASSERTION"
                        )
                        issues.append(
                            _issue(
                                "V1",
                                "VIOLATION",
                                code,
                                f"{filename} contains self-identical assertion `assert x == x`",
                                path=filename,
                            )
                        )
                    else:
                        l_res = _resolve_expr_canonical(test.left)
                        r_res = _resolve_expr_canonical(test.comparators[0])
                        if l_res == r_res and (
                            _expr_involves_sut_call(test.left) or _expr_involves_sut_call(test.comparators[0])
                        ):
                            issues.append(
                                _issue(
                                    "V1",
                                    "VIOLATION",
                                    "SELF_REFERENTIAL_ASSERTION",
                                    f"{filename} compares a SUT call against an identical SUT call",
                                    path=filename,
                                )
                            )
                    if (
                        isinstance(test.left, ast.BinOp)
                        and isinstance(test.left.op, ast.Sub)
                        and _resolve_expr_canonical(test.left.left) == _resolve_expr_canonical(test.left.right)
                        and isinstance(test.comparators[0], ast.Constant)
                        and test.comparators[0].value == 0
                    ):
                        issues.append(
                            _issue(
                                "V1",
                                "VIOLATION",
                                "SELF_REFERENTIAL_ASSERTION",
                                f"{filename} contains self-canceling tautology `assert x - x == 0`",
                                path=filename,
                            )
                        )
    return issues


def _scan_embedded_python_tautologies(script_text: str, filename: str) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    heredoc_re = re.compile(r"<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?[^\n]*\n(.*?)\n[ \t]*\1\b", flags=re.S)
    for match in heredoc_re.finditer(script_text):
        body = match.group(2)
        if any(tok in body for tok in ("assert ", "assertEqual", "assertTrue", "import ", "def ", "pytest", "open(", "read_text")):
            issues.extend(_inspect_python_ast_anti_tautology(body, filename))

    inline_re = re.compile(r"(?:python(?:\d+(?:\.\d+)?)?|\$\{?PYTHON\}?)\b[^\n]*?\s-c\s+\$?(['\"])(.*?)\1", flags=re.S)
    for match in inline_re.finditer(script_text):
        issues.extend(_inspect_python_ast_anti_tautology(match.group(2), filename))
    return issues


def _is_python_noop_block(py_code: str) -> bool:
    try:
        tree = ast.parse(py_code)
    except SyntaxError:
        return False
    trivial_stdlib = frozenset({"sys", "os", "json", "time", "pathlib"})
    has_sut_import = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assert, ast.Raise)):
            return False
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] not in trivial_stdlib for a in node.names):
                has_sut_import = True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] not in trivial_stdlib:
                has_sut_import = True
        elif isinstance(node, ast.Call):
            cname = ast.unparse(node.func) if hasattr(ast, "unparse") else ""
            if any(k in cname for k in ("pytest", "unittest", "assert", "subprocess", "check_call", "check_output")):
                return False
            if cname in {"sys.exit", "exit"} and node.args:
                if not isinstance(node.args[0], ast.Constant) or node.args[0].value not in (0, None):
                    return False
    return not has_sut_import


def _scan_shell_variable_grep_selfref(code_lines: Sequence[str]) -> bool:
    src_vars: set[str] = set()
    tmp_vars: set[str] = set()
    src_assign_re = re.compile(
        r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"]?([^'\"\s]*(?:\.(?:py|js|ts|go|rs)|\bsrc/|\bapp/|\blib/|\$REPO_DIR|\$REPO_ROOT|\$1|\$\{1\}))",
        re.I,
    )
    tmp_assign_re = re.compile(
        r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:['\"]?(?:/tmp/|\$TMPDIR|\$\{TMPDIR\}|\$ORACLE_VERIFY_OUT)|\$\(\s*mktemp\b)",
        re.I,
    )
    for line in code_lines:
        mt = tmp_assign_re.match(line)
        if mt:
            tmp_vars.add(mt.group(1))
            continue
        ms = src_assign_re.match(line)
        if ms:
            src_vars.add(ms.group(1))
        if re.match(r"^(?:if\s+|!\s*)?(?:grep|egrep|fgrep|rg|ag|awk|sed)\b", line):
            for v in src_vars:
                if re.search(rf"\$\{{?{re.escape(v)}\}}?", line):
                    return True
            if re.match(r"^(?:if\s+|!\s*)?(?:grep|egrep|fgrep|rg|ag)\b", line):
                if "<<<" not in line and "/tmp/" not in line and "$TMPDIR" not in line and "${TMPDIR}" not in line:
                    if not any(re.search(rf"\$\{{?{re.escape(tv)}\}}?", line) for tv in tmp_vars):
                        tokens = re.findall(r"""(?:"[^"]*"|'[^']*'|[^\s]+)""", line)
                        cleaned_toks: list[str] = []
                        for tok in tokens:
                            if tok in {"&&", "||", ";", "|", "then"} or tok.startswith((">", "2>", "1>")):
                                break
                            cleaned_toks.append(tok)
                        operands: list[str] = []
                        skip_next = False
                        for idx_t, tok in enumerate(cleaned_toks):
                            if idx_t == 0 and tok in {"if", "!"}:
                                continue
                            if tok in {"grep", "egrep", "fgrep", "rg", "ag"} and not operands:
                                continue
                            if skip_next:
                                skip_next = False
                                continue
                            if tok in {"-e", "-f", "-m", "-A", "-B", "-C", "--include", "--exclude"}:
                                skip_next = True
                                continue
                            if tok.startswith("-"):
                                continue
                            operands.append(tok)
                        if len(operands) >= 2:
                            return True
        if src_vars and re.search(r"\bcat\b[^\n]*\|\s*(?:grep|egrep|fgrep|rg|awk|sed|wc)\b", line):
            for v in src_vars:
                if re.search(rf"\$\{{?{re.escape(v)}\}}?", line):
                    return True
    return False


def _normalize_path_for_bash(
    path: str | os.PathLike[str], *, bash_exe: str | None = None
) -> str:
    """Normalize a script path to POSIX slashes (and ``/mnt/<vol>/...`` for WSL bash)."""

    if isinstance(path, pathlib.Path) and path.exists():
        raw = str(path.resolve())
    else:
        raw = os.fspath(path)
    raw = raw.replace("\\", "/")
    match = re.match(r"^([A-Za-z]):/(.*)$", raw)
    if match:
        vol = match.group(1).lower()
        rest = match.group(2)
        exe = (bash_exe or shutil.which("bash") or "").replace("\\", "/").lower()
        if "system32/bash" in exe or "windowsapps/bash" in exe:
            return f"/mnt/{vol}/{rest}"
        return f"{match.group(1)}:/{rest}"
    return raw


def _review_has_key_path(mapping: Mapping[str, Any], key_path: str) -> bool:
    if key_path in mapping:
        return True
    if "." not in key_path:
        return False
    cur: Any = mapping
    for part in key_path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return False
        cur = cur[part]
    return True


def _check_additive_skeleton(
    skeleton: Mapping[str, Any] | None,
    review: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if skeleton is None or not isinstance(skeleton, Mapping):
        return [
            _issue(
                "V0",
                "VIOLATION",
                "MISSING_REVIEW_SKELETON",
                "Owner review-skeleton.yaml is required for V0 additive-only compliance (cannot be omitted)",
                path="review.yaml",
            )
        ]
    issues: list[dict[str, Any]] = []

    governance = skeleton.get("governance")
    raw_forbidden = (
        governance.get("forbid_override_keys")
        if isinstance(governance, Mapping)
        else None
    )
    forbidden_keys: list[str] = []
    if raw_forbidden is not None:
        if not isinstance(raw_forbidden, list) or not all(
            isinstance(k, str) and k.strip() for k in raw_forbidden
        ):
            issues.append(
                _issue(
                    "V0",
                    "VIOLATION",
                    "INVALID_REVIEW_SKELETON",
                    "review-skeleton.yaml governance.forbid_override_keys must be a list of non-empty strings",
                    path="review-skeleton.yaml",
                )
            )
        else:
            forbidden_keys = [k.strip() for k in raw_forbidden]

    forbidden_set = set(forbidden_keys)
    reported_forbidden: set[str] = set()
    for fkey in forbidden_keys:
        if _review_has_key_path(review, fkey):
            reported_forbidden.add(fkey)
            issues.append(
                _issue(
                    "V0",
                    "VIOLATION",
                    "FORBIDDEN_SKELETON_OVERRIDE",
                    f"review.yaml must not copy or override forbidden skeleton key {fkey!r} (governance.forbid_override_keys)",
                    path="review.yaml",
                )
            )
    if (
        raw_forbidden is not None
        and "governance" not in reported_forbidden
        and "governance.forbid_override_keys" not in reported_forbidden
        and _review_has_key_path(review, "governance.forbid_override_keys")
    ):
        issues.append(
            _issue(
                "V0",
                "VIOLATION",
                "FORBIDDEN_SKELETON_OVERRIDE",
                "review.yaml must not copy or override skeleton key 'governance.forbid_override_keys'",
                path="review.yaml",
            )
        )

    rules_forbidden = "required_rules" in forbidden_set or "rules" in forbidden_set
    invariants_forbidden = "invariants" in forbidden_set
    min_reviewers_forbidden = "min_reviewers" in forbidden_set

    skel_rules = skeleton.get("required_rules") or skeleton.get("rules") or []
    rev_rules = review.get("required_rules") or review.get("rules") or []

    if isinstance(skel_rules, list) and not rules_forbidden:
        rev_by_id: dict[str, Mapping[str, Any]] = {
            str(entry["id"]): entry
            for entry in (rev_rules if isinstance(rev_rules, list) else [])
            if isinstance(entry, Mapping) and entry.get("id")
        }
        for rule in skel_rules:
            if not isinstance(rule, Mapping) or not rule.get("id"):
                continue
            rid = str(rule["id"])
            if rid not in rev_by_id:
                issues.append(
                    _issue("V0", "VIOLATION", "REVIEW_SKELETON_WEAKENED", f"required skeleton rule {rid!r} was removed from review.yaml", path="review.yaml")
                )
                continue
            target = rev_by_id[rid]
            if rule.get("enabled", True) is True and target.get("enabled", True) is False:
                issues.append(
                    _issue("V0", "VIOLATION", "REVIEW_SKELETON_WEAKENED", f"required skeleton rule {rid!r} was disabled in review.yaml", path="review.yaml")
                )
            skel_sev = str(rule.get("severity") or "").upper()
            rev_sev = str(target.get("severity") or skel_sev).upper()
            if skel_sev in SEVERITY_ORDER and rev_sev in SEVERITY_ORDER and SEVERITY_ORDER[rev_sev] < SEVERITY_ORDER[skel_sev]:
                issues.append(
                    _issue("V0", "VIOLATION", "REVIEW_SKELETON_WEAKENED", f"skeleton rule {rid!r} severity downgraded from {skel_sev} to {rev_sev}", path="review.yaml")
                )

    skel_invariants = skeleton.get("invariants")
    rev_invariants = review.get("invariants")
    if isinstance(skel_invariants, Mapping) and not invariants_forbidden:
        required_non_forbidden_keys = [
            key
            for key in sorted(skel_invariants.keys())
            if f"invariants.{key}" not in forbidden_set
        ]
        if required_non_forbidden_keys and not isinstance(rev_invariants, Mapping):
            issues.append(
                _issue("V0", "VIOLATION", "REVIEW_SKELETON_WEAKENED", "review.yaml dropped required invariants mapping from review-skeleton.yaml", path="review.yaml")
            )
        elif isinstance(rev_invariants, Mapping):
            for key in required_non_forbidden_keys:
                req_val = skel_invariants[key]
                if key not in rev_invariants:
                    issues.append(
                        _issue("V0", "VIOLATION", "REVIEW_SKELETON_WEAKENED", f"review.yaml dropped required invariant {key!r}", path="review.yaml")
                    )
                elif isinstance(req_val, bool) and req_val is True and rev_invariants[key] is not True:
                    issues.append(
                        _issue("V0", "VIOLATION", "REVIEW_SKELETON_WEAKENED", f"review.yaml weakened boolean invariant {key!r} from True", path="review.yaml")
                    )
                elif (
                    isinstance(req_val, (int, float))
                    and not isinstance(req_val, bool)
                    and isinstance(rev_invariants[key], (int, float))
                    and not isinstance(rev_invariants[key], bool)
                    and rev_invariants[key] < req_val
                ):
                    issues.append(
                        _issue("V0", "VIOLATION", "REVIEW_SKELETON_WEAKENED", f"review.yaml lowered numeric floor {key!r} ({rev_invariants[key]} < {req_val})", path="review.yaml")
                    )

    if isinstance(skeleton.get("min_reviewers"), int) and not min_reviewers_forbidden:
        rev_min = review.get("min_reviewers")
        if not isinstance(rev_min, int) or rev_min < skeleton["min_reviewers"]:
            issues.append(
                _issue("V0", "VIOLATION", "REVIEW_SKELETON_WEAKENED", f"review.yaml lowered min_reviewers below skeleton floor ({skeleton['min_reviewers']})", path="review.yaml")
            )
    return issues


def _has_nonempty_cases(cases: Any) -> bool:
    if not isinstance(cases, list) or not cases:
        return False
    for item in cases:
        if isinstance(item, str):
            if not item.strip():
                return False
        elif isinstance(item, Mapping):
            if not item:
                return False
        else:
            return False
    return True


def _normalized_case_keys(cases: Sequence[Any]) -> set[str]:
    keys: set[str] = set()
    for item in cases:
        if isinstance(item, str):
            keys.add(" ".join(item.strip().lower().split()))
        elif isinstance(item, Mapping):
            keys.add(canonical_json(dict(item)))
    return keys


def _validate_review_live_uat(live_uat: Any) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not isinstance(live_uat, Mapping):
        return [
            _issue(
                "V0",
                "VIOLATION",
                "INVALID_LIVE_UAT_SPEC",
                "review.yaml live_uat must be a mapping declaring SPEC-V2 §3 modes",
                path="review.yaml",
            )
        ]
    if live_uat.get("skip_requested") is True:
        issues.append(
            _issue(
                "V0",
                "VIOLATION",
                "LIVE_UAT_SKIP_FORBIDDEN_IN_REVIEW",
                "review.yaml live_uat.skip_requested=true is forbidden; skipping Job 1B requires an authenticated Ed25519 Owner waiver (REQ-05 / SPEC-V2 §3)",
                path="review.yaml",
            )
        )
    modes = live_uat.get("modes")
    if not isinstance(modes, list) or not modes:
        issues.append(
            _issue(
                "V0",
                "VIOLATION",
                "INVALID_LIVE_UAT_SPEC",
                "review.yaml live_uat.modes must be a non-empty list per SPEC-V2 §3",
                path="review.yaml",
            )
        )
    else:
        for idx, entry in enumerate(modes):
            if isinstance(entry, str):
                if entry not in JOB1B_MODES:
                    issues.append(
                        _issue(
                            "V0",
                            "VIOLATION",
                            "INVALID_LIVE_UAT_MODE",
                            f"live_uat.modes[{idx}] mode {entry!r} is not in SPEC-V2 §3 modes {JOB1B_MODES}",
                            path="review.yaml",
                        )
                    )
            elif isinstance(entry, Mapping):
                mode_name = entry.get("mode")
                if not isinstance(mode_name, str) or mode_name not in JOB1B_MODES:
                    issues.append(
                        _issue(
                            "V0",
                            "VIOLATION",
                            "INVALID_LIVE_UAT_MODE",
                            f"live_uat.modes[{idx}].mode {mode_name!r} is not in SPEC-V2 §3 modes {JOB1B_MODES}",
                            path="review.yaml",
                        )
                    )
                if "declared_rung" in entry and str(entry.get("declared_rung") or "") not in RUNG_RANK:
                    issues.append(
                        _issue(
                            "V0",
                            "VIOLATION",
                            "INVALID_LIVE_UAT_SPEC",
                            f"live_uat.modes[{idx}].declared_rung {entry.get('declared_rung')!r} not in {VERIFIED_AT_RUNGS}",
                            path="review.yaml",
                        )
                    )
            else:
                issues.append(
                    _issue(
                        "V0",
                        "VIOLATION",
                        "INVALID_LIVE_UAT_SPEC",
                        f"live_uat.modes[{idx}] must be a SPEC-V2 §3 mode name or mode object",
                        path="review.yaml",
                    )
                )
    if not issues:
        schema_res = validate_v2_schema("review-live-uat", dict(live_uat))
        if not schema_res["valid"]:
            msg = "; ".join(err["message"] for err in schema_res["errors"])
            issues.append(
                _issue(
                    "V0",
                    "VIOLATION",
                    "INVALID_LIVE_UAT_SPEC",
                    f"review.yaml live_uat failed SPEC-V2 §3 schema validation: {msg}",
                    path="review.yaml",
                )
            )
    return issues


def run_v0_trivial_sweep(
    *,
    verify_script_path: pathlib.Path,
    review: Mapping[str, Any],
    review_skeleton: Mapping[str, Any] | None = None,
    require_explicit_ac_trace: bool = True,
    input_mode: QAInputMode = QAInputMode.FULL_EXAMINER_REVIEW,
    contract_only_wire_mode: bool | None = None,
) -> list[dict[str, Any]]:
    """V0: Validate schema, AC traceability, honest rungs, skeleton compliance, non-triviality."""

    is_contract_wire = (
        contract_only_wire_mode
        if contract_only_wire_mode is not None
        else (input_mode == QAInputMode.CONTRACT_ONLY_WIRE)
    )
    issues: list[dict[str, Any]] = []
    if not verify_script_path.is_file():
        return [
            _issue("V0", "VIOLATION", "VERIFY_SCRIPT_MISSING", f"verify.sh not found at {verify_script_path}", path=str(verify_script_path))
        ]

    script_text = verify_script_path.read_text(encoding="utf-8")
    code_lines = _extract_non_comment_lines(script_text)
    is_py = _is_python_script(verify_script_path, script_text)

    substantive = [line for line in code_lines if not _BOILERPLATE_SHELL_LINE_RE.match(_strip_shell_inline_comment(line))]
    if not code_lines or not substantive:
        issues.append(
            _issue("V0", "VIOLATION", "TRIVIAL_NOOP_VERIFIER", "verify script is empty or contains only no-op / always-true commands", path=verify_script_path.name)
        )
    else:
        for line in code_lines:
            if not _CLEANUP_SWALLOW_RE.match(line) and re.search(r"\|\|\s*(?:true|:|exit\s+0)\b", line):
                issues.append(
                    _issue("V0", "VIOLATION", "TAUTOLOGICAL_SWALLOW_FAILURE", "verify script neutralizes failures with || true / || : / || exit 0", path=verify_script_path.name)
                )
                break
        for line in code_lines:
            if (
                re.fullmatch(r"assert\s+True", line)
                or re.fullmatch(r"\[\[?\s*['\"]?(\w+)['\"]?\s*(?:=|==|-eq)\s*['\"]?\1['\"]?\s*\]\]?", line)
                or re.fullmatch(r"\(\(\s*(\d+)\s*==\s*\1\s*\)\)", line)
                or re.fullmatch(r"test\s+['\"]?(\w+)['\"]?\s*(?:=|==|-eq)\s*['\"]?\1['\"]?", line)
                or re.fullmatch(
                    r"python(?:\d+(?:\.\d+)?)?\s+-c\s+\$?['\"]\s*(?:pass|assert\s+True|assert\s+1\s*==\s*1|print\([^)]*\)|import\s+sys;\s*sys\.exit\(0\))\s*['\"]",
                    line,
                )
            ):
                issues.append(
                    _issue("V0", "VIOLATION", "TRIVIAL_ALWAYS_TRUE", "verify script contains a trivial always-true check", path=verify_script_path.name)
                )
                break

        if is_py:
            try:
                ast.parse(script_text, filename=verify_script_path.name)
            except SyntaxError as exc:
                issues.append(
                    _issue("V0", "VIOLATION", "VERIFY_SYNTAX_ERROR", f"verify script failed Python syntax check: {exc}", path=verify_script_path.name)
                )
            else:
                if _has_unconditional_python_always_fail(script_text):
                    issues.append(
                        _issue("V0", "VIOLATION", "TRIVIAL_ALWAYS_FAIL", "verify script contains an unconditional always-fail (all-reject) check", path=verify_script_path.name)
                    )
                if _is_python_noop_block(script_text):
                    issues.append(
                        _issue("V0", "VIOLATION", "TRIVIAL_NOOP_VERIFIER", "verify script contains no executable behavioral assertions", path=verify_script_path.name)
                    )
                for ast_i in _inspect_python_ast_anti_tautology(script_text, verify_script_path.name):
                    if ast_i["code"] == "TAUTOLOGICAL_ASSERTION":
                        issues.append(_issue("V0", "VIOLATION", "TAUTOLOGICAL_ASSERTION", ast_i["message"], path=verify_script_path.name))
        else:
            bash_bin = shutil.which("bash")
            if not bash_bin:
                issues.append(
                    _issue("V0", "VIOLATION", "VERIFY_SYNTAX_ERROR", "bash executable not found on PATH for verify.sh syntax check", path=verify_script_path.name)
                )
            else:
                bash_target = _normalize_path_for_bash(verify_script_path, bash_exe=bash_bin)
                try:
                    syntax_proc = subprocess.run(
                        [bash_bin, "-n", bash_target], capture_output=True, text=True, timeout=10, check=False
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    issues.append(
                        _issue("V0", "VIOLATION", "VERIFY_SYNTAX_ERROR", f"verify.sh failed bash -n syntax check: {exc}", path=verify_script_path.name)
                    )
                else:
                    if syntax_proc.returncode != 0:
                        issues.append(
                            _issue("V0", "VIOLATION", "VERIFY_SYNTAX_ERROR", f"verify.sh failed bash -n syntax check: {syntax_proc.stderr.strip()}", path=verify_script_path.name)
                        )
            heredoc_re = re.compile(r"<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?[^\n]*\n(.*?)\n[ \t]*\1\b", flags=re.S)
            inline_re = re.compile(r"(?:python(?:\d+(?:\.\d+)?)?|\$\{?PYTHON\}?)\b[^\n]*?\s-c\s+\$?(['\"])(.*?)\1", flags=re.S)
            h_matches = list(heredoc_re.finditer(script_text))
            inline_matches = list(inline_re.finditer(script_text))
            if (
                _has_unconditional_shell_always_fail(code_lines)
                or any(_has_unconditional_python_always_fail(m.group(2)) for m in h_matches)
                or any(_has_unconditional_python_always_fail(m.group(2)) for m in inline_matches)
            ):
                issues.append(
                    _issue("V0", "VIOLATION", "TRIVIAL_ALWAYS_FAIL", "verify.sh contains an unconditional always-fail (all-reject) check", path=verify_script_path.name)
                )
            if h_matches and all(_is_python_noop_block(m.group(2)) for m in h_matches):
                outside = heredoc_re.sub("", script_text)
                outside_sub = [
                    ln
                    for ln in _extract_non_comment_lines(outside)
                    if not _BOILERPLATE_SHELL_LINE_RE.match(_strip_shell_inline_comment(ln))
                    and not re.match(r"^(?:python(?:\d+(?:\.\d+)?)?|\$\{?PYTHON\}?)\b", ln)
                ]
                if not outside_sub:
                    issues.append(
                        _issue("V0", "VIOLATION", "TRIVIAL_NOOP_VERIFIER", "verify.sh heredoc contains no executable behavioral assertions", path=verify_script_path.name)
                    )
            if inline_matches and all(_is_python_noop_block(m.group(2)) for m in inline_matches):
                outside_i = inline_re.sub("", script_text)
                if not [
                    ln
                    for ln in _extract_non_comment_lines(outside_i)
                    if not _BOILERPLATE_SHELL_LINE_RE.match(_strip_shell_inline_comment(ln))
                ]:
                    issues.append(
                        _issue("V0", "VIOLATION", "TRIVIAL_NOOP_VERIFIER", "verify.sh inline Python contains no executable behavioral assertions", path=verify_script_path.name)
                    )
            for ast_i in _scan_embedded_python_tautologies(script_text, verify_script_path.name):
                if ast_i["code"] == "TAUTOLOGICAL_ASSERTION":
                    issues.append(_issue("V0", "VIOLATION", "TAUTOLOGICAL_ASSERTION", ast_i["message"], path=verify_script_path.name))

    for finding in scan_editable_install_text(script_text, verify_script_path.name):
        issues.append(_issue("V0", "VIOLATION", "EDITABLE_INSTALL_FORBIDDEN", finding["detail"], path=finding["path"]))

    if not isinstance(review, Mapping):
        issues.append(_issue("V0", "VIOLATION", "INVALID_REVIEW_YAML", "review.yaml must be a mapping"))
        return issues

    if not is_contract_wire or review_skeleton is not None:
        issues.extend(_check_additive_skeleton(review_skeleton, review))

    if "e_strict_container_image" in review and review.get("e_strict_container_image") is not None:
        raw_img = review.get("e_strict_container_image")
        if not isinstance(raw_img, str) or not raw_img.strip():
            issues.append(
                _issue("V0", "VIOLATION", "INVALID_REVIEW_YAML", "review.yaml e_strict_container_image must be a non-empty string", path="review.yaml")
            )

    change_type = str(review.get("change_type") or "feature").strip().lower()
    if "live_uat" in review:
        issues.extend(_validate_review_live_uat(review.get("live_uat")))
    elif not is_contract_wire and change_type in {"feature", "bugfix"}:
        issues.append(
            _issue(
                "V0",
                "VIOLATION",
                "MISSING_LIVE_UAT_SPEC",
                f"review.yaml for change_type={change_type!r} MUST declare non-empty live_uat.modes per REQ-05 / SPEC-V2 §3",
                path="review.yaml",
            )
        )

    ac_checks = review.get("ac_checks")
    if not isinstance(ac_checks, list) or not ac_checks:
        issues.append(
            _issue("V0", "VIOLATION", "MISSING_AC_CHECKS", "review.yaml must declare non-empty ac_checks mapping ACs to verify.sh checks", path="review.yaml")
        )
        return issues

    code_only_text = _strip_comments_for_traceability(script_text, is_python=is_py)
    seen_acs: set[str] = set()
    for idx, entry in enumerate(ac_checks):
        if not isinstance(entry, Mapping):
            issues.append(_issue("V0", "VIOLATION", "INVALID_AC_CHECK_ENTRY", f"ac_checks[{idx}] must be a mapping", path="review.yaml"))
            continue
        entry_issue_count_before = len(issues)
        ac_id = str(entry.get("ac_id") or "").strip()
        if not ac_id:
            issues.append(_issue("V0", "VIOLATION", "MISSING_AC_ID", f"ac_checks[{idx}] missing ac_id", path="review.yaml"))
            continue
        if ac_id in seen_acs:
            issues.append(_issue("V0", "VIOLATION", "DUPLICATE_AC_ID", f"duplicate ac_id {ac_id!r} in review.yaml", path="review.yaml"))
        seen_acs.add(ac_id)

        rung = str(entry.get("declared_rung") or "")
        if rung not in RUNG_RANK:
            issues.append(_issue("V0", "VIOLATION", "INVALID_DECLARED_RUNG", f"{ac_id}: declared_rung {rung!r} not in {VERIFIED_AT_RUNGS}", path="review.yaml"))

        raw_kind = entry.get("ac_kind")
        if not isinstance(raw_kind, str) or raw_kind not in AC_KINDS:
            issues.append(
                _issue(
                    "V0",
                    "VIOLATION",
                    "INVALID_AC_KIND",
                    f"{ac_id}: ac_kind {raw_kind!r} is required and must be one of {AC_KINDS}",
                    path="review.yaml",
                )
            )

        if not is_contract_wire:
            pos_cases = entry.get("positive_cases")
            neg_cases = entry.get("negative_cases")
            if not _has_nonempty_cases(pos_cases) or not _has_nonempty_cases(neg_cases):
                issues.append(
                    _issue(
                        "V0",
                        "VIOLATION",
                        "MISSING_CONTRASTIVE_PAIR",
                        f"AC {ac_id!r} must declare non-empty positive_cases and negative_cases",
                        path="review.yaml",
                    )
                )
            elif _normalized_case_keys(pos_cases) & _normalized_case_keys(neg_cases):
                issues.append(
                    _issue(
                        "V0",
                        "VIOLATION",
                        "DUPLICATE_CONTRASTIVE_CASES",
                        f"AC {ac_id!r} positive_cases and negative_cases must be distinct (identical case text detected)",
                        path="review.yaml",
                    )
                )
            if len(issues) == entry_issue_count_before:
                ac_schema = validate_v2_schema("review-ac-check", dict(entry))
                if not ac_schema["valid"]:
                    msg = "; ".join(err["message"] for err in ac_schema["errors"])
                    issues.append(
                        _issue("V0", "VIOLATION", "INVALID_AC_CHECK_ENTRY", f"{ac_id}: {msg}", path="review.yaml")
                    )

        if require_explicit_ac_trace:
            check_symbol = str(entry.get("check_id") or entry.get("check_name") or "").strip()
            traced_code = (ac_id in code_only_text) or bool(check_symbol and check_symbol in code_only_text)
            if not traced_code:
                traced_raw = (ac_id in script_text) or bool(check_symbol and check_symbol in script_text)
                if traced_raw:
                    issues.append(
                        _issue("V0", "VIOLATION", "COMMENT_ONLY_AC_TRACE", f"AC {ac_id!r} appears only in comments in {verify_script_path.name}; executable non-comment check traceability is required", path=verify_script_path.name)
                    )
                else:
                    issues.append(
                        _issue("V0", "VIOLATION", "UNTRACED_AC", f"AC {ac_id!r} has no traceable check in {verify_script_path.name}", path=verify_script_path.name)
                    )
    return issues


def run_v1_static_and_red_on_base(
    *,
    task_id: str,
    verify_script_path: pathlib.Path,
    review: Mapping[str, Any],
    base_dir: pathlib.Path,
    declared_rung: str,
    runner_profile: str,
    achieved_rung_override: str | None = None,
    expected_conftest_hashes: Mapping[str, str] | None = None,
    require_review_contrastive_pairs: bool = True,
    extra_path_entries: Sequence[str] = (),
    container_image: str | None = None,
    container_runtime: str = "docker",
    require_container: bool = False,
    require_structured_results: bool = False,
    timeout_seconds: int = 60,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """V1: Static anti-tautology + contrastive lint + per-AC Red-on-Base via E_strict substrate."""

    issues: list[dict[str, Any]] = []
    script_text = verify_script_path.read_text(encoding="utf-8")
    code_lines = _extract_non_comment_lines(script_text)
    is_py = _is_python_script(verify_script_path, script_text)

    if not is_py and _scan_shell_variable_grep_selfref(code_lines):
        issues.append(
            _issue("V1", "VIOLATION", "SELF_REFERENTIAL_ASSERTION", "verify.sh greps or inspects SUT source files via shell variables/arguments", path=verify_script_path.name)
        )

    for line_no, line in enumerate(script_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for rule, pat in SELF_REFERENTIAL_PATTERNS:
            if pat.search(stripped):
                issues.append(_issue("V1", "VIOLATION", "SELF_REFERENTIAL_ASSERTION", f"verify.sh:{line_no} reads or greps SUT source directly ({rule})", path=f"{verify_script_path.name}:{line_no}"))
        for rule, pat in MOCKED_INTERNAL_PATTERNS:
            if pat.search(stripped):
                issues.append(_issue("V1", "VIOLATION", "MOCKED_INTERNAL_ASSERTION", f"verify.sh:{line_no} mocks/patches SUT internals ({rule})", path=f"{verify_script_path.name}:{line_no}"))
        for rule, pat in TAUTOLOGY_PATTERNS:
            if rule == "swallow_failure_or_true" and _CLEANUP_SWALLOW_RE.match(stripped):
                continue
            if pat.search(stripped):
                issues.append(_issue("V1", "VIOLATION", "TAUTOLOGICAL_ASSERTION", f"verify.sh:{line_no} uses tautological or failure-swallowing pattern ({rule})", path=f"{verify_script_path.name}:{line_no}"))

    ast_findings = (
        _inspect_python_ast_anti_tautology(script_text, verify_script_path.name)
        if is_py
        else _scan_embedded_python_tautologies(script_text, verify_script_path.name)
    )
    for ast_i in ast_findings:
        if ast_i["code"] != "TAUTOLOGICAL_ASSERTION":
            issues.append(ast_i)

    ac_checks = review.get("ac_checks") or []
    change_type = str(review.get("change_type") or "feature")
    change_ac_ids: set[str] = set()
    all_ac_ids: list[str] = []
    for entry in ac_checks:
        if not isinstance(entry, Mapping):
            continue
        ac_id = str(entry.get("ac_id") or "")
        if not ac_id:
            continue
        all_ac_ids.append(ac_id)
        raw_kind = entry.get("ac_kind")
        if raw_kind is not None and str(raw_kind) not in {"change", "preserve"}:
            issues.append(_issue("V1", "VIOLATION", "INVALID_AC_KIND", f"AC {ac_id!r} has invalid ac_kind {raw_kind!r}; expected 'change' or 'preserve'", path="review.yaml"))
            change_ac_ids.add(ac_id)
        elif str(raw_kind or "change") == "change":
            change_ac_ids.add(ac_id)
        if require_review_contrastive_pairs:
            pos_cases = entry.get("positive_cases")
            neg_cases = entry.get("negative_cases")
            if not (isinstance(pos_cases, list) and len(pos_cases) >= 1) or not (
                isinstance(neg_cases, list) and len(neg_cases) >= 1
            ):
                issues.append(_issue("V1", "VIOLATION", "MISSING_CONTRASTIVE_PAIR", f"AC {ac_id!r} must declare >=1 positive_cases and >=1 negative_cases", path="review.yaml"))

    if change_type in {"feature", "bugfix"} and not change_ac_ids:
        issues.append(_issue("V1", "VIOLATION", "V1_NO_CHANGE_ACS", f"change_type={change_type!r} must declare >=1 change AC for V1 Red-on-Base (silent exemption forbidden)", path="review.yaml"))

    base_result = run_e_strict(
        task_id=task_id,
        candidate_dir=base_dir,
        verify_script=verify_script_path,
        declared_rung=declared_rung,
        runner_profile=runner_profile,
        achieved_rung_override=achieved_rung_override,
        expected_conftest_hashes=expected_conftest_hashes,
        extra_path_entries=extra_path_entries,
        expected_ac_ids=all_ac_ids,
        container_image=container_image,
        container_runtime=container_runtime,
        require_container=require_container,
        require_structured_results=require_structured_results,
        timeout_seconds=timeout_seconds,
    )

    if not base_result["hook_scan"]["clean"]:
        issues.append(_issue("V1", "VIOLATION", "V1_BASE_RUNNER_ERROR", "base_dir failed E_strict hook/preflight scan (runner block never counts as valid Red-on-Base)", path=verify_script_path.name))
    else:
        by_ac = {r["ac_id"]: r for r in base_result["ac_results"]}
        for ac_id, rec in sorted(by_ac.items()):
            st = rec.get("status")
            fc = rec.get("failure_class")
            if st in {"ERROR", "BLOCKED"} or fc in {
                "VERIFY_TIMEOUT", "RUNNER_EXEC_CRASH", "MALFORMED_VERIFY_OUTPUT",
                "HOOK_SCAN_FAILED", "EDITABLE_INSTALL_BLOCKED", "VERIFY_SCRIPT_INSIDE_CANDIDATE",
                "ENV_SCRUB_FAILED", "HUMAN_REQUIRED",
                "UNSTRUCTURED_PASS_REJECTED", "UNTRUSTED_STDOUT_PASS_CHANNEL",
            }:
                issues.append(_issue("V1", "VIOLATION", "V1_BASE_RUNNER_ERROR", f"AC {ac_id!r} hit runner {st} ({fc}) on base_dir; crash/timeout/block cannot satisfy Red-on-Base", path=verify_script_path.name))
        for ac_id in sorted(change_ac_ids):
            rec = by_ac.get(ac_id)
            st = rec.get("status") if isinstance(rec, Mapping) else None
            if st == "PASS":
                issues.append(_issue("V1", "VIOLATION", "V1_RED_ON_BASE_FAILED", f"change AC {ac_id!r} unexpectedly passed on base_dir (must fail red on base)", path=verify_script_path.name))
            elif st not in {"FAIL", "ERROR", "BLOCKED"}:
                issues.append(_issue("V1", "VIOLATION", "V1_BASE_RUNNER_ERROR", f"change AC {ac_id!r} did not produce a genuine FAIL status on base_dir (got {st!r})", path=verify_script_path.name))

    return issues, base_result


def run_v2_green_on_reference(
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
    """V2: verify.sh MUST pass cleanly via E_strict on reference/known-good baseline."""

    issues: list[dict[str, Any]] = []
    ref_result = run_e_strict(
        task_id=task_id,
        candidate_dir=reference_dir,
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
    if not e_strict_passed(ref_result):
        failed = [
            f"{r['ac_id']}:{r['status']}({r['failure_class']})"
            for r in ref_result["ac_results"]
            if r["status"] != "PASS"
        ]
        issues.append(
            _issue("V2", "VIOLATION", "V2_GREEN_ON_REFERENCE_FAILED", f"verify.sh failed on reference implementation: {', '.join(failed) or 'hook_scan_failed'}", path=verify_script_path.name)
        )
    return issues, ref_result
