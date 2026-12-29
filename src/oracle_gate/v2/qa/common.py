"""Shared types, diff helpers, comment strippers & report builder for Lean Oracle QA."""

from __future__ import annotations

import enum
import io
import os
import pathlib
import re
import subprocess
import tokenize
from typing import Any, Mapping, Sequence

from ...locked_paths import SAFE_GIT_FLAGS
from ...yaml_io import canonical_sha256, sha256_bytes
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.preflight import _assert_safe_git_config

SEVERITY_ORDER: dict[str, int] = {
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


class QAInputMode(str, enum.Enum):
    """Explicit input mode distinguishing full Examiner review from contract-only wire cases."""

    FULL_EXAMINER_REVIEW = "full_examiner_review"
    CONTRACT_ONLY_WIRE = "contract_only_wire"


_DOC_OR_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".md", ".rst", ".txt", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg",
        ".pdf", ".wasm", ".bin", ".pyc", ".pyo", ".so", ".dll", ".dylib", ".o",
        ".a", ".zip", ".tar", ".gz", ".xz", ".bz2", ".lock",
    }
)

_MANIFEST_OR_CONFIG_FILENAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml", "package.json", "package-lock.json", "yarn.lock",
        "pnpm-lock.yaml", "Cargo.toml", "Cargo.lock", "go.mod", "go.sum",
        "poetry.lock", "uv.lock", "Gemfile.lock", "LICENSE", "LICENSE.md",
        "LICENSE.txt", "CHANGELOG.md", ".gitignore", ".gitattributes", ".editorconfig",
    }
)

_CONFIG_DATA_SUFFIXES: frozenset[str] = frozenset(
    {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml"}
)


def _issue(
    stage: str,
    classification: str,
    code: str,
    message: str,
    *,
    path: str = "",
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "stage": stage,
        "classification": classification,
        "code": code,
        "message": message,
    }
    if path:
        record["path"] = path
    if detail:
        record["detail"] = detail
    return record


def _strip_shell_inline_comment(line: str) -> str:
    """Strip a trailing shell `# ...` comment outside single/double quotes."""

    in_sq = False
    in_dq = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_sq:
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.strip()


def _extract_non_comment_lines(script_text: str) -> list[str]:
    return [
        raw.strip()
        for raw in script_text.splitlines()
        if raw.strip() and not raw.strip().startswith("#")
    ]


def _strip_python_comments(py_code: str) -> str:
    """Remove all Python ``# ...`` comment tokens while preserving code & string literals."""

    try:
        tokens = [
            tok
            for tok in tokenize.generate_tokens(io.StringIO(py_code).readline)
            if tok.type != tokenize.COMMENT
        ]
        return tokenize.untokenize(tokens)
    except (tokenize.TokenError, IndentationError):
        return "\n".join(ln for ln in py_code.splitlines() if not ln.lstrip().startswith("#"))


def _strip_comments_for_traceability(script_text: str, *, is_python: bool) -> str:
    """Return executable script text with shell and Python comments removed."""

    if is_python:
        return _strip_python_comments(script_text)

    heredoc_start_re = re.compile(r"<<-?\s*['\"]?([A-Za-z0-9_]+)['\"]?")
    lines = script_text.splitlines()
    out_parts: list[str] = []
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        hm = heredoc_start_re.search(raw)
        if hm:
            delim = hm.group(1)
            header = _strip_shell_inline_comment(raw)
            out_parts.append(header)
            body_lines: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].strip() != delim:
                body_lines.append(lines[idx])
                idx += 1
            body_text = "\n".join(body_lines)
            if "python" in header.lower() or any(
                tok in body_text for tok in ("assert ", "import ", "def ", "pytest", "unittest")
            ):
                out_parts.append(_strip_python_comments(body_text))
            else:
                out_parts.extend(_strip_shell_inline_comment(bl) for bl in body_lines)
            if idx < len(lines):
                idx += 1
            continue
        cleaned = _strip_shell_inline_comment(raw)
        if cleaned:
            out_parts.append(cleaned)
        idx += 1
    return "\n".join(out_parts)


def _is_python_script(script_path: pathlib.Path, script_text: str) -> bool:
    first_line = script_text.splitlines()[0].lower() if script_text.splitlines() else ""
    return script_path.suffix.lower() == ".py" or (first_line.startswith("#!") and "python" in first_line)


def _is_binary_bytes(raw: bytes) -> bool:
    if b"\x00" in raw[:8192]:
        return True
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def _changed_python_files(base_dir: pathlib.Path, ref_dir: pathlib.Path) -> list[str]:
    changed: list[str] = []
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "tests", "tests_v2"}
    for dirpath, dirnames, filenames in os.walk(ref_dir, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip_dirs]
        for filename in sorted(filenames):
            if not filename.endswith(".py") or filename.startswith("test_"):
                continue
            ref_file = pathlib.Path(dirpath) / filename
            rel = str(ref_file.relative_to(ref_dir)).replace("\\", "/")
            base_file = base_dir / rel
            if not base_file.is_file() or sha256_bytes(ref_file.read_bytes()) != sha256_bytes(base_file.read_bytes()):
                changed.append(rel)
    return changed


def _changed_source_files(base_dir: pathlib.Path, ref_dir: pathlib.Path) -> list[str]:
    """Identify changed or added non-binary, non-test source files across ANY stack/language."""

    code_changed: list[str] = []
    config_changed: list[str] = []
    skip_dirs = {
        ".git", "__pycache__", ".pytest_cache", ".venv", "venv", "tests",
        "tests_v2", "__tests__", "spec", "node_modules", "target", "dist", "build",
    }
    for dirpath, dirnames, filenames in os.walk(ref_dir, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip_dirs]
        for filename in sorted(filenames):
            lower = filename.lower()
            if (
                lower.startswith("test_")
                or "_test." in lower
                or ".test." in lower
                or ".spec." in lower
                or filename in {"conftest.py", "Makefile", "GNUmakefile"}
                or filename in _MANIFEST_OR_CONFIG_FILENAMES
            ):
                continue
            ref_file = pathlib.Path(dirpath) / filename
            if ref_file.is_symlink() or not ref_file.is_file():
                continue
            suffix = ref_file.suffix.lower()
            if suffix in _DOC_OR_BINARY_SUFFIXES:
                continue
            try:
                ref_bytes = ref_file.read_bytes()
            except OSError:
                continue
            if not ref_bytes or _is_binary_bytes(ref_bytes):
                continue
            rel = str(ref_file.relative_to(ref_dir)).replace("\\", "/")
            base_file = base_dir / rel
            if not base_file.is_file() or sha256_bytes(ref_bytes) != sha256_bytes(base_file.read_bytes()):
                if suffix in _CONFIG_DATA_SUFFIXES:
                    config_changed.append(rel)
                else:
                    code_changed.append(rel)
    return code_changed or config_changed


def _changed_lines_by_file(
    repo_dir: pathlib.Path,
    base_sha: str,
    target_sha: str,
) -> dict[str, set[int]]:
    """Parse ``git diff -U0 base_sha..target_sha`` safely without honoring candidate .git/config."""

    _assert_safe_git_config(repo_dir)
    scrubbed_env, _ = build_scrubbed_env()
    scrubbed_env["GIT_CONFIG_NOSYSTEM"] = "1"
    scrubbed_env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    scrubbed_env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        [
            "git",
            *SAFE_GIT_FLAGS,
            "-c", "diff.external=",
            "-c", "diff.textconv=",
            "-C", str(repo_dir),
            "diff",
            "--no-ext-diff",
            "-U0",
            f"{base_sha}..{target_sha}",
        ],
        env=scrubbed_env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return {}
    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
    for line in proc.stdout.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            changed.setdefault(current_file, set())
        elif line.startswith("@@ ") and current_file:
            m = hunk_re.match(line)
            if m:
                start = int(m.group(1))
                count = int(m.group(2)) if m.group(2) is not None else 1
                for ln in range(start, start + max(0, count)):
                    changed[current_file].add(ln)
    return changed


def _build_qa_report(
    *,
    task_id: str,
    stages: Mapping[str, Any],
    issues: Sequence[Mapping[str, Any]],
    input_mode: QAInputMode = QAInputMode.FULL_EXAMINER_REVIEW,
) -> dict[str, Any]:
    violations = [i for i in issues if i.get("classification") == "VIOLATION"]
    insufficient = [i for i in issues if i.get("classification") == "INSUFFICIENT_EVIDENCE"]
    status = "VIOLATION" if violations else ("INSUFFICIENT_EVIDENCE" if insufficient else "PASS")

    report: dict[str, Any] = {
        "schema_version": "2.0",
        "task_id": task_id,
        "mode": input_mode.value,
        "status": status,
        "passed": status == "PASS",
        "violation_count": len(violations),
        "insufficient_evidence_count": len(insufficient),
        "violations": list(violations),
        "insufficient_evidence": list(insufficient),
        "stages": dict(stages),
    }
    report["report_sha256"] = canonical_sha256(report)
    return report
