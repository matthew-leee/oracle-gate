"""Scrubbed allowlist environment policy for the Trusted Execution Substrate."""

from __future__ import annotations

import os
import pathlib
import re
import tempfile
from typing import Mapping, Sequence

from ...v2_schemas import FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES

SAFE_PATH_DIRS: tuple[str, ...] = (
    "/usr/local/sbin",
    "/usr/local/bin",
    "/usr/sbin",
    "/usr/bin",
    "/sbin",
    "/bin",
)

DANGEROUS_HOOK_ENV_VARS: tuple[str, ...] = (
    "BASH_ENV",
    "ENV",
    "PYTHONSTARTUP",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONUSERBASE",
    "PYTEST_PLUGINS",
    "PYTEST_ADDOPTS",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "NODE_OPTIONS",
    "PERL5OPT",
    "RUBYOPT",
    "CDPATH",
    "SHELLOPTS",
    "BASHOPTS",
)

SECRET_ENV_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|_)(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|PRIVATE_KEY|CREDENTIAL)(_|$)", re.I),
    re.compile(r"^(AWS|GCP|AZURE|GITHUB|GH|OPENAI|ANTHROPIC|GEMINI|HF|NPM|PYPI)_", re.I),
)

HOOK_SCAN_CHECKS: tuple[str, ...] = (
    "sitecustomize.py",
    "usercustomize.py",
    "conftest.py",
    ".bashrc",
    "BASH_ENV",
    "ENV",
    "PYTHONSTARTUP",
    "PYTHONPATH",
    "pth_injections",
    "pytest_plugins",
    "editable_install",
    "symlink_injection",
    "stdlib_shadowing",
)


def _is_windows_host() -> bool:
    return os.name == "nt"


def portable_temp_base() -> str:
    """Return ``/tmp`` on POSIX when available, otherwise ``tempfile.gettempdir()``."""

    if not _is_windows_host() and os.name == "posix" and os.path.isdir("/tmp"):
        return "/tmp"
    return tempfile.gettempdir()


def portable_mkdtemp(*, prefix: str = "oracle-") -> pathlib.Path:
    """Create a temporary directory under ``portable_temp_base()``."""

    return pathlib.Path(tempfile.mkdtemp(prefix=prefix, dir=portable_temp_base()))


def _is_safe_abs_path(entry: str) -> bool:
    if not entry or entry in {".", "./"}:
        return False
    if entry.startswith("/"):
        return True
    if os.name == "nt":
        return os.path.isabs(entry)
    return False


class EStrictError(RuntimeError):
    """Typed failure raised when E_strict isolation or contract invariants fail."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _finding(check: str, path: str, detail: str, severity: str = "CRITICAL") -> dict[str, str]:
    return {
        "check": check,
        "severity": severity,
        "path": path,
        "detail": detail,
    }


def _is_forbidden_secret_env(key: str) -> bool:
    upper = key.upper()
    if any(upper.startswith(prefix) for prefix in FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES):
        return True
    return any(pattern.search(key) for pattern in SECRET_ENV_PATTERNS)


def _hook_check_name_for_env(key: str) -> str:
    if key in HOOK_SCAN_CHECKS:
        return key
    if key in {"PYTEST_PLUGINS", "PYTEST_ADDOPTS"}:
        return "pytest_plugins"
    return "BASH_ENV"


def build_scrubbed_env(
    *,
    source_env: Mapping[str, str] | None = None,
    extra_allowlist: Mapping[str, str] | None = None,
    extra_path_entries: Sequence[str] = (),
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Construct the scrubbed ``E_strict`` environment and inspect for hook/secret attempts.

    Caller ambient env is NEVER inherited. Any dangerous hook vars or forbidden
    Vault/Judge prefixes in ``source_env`` or ``extra_allowlist`` are recorded as
    findings so callers fail closed.
    """

    findings: list[dict[str, str]] = []
    if source_env is not None:
        for key, value in sorted(source_env.items()):
            if key in DANGEROUS_HOOK_ENV_VARS and str(value).strip():
                check = _hook_check_name_for_env(key)
                findings.append(
                    _finding(
                        check,
                        f"env:{key}",
                        f"untrusted startup-hook environment variable {key} is set",
                    )
                )
            elif any(key.upper().startswith(p) for p in FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES):
                findings.append(
                    _finding(
                        "BASH_ENV",
                        f"env:{key}",
                        f"forbidden Vault/Judge signing key variable {key} present in Job 1A env",
                    )
                )

    safe_paths = list(SAFE_PATH_DIRS)
    for entry in extra_path_entries:
        raw_entry = str(entry).strip()
        if not _is_safe_abs_path(raw_entry):
            findings.append(
                _finding(
                    "BASH_ENV",
                    f"extra_path:{raw_entry}",
                    f"refusing non-absolute PATH entry {raw_entry!r} in E_strict",
                )
            )
            continue
        resolved = str(pathlib.Path(raw_entry).resolve())
        if resolved and resolved not in safe_paths:
            safe_paths.insert(0, resolved)

    tmp_base = portable_temp_base()
    scrubbed: dict[str, str] = {
        "PATH": os.pathsep.join(safe_paths),
        "HOME": tmp_base,
        "TMPDIR": tmp_base,
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONSAFEPATH": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "ORACLE_RUNNER_MODE": "E_strict",
    }

    if extra_allowlist:
        for key, value in sorted(extra_allowlist.items()):
            if key in DANGEROUS_HOOK_ENV_VARS:
                findings.append(
                    _finding(
                        _hook_check_name_for_env(key),
                        f"extra_env:{key}",
                        f"refusing to inject startup-hook env var {key}",
                    )
                )
                continue
            if _is_forbidden_secret_env(key):
                findings.append(
                    _finding(
                        "BASH_ENV",
                        f"extra_env:{key}",
                        f"refusing to inject secret/token env var {key} into E_strict",
                    )
                )
                continue
            scrubbed[key] = str(value)

    return scrubbed, findings


def verify_scrubbed_runtime_env(
    run_env: Mapping[str, str],
    *,
    allowed_pythonpath_roots: Sequence[pathlib.Path] = (),
) -> list[dict[str, str]]:
    """Verify at runtime that the child process environment is genuinely scrubbed."""

    findings: list[dict[str, str]] = []
    if run_env.get("PYTHONNOUSERSITE") != "1":
        findings.append(
            _finding(
                "PYTHONSTARTUP",
                "runtime_env:PYTHONNOUSERSITE",
                "PYTHONNOUSERSITE=1 must be set in E_strict runtime env",
            )
        )
    if run_env.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") != "1":
        findings.append(
            _finding(
                "pytest_plugins",
                "runtime_env:PYTEST_DISABLE_PLUGIN_AUTOLOAD",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 must be set in E_strict runtime env",
            )
        )

    allowed_resolved = {p.resolve() for p in allowed_pythonpath_roots}
    for key, value in sorted(run_env.items()):
        val_str = str(value)
        if _is_forbidden_secret_env(key):
            findings.append(
                _finding(
                    "BASH_ENV",
                    f"runtime_env:{key}",
                    f"forbidden secret/token variable {key} leaked into runtime env",
                )
            )
            continue
        if key in DANGEROUS_HOOK_ENV_VARS and val_str.strip():
            if key == "PYTHONPATH" and allowed_resolved:
                entries = [e for e in val_str.split(os.pathsep) if e]
                if entries and all(
                    _is_safe_abs_path(e) and pathlib.Path(e).resolve() in allowed_resolved
                    for e in entries
                ):
                    continue
            findings.append(
                _finding(
                    _hook_check_name_for_env(key),
                    f"runtime_env:{key}",
                    f"dangerous startup-hook variable {key} present in runtime env",
                )
            )

    path_val = run_env.get("PATH", "")
    for part in path_val.split(os.pathsep):
        if not _is_safe_abs_path(part):
            findings.append(
                _finding(
                    "BASH_ENV",
                    f"runtime_env:PATH:{part}",
                    f"unsafe relative or empty PATH entry {part!r} in runtime env",
                )
            )
    return findings
