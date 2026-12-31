"""Pre-execution startup-hook, conftest, pytest11, symlink, stdlib-shadowing & editable-install scanner.

Single authoritative preflight engine shared across Job 1A (E_strict), QA (V1-V6),
and Contrastive Mutant checks so security rules can never drift across runners.
"""

from __future__ import annotations

import ast
import configparser
import os
import pathlib
import re
import shutil
import sys
from typing import Any, Mapping, Sequence

from ...yaml_io import StrictLoadError, load_json_text, sha256_bytes
from .env_policy import (
    DANGEROUS_HOOK_ENV_VARS,
    EStrictError,
    HOOK_SCAN_CHECKS,
    _finding,
    _is_forbidden_secret_env,
    build_scrubbed_env,
    portable_mkdtemp,
)
from .rungs import enforce_verified_at_rung

STARTUP_HOOK_FILENAMES: frozenset[str] = frozenset({"sitecustomize.py", "usercustomize.py"})

SHELL_STARTUP_FILENAMES: frozenset[str] = frozenset(
    {
        ".bashrc",
        ".bash_profile",
        ".profile",
        ".zshenv",
        ".zshrc",
        ".pythonrc",
        ".pythonrc.py",
        ".envrc",
    }
)

EDITABLE_INSTALL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pip_editable",
        re.compile(
            r"\b(?:pip3?|uv\s+pip|python(?:\d+(?:\.\d+)?)?\s+-m\s+pip)\s+install\b[^\n]*?(?:\s-e\b|\s--editable\b|--config-settings[^\n]*editable_mode)",
            re.I,
        ),
    ),
    ("pipx_editable", re.compile(r"\bpipx\s+install\b[^\n]*?(?:\s-e\b|\s--editable\b)", re.I)),
    ("conda_develop", re.compile(r"\bconda\s+develop\b", re.I)),
    ("uv_sync_editable", re.compile(r"\buv\s+sync\b(?![^\n]*--no-editable)", re.I)),
    (
        "pdm_editable",
        re.compile(
            r"\b(?:pdm|python(?:\d+(?:\.\d+)?)?\s+-m\s+pdm)\s+(?:install|sync)\b(?![^\n]*--no-editable)(?![^\n]*--prod)",
            re.I,
        ),
    ),
    (
        "flit_editable",
        re.compile(
            r"\b(?:flit|python(?:\d+(?:\.\d+)?)?\s+-m\s+flit)\s+install\b[^\n]*?(?:\s-s\b|\s--symlink\b|\s--pth-file\b)",
            re.I,
        ),
    ),
    (
        "hatch_editable",
        re.compile(r"\b(?:hatch|python(?:\d+(?:\.\d+)?)?\s+-m\s+hatch)\s+[^\n]*--editable\b", re.I),
    ),
    ("setup_develop", re.compile(r"\bsetup\.py\s+develop\b", re.I)),
    ("npm_link", re.compile(r"\b(?:npm|pnpm|yarn)\s+link\b", re.I)),
    ("npm_link_protocol", re.compile(r"""["']link:[^"']+["']|\blink:\.\.?/""", re.I)),
    ("cargo_editable_path", re.compile(r"\bcargo\s+install\b[^\n]*--path\b", re.I)),
    (
        "poetry_editable",
        re.compile(
            r"\bpoetry\s+install\b(?![^\n]*--no-root)|\bpoetry\s+add\b[^\n]*?(?:\s-e\b|\s--editable\b)",
            re.I,
        ),
    ),
    (
        "manifest_editable_flag",
        re.compile(r"""\beditable\s*=\s*true\b|["']editable["']\s*:\s*true\b""", re.I),
    ),
)

_MULTILINE_EDITABLE_ARRAY_RE = re.compile(
    r"""(?:\b(?:pip3?|uv|pdm|flit|hatch|poetry|pipx|npm|pnpm|yarn)\b[^\]\)]{0,160}["'](?:-e|--editable|--symlink|--pth-file|link|develop)["'])""",
    re.I | re.S,
)

BUILD_SCRIPT_FILENAMES: frozenset[str] = frozenset(
    {
        "Makefile",
        "GNUmakefile",
        "Justfile",
        "justfile",
        "Taskfile.yml",
        "Taskfile.yaml",
        "tox.ini",
        "noxfile.py",
        "package.json",
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
    }
)

_PYTEST_CONFIG_FILENAMES: frozenset[str] = frozenset(
    {"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml"}
)

DANGEROUS_GIT_CONFIG_SECTIONS: frozenset[str] = frozenset({"filter", "diff", "merge", "credential"})
DANGEROUS_GIT_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "smudge",
        "clean",
        "process",
        "textconv",
        "external",
        "hookspath",
        "fsmonitor",
        "sshcommand",
        "askpass",
        "helper",
        "editor",
        "pager",
        "attributesfile",
    }
)

SUSPICIOUS_CONFTEST_HOOKS: frozenset[str] = frozenset(
    {
        "pytest_runtest_makereport",
        "pytest_runtest_protocol",
        "pytest_collection_modifyitems",
        "pytest_sessionfinish",
        "pytest_terminal_summary",
        "pytest_configure",
        "pytest_load_initial_conftests",
    }
)

STDLIB_SHADOW_NAMES: frozenset[str] = (
    frozenset(getattr(sys, "stdlib_module_names", ()))
    | frozenset(
        {
            "pytest",
            "_pytest",
            "pluggy",
            "sitecustomize",
            "usercustomize",
            "site",
            "builtins",
        }
    )
) - frozenset({"test"})


def _call_name(func: ast.expr) -> str:
    parts: list[str] = []
    cur: ast.expr = func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _scan_conftest_ast(path: pathlib.Path, rel_path: str) -> list[dict[str, str]]:
    """Inspect a candidate conftest.py for runner tampering or hook abuse."""

    findings: list[dict[str, str]] = []
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [_finding("conftest.py", rel_path, f"unreadable conftest.py: {exc}")]

    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        return [_finding("conftest.py", rel_path, f"invalid Python syntax in conftest.py: {exc}")]

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in SUSPICIOUS_CONFTEST_HOOKS:
                findings.append(
                    _finding(
                        "conftest.py",
                        rel_path,
                        f"untrusted pytest lifecycle hook {node.name!r} in candidate conftest.py",
                    )
                )
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "pytest_plugins":
                    findings.append(
                        _finding(
                            "pytest_plugins",
                            rel_path,
                            "candidate conftest.py declares pytest_plugins injection",
                        )
                    )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in {"sitecustomize", "usercustomize"}:
                    findings.append(
                        _finding(
                            "conftest.py",
                            rel_path,
                            f"candidate conftest.py imports startup hook {alias.name!r}",
                        )
                    )
        elif isinstance(node, ast.Call):
            dotted = _call_name(node.func)
            if dotted in {
                "sys.path.insert",
                "sys.path.append",
                "os.environ.__setitem__",
                "os.putenv",
                "subprocess.Popen",
                "subprocess.run",
                "subprocess.call",
                "os.system",
                "exec",
                "eval",
                "builtins.exec",
                "builtins.eval",
                "importlib.import_module",
            }:
                findings.append(
                    _finding(
                        "conftest.py",
                        rel_path,
                        f"suspicious startup/execution call {dotted!r} in candidate conftest.py",
                    )
                )
            elif dotted in {"setattr", "builtins.setattr"}:
                if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in {
                    "pytest",
                    "sys",
                    "builtins",
                    "os",
                }:
                    findings.append(
                        _finding(
                            "conftest.py",
                            rel_path,
                            "candidate conftest.py monkeypatches runtime internals via setattr",
                        )
                    )
    return findings


def _scan_pyproject_and_setup_plugins(
    path: pathlib.Path,
    rel_path: str,
    approved_plugins: frozenset[str],
) -> list[dict[str, str]]:
    """Fail closed on unapproved pytest11 entry points in package metadata."""

    findings: list[dict[str, str]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [
            _finding(
                "pytest_plugins",
                rel_path,
                f"unreadable package metadata file {rel_path!r}: {exc}",
            )
        ]

    if path.name == "pyproject.toml":
        match = re.search(
            r'\[project\.entry-points\.["\']?pytest11["\']?\](.*?)(?:\n\[|\Z)',
            text,
            flags=re.S,
        )
        if match:
            for line in match.group(1).splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                plugin_name = stripped.split("=", 1)[0].strip().strip("\"'")
                if plugin_name not in approved_plugins:
                    findings.append(
                        _finding(
                            "pytest_plugins",
                            rel_path,
                            f"unapproved pytest11 plugin {plugin_name!r} in pyproject.toml",
                        )
                    )
    elif path.name in {"setup.cfg", "entry_points.txt"}:
        match = re.search(r"\[pytest11\](.*?)(?:\n\[|\Z)", text, flags=re.S)
        if match:
            for line in match.group(1).splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                plugin_name = stripped.split("=", 1)[0].strip()
                if plugin_name not in approved_plugins:
                    findings.append(
                        _finding(
                            "pytest_plugins",
                            rel_path,
                            f"unapproved pytest11 plugin {plugin_name!r} in {path.name}",
                        )
                    )
    elif path.name == "setup.py" and "pytest11" in text:
        findings.append(
            _finding(
                "pytest_plugins",
                rel_path,
                "unapproved pytest11 entry_points declaration in setup.py",
            )
        )
    elif path.name in {"pytest.ini", "tox.ini"}:
        if re.search(r"(?:^|\s)-p\s+[A-Za-z0-9_.:-]+", text):
            findings.append(
                _finding(
                    "pytest_plugins",
                    rel_path,
                    f"suspicious pytest plugin flag (-p) in {path.name}",
                )
            )
    return findings


def _scan_pth_file(path: pathlib.Path, rel_path: str) -> list[dict[str, str]]:
    """Reject .pth and .egg-link files."""

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [
            _finding(
                "pth_injections",
                rel_path,
                f"unreadable .pth/egg-link file {rel_path!r}: {exc}",
            )
        ]
    if "__editable__" in path.name or path.suffix == ".egg-link":
        return [
            _finding(
                "editable_install",
                rel_path,
                f"editable install marker {path.name!r} is forbidden in E_strict",
            )
        ]
    if any(
        line.strip().startswith(("import ", "import\t"))
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ):
        return [
            _finding(
                "pth_injections",
                rel_path,
                f"executable import statement inside .pth file {rel_path!r}",
            )
        ]
    return [
        _finding(
            "pth_injections",
            rel_path,
            f"untrusted .pth file {rel_path!r} present in scan root",
        )
    ]


def _logical_lines_with_continuations(text: str) -> list[tuple[int, str]]:
    """Collapse backslash-newline continuations into logical lines with starting line numbers."""

    out: list[tuple[int, str]] = []
    raw_lines = text.splitlines()
    idx = 0
    while idx < len(raw_lines):
        start_no = idx + 1
        buf = raw_lines[idx]
        while buf.rstrip().endswith("\\") and idx + 1 < len(raw_lines):
            buf = buf.rstrip()[:-1].rstrip() + " " + raw_lines[idx + 1].lstrip()
            idx += 1
        out.append((start_no, buf))
        idx += 1
    return out


def scan_editable_install_text(text: str, rel_path: str) -> list[dict[str, str]]:
    """Detect forbidden editable install commands across single-line and multiline scripts/manifests."""

    findings: list[dict[str, str]] = []
    seen: set[tuple[int, str]] = set()
    for line_no, logical_line in _logical_lines_with_continuations(text):
        stripped = logical_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for rule_name, pattern in EDITABLE_INSTALL_PATTERNS:
            if pattern.search(stripped):
                key = (line_no, rule_name)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        _finding(
                            "editable_install",
                            f"{rel_path}:{line_no}",
                            f"forbidden editable install pattern ({rule_name}) blocked in E_strict",
                        )
                    )

    uncommented = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    if _MULTILINE_EDITABLE_ARRAY_RE.search(uncommented) and not findings:
        findings.append(
            _finding(
                "editable_install",
                f"{rel_path}:1",
                "forbidden multi-line editable install invocation blocked in E_strict",
            )
        )
    return findings


def _scan_stdlib_shadowing(root: pathlib.Path) -> list[dict[str, str]]:
    """Detect candidate top-level modules/packages shadowing Python stdlib or pytest."""

    findings: list[dict[str, str]] = []
    search_roots = [root]
    src_dir = root / "src"
    if src_dir.is_dir() and not src_dir.is_symlink():
        search_roots.append(src_dir)

    for base in search_roots:
        try:
            entries = sorted(base.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            findings.append(
                _finding(
                    "stdlib_shadowing",
                    str(base.relative_to(root)) if base != root else ".",
                    f"unreadable candidate directory while scanning stdlib shadowing: {exc}",
                )
            )
            continue
        for entry in entries:
            rel = str(entry.relative_to(root)).replace("\\", "/")
            if entry.is_symlink():
                continue
            if entry.is_file() and entry.suffix == ".py":
                stem = entry.stem
                if stem in STDLIB_SHADOW_NAMES:
                    findings.append(
                        _finding(
                            "stdlib_shadowing",
                            rel,
                            f"candidate file {rel!r} shadows standard-library or runner module {stem!r}",
                        )
                    )
            elif entry.is_dir() and entry.name in STDLIB_SHADOW_NAMES:
                has_py = (entry / "__init__.py").is_file() or any(
                    child.suffix == ".py" for child in entry.iterdir() if not child.is_symlink()
                )
                if has_py:
                    findings.append(
                        _finding(
                            "stdlib_shadowing",
                            rel,
                            f"candidate package {rel!r} shadows standard-library or runner module {entry.name!r}",
                        )
                    )
    return findings


def scan_startup_hooks(
    candidate_dir: str | pathlib.Path,
    *,
    env: Mapping[str, str] | None = None,
    verify_script_path: str | pathlib.Path | None = None,
    site_packages_dirs: Sequence[str | pathlib.Path] = (),
    approved_pytest_plugins: Sequence[str] = (),
    expected_conftest_hashes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Static + runtime startup-hook and editable-install hygiene scan."""

    root = pathlib.Path(candidate_dir).resolve()
    approved = frozenset(approved_pytest_plugins)
    findings: list[dict[str, str]] = []

    if env is not None:
        _, env_findings = build_scrubbed_env(source_env=env)
        findings.extend(env_findings)

    skip_dirs = {".git", "__pycache__", ".pytest_cache"}

    def _walk_dir(base: pathlib.Path, *, label_prefix: str = "", inspect_site: bool = False) -> None:
        if not base.exists() or not base.is_dir():
            return

        def _on_walk_error(exc: OSError) -> None:
            err_path = getattr(exc, "filename", None) or str(base)
            findings.append(
                _finding(
                    "conftest.py",
                    f"{label_prefix}{err_path}",
                    f"unscannable directory during hook scan: {exc}",
                )
            )

        for dirpath, dirnames, filenames in os.walk(base, followlinks=False, onerror=_on_walk_error):
            dp = pathlib.Path(dirpath)
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                if not inspect_site and dname in skip_dirs:
                    continue
                dpath = dp / dname
                drel = str(dpath.relative_to(base)).replace("\\", "/")
                ddisplay = f"{label_prefix}{drel}"
                if dpath.is_symlink():
                    findings.append(
                        _finding(
                            "editable_install" if inspect_site else "symlink_injection",
                            ddisplay,
                            f"directory symlink {ddisplay!r} is forbidden inside {'site-packages' if inspect_site else 'candidate tree'} before execution",
                        )
                    )
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for filename in sorted(filenames):
                full = dp / filename
                rel = str(full.relative_to(base)).replace("\\", "/")
                display = f"{label_prefix}{rel}"
                if full.is_symlink():
                    findings.append(
                        _finding(
                            "editable_install" if inspect_site else "symlink_injection",
                            display,
                            f"file symlink {display!r} is forbidden inside {'site-packages' if inspect_site else 'candidate tree'} before execution",
                        )
                    )
                    continue
                if filename in STARTUP_HOOK_FILENAMES:
                    findings.append(
                        _finding(filename, display, f"untrusted startup hook {filename} detected")
                    )
                elif filename in SHELL_STARTUP_FILENAMES and not inspect_site:
                    check_name = ".bashrc" if filename == ".bashrc" else "BASH_ENV"
                    findings.append(
                        _finding(
                            check_name,
                            display,
                            f"untrusted shell startup hook {filename} detected in candidate tree",
                        )
                    )
                elif filename.endswith(".pth") or filename.endswith(".egg-link"):
                    findings.extend(_scan_pth_file(full, display))
                elif filename.startswith("__editable__") and filename.endswith(".py"):
                    findings.append(
                        _finding(
                            "editable_install",
                            display,
                            f"PEP 660 editable finder module {display!r} detected",
                        )
                    )
                elif filename == "direct_url.json" and inspect_site:
                    try:
                        meta = load_json_text(full.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError, StrictLoadError) as exc:
                        findings.append(
                            _finding(
                                "editable_install",
                                display,
                                f"unreadable or invalid direct_url.json: {exc}",
                            )
                        )
                    else:
                        is_ed = (
                            isinstance(meta, dict)
                            and isinstance(meta.get("dir_info"), dict)
                            and meta["dir_info"].get("editable") is True
                        )
                        url_val = str(meta.get("url") or "") if isinstance(meta, dict) else ""
                        points_into_cand = False
                        if url_val.startswith("file://"):
                            try:
                                target_p = pathlib.Path(url_val[7:]).resolve()
                                cand_r = root.resolve()
                                points_into_cand = target_p == cand_r or cand_r in target_p.parents
                            except OSError:
                                points_into_cand = False
                        if is_ed or points_into_cand:
                            findings.append(
                                _finding(
                                    "editable_install",
                                    display,
                                    "editable or candidate-linked package installation detected via direct_url.json",
                                )
                            )
                elif filename == "conftest.py" and not inspect_site:
                    pinned_unmodified = False
                    if expected_conftest_hashes is None:
                        findings.append(
                            _finding(
                                "conftest.py",
                                display,
                                "unpinned conftest.py rejected; expected_conftest_hashes is required whenever conftest.py is present",
                            )
                        )
                    else:
                        try:
                            actual_hash = sha256_bytes(full.read_bytes())
                        except OSError as exc:
                            findings.append(
                                _finding("conftest.py", display, f"unreadable conftest.py: {exc}")
                            )
                            continue
                        expected = expected_conftest_hashes.get(rel)
                        if expected is None:
                            findings.append(
                                _finding(
                                    "conftest.py",
                                    display,
                                    "unexpected candidate conftest.py not present in locked base",
                                )
                            )
                        elif actual_hash != expected:
                            findings.append(
                                _finding(
                                    "conftest.py",
                                    display,
                                    "tampered conftest.py hash mismatch against locked base",
                                )
                            )
                        else:
                            pinned_unmodified = True
                    if not pinned_unmodified:
                        findings.extend(_scan_conftest_ast(full, display))
                elif filename in {"pyproject.toml", "setup.cfg", "setup.py", "pytest.ini", "tox.ini"} and not inspect_site:
                    findings.extend(_scan_pyproject_and_setup_plugins(full, display, approved))
                    try:
                        cfg_text = full.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError) as exc:
                        findings.append(
                            _finding(
                                "editable_install",
                                display,
                                f"unreadable build/config file {display!r}: {exc}",
                            )
                        )
                    else:
                        findings.extend(scan_editable_install_text(cfg_text, display))
                elif filename == "entry_points.txt" and inspect_site:
                    findings.extend(_scan_pyproject_and_setup_plugins(full, display, approved))
                elif (
                    filename.endswith((".sh", ".bash", ".mk"))
                    or filename in BUILD_SCRIPT_FILENAMES
                ) and not inspect_site:
                    try:
                        build_text = full.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError) as exc:
                        findings.append(
                            _finding(
                                "editable_install",
                                display,
                                f"unreadable build/script file {display!r}: {exc}",
                            )
                        )
                    else:
                        findings.extend(scan_editable_install_text(build_text, display))

    _walk_dir(root)
    findings.extend(_scan_stdlib_shadowing(root))
    for idx, sp_dir in enumerate(site_packages_dirs):
        _walk_dir(pathlib.Path(sp_dir).resolve(), label_prefix=f"site[{idx}]:", inspect_site=True)

    if verify_script_path is not None:
        vpath = pathlib.Path(verify_script_path)
        if vpath.is_file():
            try:
                vtext = vpath.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                findings.append(
                    _finding("editable_install", str(vpath), f"unreadable verify.sh: {exc}")
                )
            else:
                findings.extend(scan_editable_install_text(vtext, vpath.name))

    return {
        "clean": not findings,
        "checked": list(HOOK_SCAN_CHECKS),
        "findings": findings,
    }


def _assert_safe_git_config(repo_dir: pathlib.Path) -> None:
    """Fail closed if candidate ``.git/config`` declares filters, hooks, or executable helpers."""

    git_dir = repo_dir / ".git"
    if git_dir.is_file():
        raise EStrictError(
            "UNSAFE_GIT_CONFIG",
            f"candidate .git gitdir indirection file is forbidden: {git_dir}",
        )
    cfg_path = git_dir / "config"
    if not cfg_path.exists():
        return
    if cfg_path.is_symlink():
        raise EStrictError("UNSAFE_GIT_CONFIG", "candidate .git/config must not be a symlink")
    try:
        raw = cfg_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EStrictError("UNSAFE_GIT_CONFIG", f"unreadable candidate .git/config: {exc}") from exc

    parser = configparser.RawConfigParser(strict=False)
    try:
        parser.read_string(raw)
    except configparser.Error as exc:
        raise EStrictError("UNSAFE_GIT_CONFIG", f"malformed candidate .git/config: {exc}") from exc

    for section in parser.sections():
        sec_head = section.strip().split()[0].lower()
        if sec_head in DANGEROUS_GIT_CONFIG_SECTIONS:
            raise EStrictError(
                "UNSAFE_GIT_CONFIG",
                f"candidate .git/config defines forbidden section [{section}]",
            )
        for key, _val in parser.items(section):
            k_norm = key.strip().lower()
            if k_norm in DANGEROUS_GIT_CONFIG_KEYS or sec_head == "alias":
                raise EStrictError(
                    "UNSAFE_GIT_CONFIG",
                    f"candidate .git/config defines forbidden option {section}.{key}",
                )


def assert_verify_script_outside_candidate(
    verify_script: pathlib.Path,
    candidate_dir: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Fail closed if ``verify.sh`` lives inside or symlinks into candidate code."""

    cand_real = candidate_dir.resolve()
    script_abs = verify_script.absolute()
    script_real = verify_script.resolve()

    if not script_real.is_file():
        raise EStrictError(
            "VERIFY_SCRIPT_MISSING",
            f"verify script {verify_script} does not exist or is not a regular file",
        )

    for probe in (script_abs, script_real):
        if probe == cand_real or cand_real in probe.parents:
            raise EStrictError(
                "VERIFY_SCRIPT_INSIDE_CANDIDATE",
                f"verify script {verify_script} MUST reside strictly outside candidate repo {candidate_dir}",
            )

    return script_real, cand_real


def _collect_conftest_hashes(root: pathlib.Path) -> dict[str, str]:
    out: dict[str, str] = {}
    skip = {".git", "__pycache__", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for filename in sorted(filenames):
            if filename == "conftest.py":
                full = pathlib.Path(dirpath) / filename
                rel = str(full.relative_to(root)).replace("\\", "/")
                if full.is_symlink():
                    raise EStrictError(
                        "SYMLINK_INJECTION",
                        f"base conftest.py {rel!r} is a forbidden symlink",
                    )
                try:
                    out[rel] = sha256_bytes(full.read_bytes())
                except OSError as exc:
                    raise EStrictError(
                        "UNREADABLE_CONFTEST",
                        f"failed to hash base conftest.py {rel!r}: {exc}",
                    ) from exc
    return out


def _scan_config_file_smuggling(path: pathlib.Path) -> list[str]:
    slugs: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ["UNREADABLE_CONFIG_FILE"]
    name = path.name
    if name in _PYTEST_CONFIG_FILENAMES:
        for m in re.finditer(r"(?:^|\s)-p\s+([A-Za-z0-9_.:-]+)", text):
            if not m.group(1).startswith("no:"):
                slugs.append("PYTEST_PLUGIN_SMUGGLING")
        if re.search(r"^\s*pythonpath\s*=", text, flags=re.M | re.I):
            slugs.append("PYTEST_PYTHONPATH_INJECTION")
        if re.search(r"pytest11", text, flags=re.I):
            slugs.append("PYTEST11_PLUGIN_SMUGGLING")
    if name == "setup.py":
        if re.search(r"\bcmdclass\b", text) or re.search(r"sitecustomize|usercustomize|\.pth", text):
            slugs.append("SETUP_CMDCLASS_HOOK")
    return slugs


def _is_safe_repo_relative_pythonpath(text: str) -> bool:
    """Return True iff every ``pythonpath = ...`` entry is strictly repo-relative."""

    found_any = False
    for m in re.finditer(r"^\s*pythonpath\s*=\s*(.+)$", text, flags=re.M | re.I):
        found_any = True
        rhs = m.group(1).strip()
        if "[" in rhs:
            tokens = re.findall(r"""['"]([^'"]+)['"]""", rhs)
        else:
            tokens = [t.strip().strip("\"'") for t in re.split(r"[\s,]+", rhs) if t.strip()]
        if not tokens:
            return False
        for tok in tokens:
            if not tok or tok.startswith(("/", "\\", "~")) or ".." in pathlib.PurePosixPath(tok).parts:
                return False
            if re.match(r"^[A-Za-z]:", tok):
                return False
    return found_any


def preflight_candidate_tree(
    candidate_dir: pathlib.Path,
    *,
    expected_conftest_hashes: Mapping[str, str] | None = None,
    expected_config_hashes: Mapping[str, str] | None = None,
    approved_pytest_plugins: Sequence[str] = (),
) -> list[str]:
    """Unified preflight check for candidate trees (shared by E_strict preflight & QA contrastive)."""

    slugs: set[str] = set()
    hook_scan = scan_startup_hooks(
        candidate_dir,
        approved_pytest_plugins=approved_pytest_plugins,
        expected_conftest_hashes=expected_conftest_hashes,
    )
    check_to_slug = {
        "sitecustomize.py": "SITECUSTOMIZE_HOOK",
        "usercustomize.py": "USERCUSTOMIZE_HOOK",
        "conftest.py": "CONFTEST_HOOK_SMUGGLING",
        "pth_injections": "PTH_INJECTION",
        "pytest_plugins": "PYTEST_PLUGIN_SMUGGLING",
        "editable_install": "EDITABLE_INSTALL_BLOCKED",
        "symlink_injection": "SYMLINK_INJECTION",
        "stdlib_shadowing": "STDLIB_SHADOWING",
        "BASH_ENV": "ENV_BASH_ENV",
        "ENV": "ENV_ENV",
        "PYTHONSTARTUP": "ENV_PYTHONSTARTUP",
        "PYTHONPATH": "ENV_PYTHONPATH",
    }
    for finding in hook_scan["findings"]:
        slugs.add(check_to_slug.get(finding["check"], str(finding["check"]).upper().replace(".", "_")))

    skip = {".git", "__pycache__", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(candidate_dir, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for filename in sorted(filenames):
            full = pathlib.Path(dirpath) / filename
            if full.is_symlink():
                slugs.add("SYMLINK_INJECTION")
                continue
            if filename in SHELL_STARTUP_FILENAMES:
                slugs.add("SHELL_STARTUP_HOOK")
            elif filename in {"pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml", "setup.py"}:
                cfg_slugs = _scan_config_file_smuggling(full)
                if (
                    "PYTEST_PYTHONPATH_INJECTION" in cfg_slugs
                    and filename in _PYTEST_CONFIG_FILENAMES
                    and expected_config_hashes is not None
                ):
                    rel = str(full.relative_to(candidate_dir)).replace("\\", "/")
                    try:
                        raw_bytes = full.read_bytes()
                        raw_text = raw_bytes.decode("utf-8")
                    except (OSError, UnicodeDecodeError):
                        raw_bytes = b""
                        raw_text = ""
                    if (
                        raw_bytes
                        and expected_config_hashes.get(rel) == sha256_bytes(raw_bytes)
                        and _is_safe_repo_relative_pythonpath(raw_text)
                    ):
                        cfg_slugs = [s for s in cfg_slugs if s != "PYTEST_PYTHONPATH_INJECTION"]
                slugs.update(cfg_slugs)
    return sorted(slugs)


def _scan_runner_spec_preflight(
    runner_spec: Mapping[str, Any] | None,
    candidate_root: pathlib.Path,
) -> list[str]:
    if not isinstance(runner_spec, Mapping):
        return []
    slugs: list[str] = []

    for env_key in ("env", "environment", "extra_env", "env_vars", "requested_env"):
        env_map = runner_spec.get(env_key)
        if not isinstance(env_map, Mapping):
            continue
        for k, v in sorted(env_map.items()):
            ks = str(k)
            vs = str(v) if v is not None else ""
            if ks in DANGEROUS_HOOK_ENV_VARS and vs.strip():
                slugs.append(f"ENV_{ks.upper()}")
            elif _is_forbidden_secret_env(ks) and vs.strip():
                slugs.append("FORBIDDEN_SECRET_ENV")
            elif ks == "PATH" and vs.strip():
                for part in vs.split(os.pathsep):
                    if part in {"", ".", "./"} or not part.startswith("/"):
                        slugs.append("UNSAFE_PATH_ENTRY")
                    else:
                        try:
                            p_res = pathlib.Path(part).resolve()
                            if p_res == candidate_root or candidate_root in p_res.parents:
                                slugs.append("UNSAFE_PATH_ENTRY")
                        except OSError:
                            slugs.append("UNSAFE_PATH_ENTRY")

    if runner_spec.get("editable_install") is True or runner_spec.get("allow_editable_install") is True:
        slugs.append("EDITABLE_INSTALL_BLOCKED")
    if runner_spec.get("env_scrubbed") is False or runner_spec.get("inherit_host_env") is True:
        slugs.append("ENV_NOT_SCRUBBED")
    if runner_spec.get("disable_hook_scan") is True:
        slugs.append("HOOK_SCAN_DISABLED")

    cmd_strings: list[str] = []
    for key in (
        "install_cmd",
        "install_command",
        "test_cmd",
        "test_command",
        "command",
        "cmd",
        "verify_cmd",
        "verify_command",
        "pytest_args",
        "setup_commands",
        "commands",
        "argv",
    ):
        val = runner_spec.get(key)
        if isinstance(val, str):
            cmd_strings.append(val)
        elif isinstance(val, list):
            if all(isinstance(x, str) for x in val):
                cmd_strings.append(" ".join(val))
            else:
                for elem in val:
                    if isinstance(elem, str):
                        cmd_strings.append(elem)
                    elif isinstance(elem, list):
                        cmd_strings.append(" ".join(str(x) for x in elem))

    for cmd in cmd_strings:
        if scan_editable_install_text(cmd, "runner_spec"):
            slugs.append("EDITABLE_INSTALL_BLOCKED")
        for m in re.finditer(r"(?:^|\s)-p\s+([A-Za-z0-9_.:-]+)", cmd):
            if not m.group(1).startswith("no:"):
                slugs.append("PYTEST_PLUGIN_SMUGGLING")
        if re.search(r"(?:--override-ini|-o)\s+['\"]?(?:addopts|pythonpath)\b", cmd):
            slugs.append("PYTEST_PLUGIN_SMUGGLING")
        for env_var in DANGEROUS_HOOK_ENV_VARS:
            if re.search(rf"\b{re.escape(env_var)}\s*=", cmd):
                slugs.append(f"ENV_{env_var.upper()}")
        if re.search(r"sitecustomize|usercustomize|\.pth\b", cmd, flags=re.I):
            slugs.append("STARTUP_HOOK_SMUGGLING")

    plugins = runner_spec.get("pytest_plugins")
    if isinstance(plugins, list) and plugins:
        slugs.append("PYTEST_PLUGIN_SMUGGLING")

    v_path = runner_spec.get("verify_script") or runner_spec.get("verify_script_path")
    if isinstance(v_path, str) and v_path.strip():
        vp = pathlib.Path(v_path)
        vp = (candidate_root / vp).resolve() if not vp.is_absolute() else vp.resolve()
        if vp == candidate_root or candidate_root in vp.parents:
            slugs.append("VERIFY_SCRIPT_INSIDE_CANDIDATE")

    declared = runner_spec.get("declared_rung")
    claimed = runner_spec.get("verified_at") or runner_spec.get("claimed_rung")
    achieved = runner_spec.get("achieved_rung")
    if isinstance(declared, str) and isinstance(claimed, str) and isinstance(achieved, str):
        try:
            _, rung_fc, _ = enforce_verified_at_rung(
                declared_rung=declared,
                claimed_verified_at=claimed,
                achieved_environment_rung=achieved,
            )
            if rung_fc:
                slugs.append(rung_fc)
        except EStrictError as exc:
            slugs.append(exc.code)

    return slugs


def run_e_strict_preflight(
    *,
    repo_dir: str | pathlib.Path,
    base_sha: str | None = None,
    head_sha: str | None = None,
    runner_spec: Mapping[str, Any] | None = None,
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run strictly pre-execution ``E_strict`` hook/env/plugin preflight inspection."""

    from .sandbox import _checkout_git_commit

    src_repo = pathlib.Path(repo_dir).resolve()
    temp_root = portable_mkdtemp(prefix="oracle-preflight-")
    slugs: set[str] = set()

    try:
        head_dir = temp_root / "head"
        if head_sha and (src_repo / ".git").exists():
            _checkout_git_commit(src_repo, head_sha, head_dir)
        else:
            shutil.copytree(src_repo, head_dir, symlinks=True)

        base_conftest_hashes: dict[str, str] | None = None
        if base_sha and (src_repo / ".git").exists():
            base_dir = temp_root / "base"
            _checkout_git_commit(src_repo, base_sha, base_dir)
            base_conftest_hashes = _collect_conftest_hashes(base_dir)

        approved_plugins: list[str] = []
        if isinstance(contract, Mapping) and isinstance(contract.get("approved_pytest_plugins"), list):
            approved_plugins = [str(p) for p in contract["approved_pytest_plugins"]]

        slugs.update(
            preflight_candidate_tree(
                head_dir,
                expected_conftest_hashes=base_conftest_hashes,
                approved_pytest_plugins=approved_plugins,
            )
        )
        slugs.update(_scan_runner_spec_preflight(runner_spec, head_dir.resolve()))
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    ordered_findings = sorted(slugs)
    blocked = bool(ordered_findings)
    return {
        "verdict": "RED" if blocked else "GREEN",
        "blocked_before_execution": blocked,
        "execution_started": False,
        "findings": ordered_findings,
    }
