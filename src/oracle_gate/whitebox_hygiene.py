"""Defense-in-depth white-box hygiene gates (SPEC SS4.2.2 and SS4.2.3).

- Randomized JUnit output paths injected into the fixed ``base_sha``
  unit-test command so a Builder-controlled wrapper cannot forge reports.
- Strict ``defusedxml``-only JUnit parsing (entity/DTD attacks fail closed).
- Per-function Reverse-Classical reconciliation: *every* added or
  hunk-modified test function must show at least one failing testcase row
  on ``base_sha`` -- one real failure can never mask vacuous tests.
- The Feature Import Collection Rule for import/collection errors.
- An optional diff-scoped ``mutmut`` gate (``--network=none``) with an
  injectable runner; other mutation tools fail closed.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from defusedxml import ElementTree as DefusedElementTree
from defusedxml.common import (
    DTDForbidden,
    EntitiesForbidden,
    ExternalReferenceForbidden,
    NotSupportedError,
)
from .locked_paths import compile_pathspec, git_show
from .treesitter_gate import (
    added_or_modified_line_ranges,
    diff_with_renames,
    tree_entries,
)
from .treesitter_packs import (
    enabled_packs_for_languages,
    pack_name_for_path,
    parse_blob,
)
from .treesitter_rules import RuleToggles, SourceRootIndex, TestSymbolInfo, analyze_blob

__all__ = [
    "DEFAULT_TEST_GLOBS_HYGIENE",
    "JunitXmlError",
    "WhiteboxHygieneError",
    "build_unit_test_command",
    "compute_diff_touched_lines",
    "discover_added_or_modified_tests",
    "discover_added_source_symbols",
    "evaluate_mutation_gate",
    "evaluate_reverse_classical",
    "parse_junit_xml",
]

DEFAULT_TEST_GLOBS_HYGIENE: tuple[str, ...] = (
    "tests/**",
    "**/*_test.*",
    "**/*.test.*",
    "**/*.spec.*",
    "**/conftest.py",
)

_IMPORT_ERROR_TYPES = frozenset({"ImportError", "ModuleNotFoundError"})
_COLLECTION_ERROR_TYPES = frozenset({"ImportError", "ModuleNotFoundError"})


class WhiteboxHygieneError(ValueError):
    """A hygiene input is malformed or fails closed validation."""


class JunitXmlError(WhiteboxHygieneError):
    """JUnit XML could not be parsed safely (including XXE attempts)."""


# ---------------------------------------------------------------------------
# Randomized JUnit command construction
# ---------------------------------------------------------------------------


def build_unit_test_command(
    unit_tests_cfg: Mapping[str, Any] | None,
    *,
    junit_dir: str | pathlib.Path = "/tmp",
) -> tuple[list[str], str]:
    """Return ``(argv, junit_path)`` with a randomized JUnit target path.

    The base argv comes verbatim from ``base_sha`` config; only the
    Grader-injected ``junit_arg_template`` (default ``--junitxml={path}``)
    is rendered, pointing at ``<junit_dir>/oracle-<uuid>.xml``.
    """

    cfg: Mapping[str, Any] = unit_tests_cfg or {}
    if not isinstance(cfg, Mapping):
        raise WhiteboxHygieneError("unit_tests config must be a mapping")
    base_command = cfg.get("command") or []
    if isinstance(base_command, str):
        base_command = [base_command]
    argv = [str(part) for part in base_command]
    if not argv:
        raise WhiteboxHygieneError("unit_tests.command must be a non-empty argv from base_sha")

    template = cfg.get("junit_arg_template") or "--junitxml={path}"
    junit_path = str(pathlib.Path(str(junit_dir)) / f"oracle-{uuid.uuid4()}.xml")
    rendered: str | None = None
    if isinstance(template, str) and template.strip():
        if "{path}" in template:
            rendered = template.replace("{path}", junit_path)
        else:
            try:
                rendered = template.format(path=junit_path)
            except (KeyError, IndexError, ValueError):
                rendered = template
    if rendered and rendered not in argv:
        argv.append(rendered)
    return argv, junit_path


# ---------------------------------------------------------------------------
# Safe JUnit parsing (defusedxml only)
# ---------------------------------------------------------------------------


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _read_xml_bytes(source: Any) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, pathlib.Path):
        return source.read_bytes()
    if isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("<"):
            return source.encode("utf-8")
        candidate = pathlib.Path(source)
        if candidate.is_file():
            return candidate.read_bytes()
        return source.encode("utf-8")
    raise JunitXmlError(f"unsupported JUnit source type: {type(source).__name__}")


def parse_junit_xml(xml_source: Any) -> list[dict[str, Any]]:
    """Parse JUnit XML strictly via ``defusedxml`` and extract testcase rows.

    Each row carries ``classname``, ``name``, ``base_name`` (parameterized
    suffix stripped), ``status`` (``passed``/``failed``/``error``/
    ``skipped``), ``message`` and ``error_type``. Entity/DTD/external
    reference payloads raise ``JunitXmlError`` (fail closed).
    """

    raw = _read_xml_bytes(xml_source)
    try:
        root = DefusedElementTree.fromstring(raw)
    except (DTDForbidden, EntitiesForbidden, ExternalReferenceForbidden, NotSupportedError) as exc:
        raise JunitXmlError(f"JUnit XML rejected by safe parser: {exc}") from exc
    except Exception as exc:  # ParseError and friends from defusedxml internals
        raise JunitXmlError(f"invalid JUnit XML: {exc}") from exc

    rows: list[dict[str, Any]] = []
    for element in root.iter():
        if _local_name(str(getattr(element, "tag", ""))) != "testcase":
            continue
        classname = str(element.get("classname") or "")
        name = str(element.get("name") or "")
        base_name = name.split("[", 1)[0].strip()
        status = "passed"
        message = ""
        error_type = ""
        for child in list(element):
            child_name = _local_name(str(getattr(child, "tag", "")))
            if child_name == "failure":
                status = "failed"
            elif child_name == "error":
                status = "error"
            elif child_name == "skipped":
                status = "skipped"
            else:
                continue
            error_type = str(child.get("type") or child_name)
            message = str(child.get("message") or "")
            if not message and child.text:
                message = " ".join(str(child.text).split()).strip()
            if child_name == "skipped":
                error_type = str(child.get("type") or "")
            break
        rows.append(
            {
                "classname": classname,
                "name": name,
                "base_name": base_name,
                "status": status,
                "message": message[:1000],
                "error_type": error_type,
                "file": str(element.get("file") or ""),
                "line": str(element.get("line") or ""),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Config / index helpers shared by discovery routines
# ---------------------------------------------------------------------------


def _static_policy(config: Any) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        return {}
    nested = config.get("static_policy")
    if isinstance(nested, Mapping):
        return dict(nested)
    # Allow passing the static_policy mapping directly.
    if any(key in config for key in ("test_globs", "source_roots", "languages")):
        return dict(config)
    return {}


def _wrapped_config(config: Any) -> dict[str, Any]:
    if isinstance(config, Mapping) and isinstance(config.get("static_policy"), Mapping):
        return dict(config)
    return {"static_policy": _static_policy(config)}


def _test_globs(config: Any) -> list[str]:
    policy = _static_policy(config)
    raw = policy.get("test_globs")
    globs = [str(g) for g in raw if isinstance(g, str)] if raw else list(DEFAULT_TEST_GLOBS_HYGIENE)
    if "**/conftest.py" not in globs:
        globs.append("**/conftest.py")
    return globs


def _source_roots(config: Any) -> list[str]:
    policy = _static_policy(config)
    raw = policy.get("source_roots")
    if raw:
        return [str(g) for g in raw if isinstance(g, str)]
    return ["src/**"]


def _languages(config: Any) -> list[str]:
    policy = _static_policy(config)
    raw = policy.get("languages") or ["python", "typescript"]
    return [str(lang) for lang in raw if isinstance(lang, str)]


def _source_index(repo_dir: Any, base_sha: str, head_sha: str, config: Any) -> SourceRootIndex:
    policy = _static_policy(config)
    allowed_mocks = [
        str(item)
        for item in (policy.get("allowed_boundary_mocks") or [])
        if isinstance(item, str)
    ]
    all_paths: set[str] = set()
    for sha in (base_sha, head_sha):
        try:
            all_paths.update(tree_entries(repo_dir, sha).keys())
        except Exception:
            continue
    test_spec = compile_pathspec(_test_globs(config))
    return SourceRootIndex(
        _source_roots(config), allowed_mocks, sorted(all_paths), test_spec=test_spec
    )


def _overlaps(start: int, end: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(start <= r_end and r_start <= end for r_start, r_end in ranges)


def _base_name_of_symbol(symbol: str) -> str:
    return str(symbol).replace("::", ".").rsplit(".", 1)[-1].split("[", 1)[0].strip()


# ---------------------------------------------------------------------------
# Added / modified test discovery
# ---------------------------------------------------------------------------


def discover_added_or_modified_tests(
    repo_dir: str | pathlib.Path,
    base_sha: str,
    head_sha: str,
    config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Find every added or hunk-modified test function between two commits.

    Uses ``diff_with_renames`` + ``added_or_modified_line_ranges`` plus
    ``analyze_blob``: a test function qualifies when its Tree-sitter span
    overlaps an added/modified hunk (whole file for newly added files).
    """

    cfg = _wrapped_config(config)
    test_spec = compile_pathspec(_test_globs(cfg))
    holdout_policy = _static_policy(cfg)
    holdout_spec = compile_pathspec(
        [str(g) for g in (holdout_policy.get("holdout_only_test_paths") or []) if isinstance(g, str)]
    )
    enabled = enabled_packs_for_languages(_languages(cfg))
    source_index = _source_index(repo_dir, base_sha, head_sha, cfg)
    rules = RuleToggles.from_config(cfg)

    discovered: list[dict[str, Any]] = []
    for pair in diff_with_renames(repo_dir, base_sha, head_sha):
        new_path = pair.new_path
        if new_path is None:
            continue
        if not test_spec.match_file(new_path) or holdout_spec.match_file(new_path):
            continue
        pack = pack_name_for_path(new_path)
        if pack is None or pack not in enabled:
            continue
        head_blob = git_show(repo_dir, head_sha, new_path)
        if head_blob is None:
            continue
        analysis = analyze_blob(pack, new_path, new_path, head_blob, source_index, rules)
        if pair.status == "A" or pair.old_path is None:
            hunks = added_or_modified_line_ranges(
                repo_dir, base_sha, None, head_sha, new_path, head_blob
            )
        else:
            hunks = added_or_modified_line_ranges(
                repo_dir, base_sha, pair.old_path, head_sha, new_path, head_blob
            )
        for info in analysis.tests:
            if not isinstance(info, TestSymbolInfo):
                continue
            if not _overlaps(info.start_line, info.end_line, hunks):
                continue
            discovered.append(
                {
                    "path": new_path,
                    "file_path": new_path,
                    "new_path": new_path,
                    "old_path": pair.old_path,
                    "symbol": info.symbol,
                    "base_name": _base_name_of_symbol(info.symbol),
                    "name": _base_name_of_symbol(info.symbol),
                    "start_line": info.start_line,
                    "end_line": info.end_line,
                    "assertion_count": info.assertion_count,
                    "raw_assertion_count": info.raw_assertion_count,
                    "status": pair.status,
                }
            )
    discovered.sort(key=lambda row: (row["path"], row["start_line"], row["symbol"]))
    return discovered


# ---------------------------------------------------------------------------
# Added source symbol discovery (Feature Import Collection Rule support)
# ---------------------------------------------------------------------------


def _node_text(node: Any, blob: bytes) -> str:
    try:
        return blob[node.start_byte : node.end_byte].decode("utf-8", "replace")
    except Exception:
        return ""


def _child_text(node: Any, field: str, blob: bytes) -> str:
    try:
        child = node.child_by_field_name(field)
    except Exception:
        child = None
    return _node_text(child, blob).strip() if child is not None else ""


def _python_top_level_symbols(blob: bytes, pack_name: str) -> list[tuple[str, int, int, str]]:
    pack, tree, _errors = parse_blob(pack_name, blob)
    del pack
    if tree is None:
        return []
    symbols: list[tuple[str, int, int, str]] = []

    def handle_assignment(node: Any) -> None:
        start = int(node.start_point.row) + 1
        end = int(node.end_point.row) + 1
        left = _child_text(node, "left", blob)
        if not left:
            # Fall back to the first named child (the assignment target).
            for sub in list(node.children):
                if sub.is_named:
                    left = _node_text(sub, blob)
                    break
        for target in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", left.split(":")[0]):
            symbols.append((target, start, end, "assignment"))

    for child in list(tree.root_node.children):
        kind = child.type
        start = int(child.start_point.row) + 1
        end = int(child.end_point.row) + 1
        if kind in {"function_definition", "class_definition"}:
            name = _child_text(child, "name", blob)
            if name:
                symbols.append((name, start, end, kind))
        elif kind in {"assignment", "annotated_assignment"}:
            handle_assignment(child)
        elif kind == "expression_statement":
            # Module-level assignments arrive wrapped in an expression node.
            for sub in list(child.children):
                if sub.type in {"assignment", "annotated_assignment"}:
                    handle_assignment(sub)
    return symbols


def _js_ts_top_level_symbols(blob: bytes, pack_name: str) -> list[tuple[str, int, int, str]]:
    pack, tree, _errors = parse_blob(pack_name, blob)
    del pack
    if tree is None:
        return []
    symbols: list[tuple[str, int, int, str]] = []

    def visit(node: Any, depth: int) -> None:
        kind = node.type
        if depth <= 4:
            name = ""
            label = ""
            if kind in {"function_declaration", "class_declaration", "generator_function_declaration"}:
                name = _child_text(node, "name", blob)
                label = kind
            elif kind == "variable_declarator":
                name = _child_text(node, "name", blob)
                label = "variable"
            elif kind == "method_definition":
                name = _child_text(node, "name", blob)
                label = kind
            if name:
                symbols.append(
                    (
                        name,
                        int(node.start_point.row) + 1,
                        int(node.end_point.row) + 1,
                        label,
                    )
                )
        for child in list(node.children):
            visit(child, depth + 1)

    visit(tree.root_node, 0)
    return symbols


def _top_level_symbols(pack_name: str, blob: bytes) -> list[tuple[str, int, int, str]]:
    if pack_name == "python":
        return _python_top_level_symbols(blob, pack_name)
    return _js_ts_top_level_symbols(blob, pack_name)


def _module_name_variants(path: str) -> list[str]:
    stem = path
    for suffix in (".py", ".pyw", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mts", ".cts", ".mjs", ".cjs"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    variants = {stem}
    dotted = stem.replace("/", ".")
    variants.add(dotted)
    if stem.endswith("/__init__"):
        variants.add(stem[: -len("/__init__")].replace("/", "."))
    if stem.endswith("/index"):
        variants.add(stem[: -len("/index")].replace("/", "."))
    parts = stem.split("/")
    # Strip a conventional leading container segment (src/, lib/, source/).
    if parts and parts[0] in {"src", "lib", "source", "sources"} and len(parts) > 1:
        stripped = "/".join(parts[1:])
        variants.add(stripped)
        variants.add(stripped.replace("/", "."))
        if stripped.endswith("/__init__"):
            variants.add(stripped[: -len("/__init__")].replace("/", "."))
    variants.add(parts[-1] if parts else stem)
    return sorted(variants)


def discover_added_source_symbols(
    repo_dir: str | pathlib.Path,
    base_sha: str,
    head_sha: str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect newly added modules and symbols under ``source_roots``.

    Uses Tree-sitter over ``base_sha..head_sha``: a symbol is newly added
    when its file is added, or its name did not exist in the base blob
    (with hunk overlap as a fast path for modified files).
    """

    cfg = _wrapped_config(config)
    source_spec = compile_pathspec(_source_roots(cfg))
    enabled = enabled_packs_for_languages(_languages(cfg))

    added_modules: set[str] = set()
    added_module_paths: list[str] = []
    added_symbols: set[str] = set()
    added_symbol_names: set[str] = set()
    symbols_by_module: dict[str, list[str]] = {}
    added_files: list[str] = []

    for pair in diff_with_renames(repo_dir, base_sha, head_sha):
        new_path = pair.new_path
        if new_path is None or not source_spec.match_file(new_path):
            continue
        pack = pack_name_for_path(new_path)
        if pack is None or pack not in enabled:
            continue
        head_blob = git_show(repo_dir, head_sha, new_path)
        if head_blob is None:
            continue
        head_symbols = _top_level_symbols(pack, head_blob)

        base_symbol_names: set[str] = set()
        if pair.status != "A" and pair.old_path is not None:
            base_blob = git_show(repo_dir, base_sha, pair.old_path)
            if base_blob is not None:
                base_symbol_names = {
                    name for name, _s, _e, _k in _top_level_symbols(pack, base_blob)
                }

        if pair.status == "A" or pair.old_path is None:
            hunks = added_or_modified_line_ranges(
                repo_dir, base_sha, None, head_sha, new_path, head_blob
            )
        else:
            try:
                hunks = added_or_modified_line_ranges(
                    repo_dir, base_sha, pair.old_path, head_sha, new_path, head_blob
                )
            except Exception:
                hunks = []

        new_for_file: list[str] = []
        module_variants = _module_name_variants(new_path)
        for name, start, end, _kind in head_symbols:
            is_new_name = name not in base_symbol_names
            in_hunk = _overlaps(start, end, hunks) if hunks else False
            if not (is_new_name or pair.status == "A" or in_hunk):
                continue
            if pair.status != "A" and base_symbol_names and not is_new_name and not in_hunk:
                continue
            # For a modified file, require a genuinely new name; a hunk
            # touching the body of a pre-existing symbol is not an addition.
            if pair.status != "A" and pair.old_path is not None and base_symbol_names \
                    and not is_new_name:
                continue
            qualified_variants = {
                f"{variant}.{name}" for variant in module_variants if variant
            }
            added_symbols.update(qualified_variants)
            added_symbols.add(name)
            added_symbol_names.add(name)
            new_for_file.append(name)

        if new_for_file or pair.status == "A":
            added_module_paths.append(new_path)
            if pair.status == "A":
                added_files.append(new_path)
            added_modules.update(module_variants)
            key = new_path
            symbols_by_module[key] = sorted(set(new_for_file))
            for variant in module_variants:
                symbols_by_module.setdefault(variant, [])
                for sym in new_for_file:
                    qualified = f"{variant}.{sym}"
                    if qualified not in symbols_by_module[variant]:
                        symbols_by_module[variant].append(qualified)

    return {
        "added_modules": sorted(added_modules),
        "added_module_paths": sorted(added_module_paths),
        "added_paths": sorted(set(added_module_paths)),
        "added_files": sorted(added_files),
        "added_symbols": sorted(added_symbols),
        "added_symbol_names": sorted(added_symbol_names),
        "symbols": sorted(added_symbols),
        "symbols_by_module": {
            key: sorted(set(values)) for key, values in sorted(symbols_by_module.items())
        },
        "modules": sorted(added_modules),
    }


# ---------------------------------------------------------------------------
# Diff-touched line computation (mutation gate scope)
# ---------------------------------------------------------------------------


def compute_diff_touched_lines(
    repo_dir: str | pathlib.Path,
    base_sha: str,
    head_sha: str,
    scope_globs: Sequence[str] | None = None,
) -> dict[str, list[int]]:
    """Return ``{path: [touched line numbers]}`` inside ``scope_globs``."""

    spec = compile_pathspec([str(g) for g in (scope_globs or []) if isinstance(g, str)]) \
        if scope_globs else None
    touched: dict[str, list[int]] = {}
    for pair in diff_with_renames(repo_dir, base_sha, head_sha):
        new_path = pair.new_path
        if new_path is None:
            continue
        if spec is not None and not spec.match_file(new_path):
            continue
        head_blob = git_show(repo_dir, head_sha, new_path)
        if head_blob is None:
            continue
        if pair.status == "A" or pair.old_path is None:
            ranges = added_or_modified_line_ranges(
                repo_dir, base_sha, None, head_sha, new_path, head_blob
            )
        else:
            ranges = added_or_modified_line_ranges(
                repo_dir, base_sha, pair.old_path, head_sha, new_path, head_blob
            )
        lines: list[int] = []
        for start, end in ranges:
            lines.extend(range(start, end + 1))
        if lines:
            touched[new_path] = sorted(set(lines))
    return touched


def _normalize_touched_lines(
    raw: Any, scope_globs: Sequence[str] | None
) -> dict[str, list[int]]:
    spec = None
    if scope_globs:
        try:
            spec = compile_pathspec([str(g) for g in scope_globs if isinstance(g, str)])
        except Exception:
            spec = None

    def accept(path: str) -> bool:
        return spec is None or spec.match_file(path)

    normalized: dict[str, list[int]] = {}
    if isinstance(raw, Mapping):
        for path, value in raw.items():
            path_str = str(path)
            if not accept(path_str):
                continue
            lines: list[int] = []
            if isinstance(value, (list, tuple, set, frozenset)):
                for item in value:
                    if isinstance(item, (list, tuple)) and len(item) == 2:
                        try:
                            lines.extend(range(int(item[0]), int(item[1]) + 1))
                        except (TypeError, ValueError):
                            continue
                    else:
                        try:
                            lines.append(int(item))  # type: ignore[arg-type]
                        except (TypeError, ValueError):
                            continue
            elif isinstance(value, int):
                lines.append(value)
            if lines:
                normalized[path_str] = sorted(set(lines))
    elif isinstance(raw, (list, tuple, set, frozenset)):
        # Accept [{"path": ..., "lines": [...]}] or bare line numbers.
        bare: list[int] = []
        for item in raw:
            if isinstance(item, Mapping):
                path = str(item.get("path") or item.get("file_path") or item.get("file") or "")
                lines_value = item.get("lines") or item.get("line_numbers") or []
                if path and accept(path):
                    sub = _normalize_touched_lines({path: lines_value}, scope_globs)
                    for key, vals in sub.items():
                        normalized.setdefault(key, [])
                        normalized[key].extend(vals)
                elif isinstance(item.get("line"), int):
                    bare.append(int(item["line"]))
            else:
                try:
                    bare.append(int(item))  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    continue
        if bare:
            normalized[""] = sorted(set(bare))
    elif isinstance(raw, int):
        normalized[""] = [raw]
    for key in list(normalized):
        normalized[key] = sorted(set(normalized[key]))
    return normalized


# ---------------------------------------------------------------------------
# Reverse-Classical evaluation
# ---------------------------------------------------------------------------


def _normalize_rows(source: Any) -> list[dict[str, Any]]:
    if source is None:
        return []
    if isinstance(source, (str, bytes, pathlib.Path)):
        return parse_junit_xml(source)
    if isinstance(source, Mapping):
        # Testsuit wrapper {"testcases": [...]} or a single row.
        if "testcases" in source:
            return _normalize_rows(source["testcases"])
        return [_normalize_row(dict(source))]
    if isinstance(source, (list, tuple)):
        return [_normalize_row(dict(item)) for item in source if isinstance(item, Mapping)]
    return []


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    status_raw = str(row.get("status") or "").strip().lower()
    if status_raw in {"fail", "failure", "failed"}:
        status = "failed"
    elif status_raw in {"error", "errors"}:
        status = "error"
    elif status_raw in {"skip", "skipped"}:
        status = "skipped"
    elif status_raw in {"pass", "passed", "success"}:
        status = "passed"
    else:
        # Infer from legacy fields.
        if row.get("failure") or row.get("failed"):
            status = "failed"
        elif row.get("error") or row.get("error_type"):
            status = "error"
        elif row.get("skipped"):
            status = "skipped"
        else:
            status = status_raw or "passed"
    name = str(row.get("name") or "")
    base_name = str(row.get("base_name") or name.split("[", 1)[0])
    return {
        "classname": str(row.get("classname") or row.get("class_name") or ""),
        "name": name,
        "base_name": base_name,
        "status": status,
        "message": str(row.get("message") or row.get("error_message") or ""),
        "error_type": str(row.get("error_type") or row.get("type") or ""),
        "file": str(row.get("file") or row.get("file_path") or row.get("path") or ""),
        "line": str(row.get("line") or ""),
    }


def _added_test_identifiers(added_tests: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if added_tests is None:
        return normalized
    if isinstance(added_tests, Mapping):
        # {symbol: ...} or a single discovery row.
        if "symbol" in added_tests or "name" in added_tests:
            return _added_test_identifiers([added_tests])
        for key in added_tests.keys():
            normalized.append(
                {"symbol": str(key), "base_name": _base_name_of_symbol(str(key)), "path": ""}
            )
        return normalized
    if isinstance(added_tests, (list, tuple, set, frozenset)):
        for item in added_tests:
            if isinstance(item, TestSymbolInfo):
                normalized.append(
                    {
                        "symbol": item.symbol,
                        "base_name": _base_name_of_symbol(item.symbol),
                        "path": "",
                        "start_line": item.start_line,
                        "end_line": item.end_line,
                    }
                )
            elif isinstance(item, Mapping):
                symbol = str(
                    item.get("symbol")
                    or item.get("name")
                    or item.get("test_id")
                    or item.get("id")
                    or ""
                )
                if not symbol:
                    continue
                normalized.append(
                    {
                        "symbol": symbol,
                        "base_name": str(
                            item.get("base_name") or _base_name_of_symbol(symbol)
                        ),
                        "path": str(item.get("path") or item.get("file_path") or ""),
                        "start_line": item.get("start_line"),
                        "end_line": item.get("end_line"),
                    }
                )
            elif isinstance(item, str):
                normalized.append(
                    {"symbol": item, "base_name": _base_name_of_symbol(item), "path": ""}
                )
        # De-duplicate by (path, symbol) preserving order.
        seen: set[tuple[str, str]] = set()
        unique: list[dict[str, Any]] = []
        for entry in normalized:
            key = (entry["path"], entry["symbol"])
            if key in seen:
                continue
            seen.add(key)
            unique.append(entry)
        return unique
    return normalized


_SOURCE_FILE_SUFFIX_RE = re.compile(
    r"\.(?:py|pyw|pyi|ts|tsx|js|jsx|mts|cts|mjs|cjs)$", re.IGNORECASE
)


def _canonical_module_dotted(raw: Any) -> str:
    """Normalize a file path or classname into a lowercase dotted module name."""

    text = str(raw or "").strip().split("[", 1)[0]
    if not text:
        return ""
    text = text.replace("::", ".").replace("\\", "/")
    text = re.sub(r"^\./+", "", text)
    text = _SOURCE_FILE_SUFFIX_RE.sub("", text)
    text = text.replace("/", ".")
    text = re.sub(r"[^A-Za-z0-9_.]+", ".", text)
    return text.strip(".").lower()


def _modules_align(row_value: Any, added_path: Any) -> bool:
    """Compare row classname/file metadata with an added test file path."""

    row_mod = _canonical_module_dotted(row_value)
    added_mod = _canonical_module_dotted(added_path)
    if not row_mod or not added_mod:
        return False
    if row_mod == added_mod:
        return True
    if row_mod.startswith(added_mod + ".") or added_mod.startswith(row_mod + "."):
        return True
    if row_mod.endswith("." + added_mod) or added_mod.endswith("." + row_mod):
        return True
    return False


def _row_matches_added(row: Mapping[str, Any], added: Mapping[str, Any]) -> bool:
    row_base = str(row.get("base_name") or _base_name_of_symbol(str(row.get("name") or "")))
    added_base = str(added.get("base_name") or _base_name_of_symbol(str(added.get("symbol") or "")))
    if not row_base or not added_base or row_base != added_base:
        return False
    symbol = str(added.get("symbol") or "")
    classname = str(row.get("classname") or "")
    row_file = str(row.get("file") or "")
    # Class-qualified symbols ("TestCalc.test_add") should match a classname
    # ending with the class segment when a classname is present.
    if "." in symbol and classname:
        class_part = symbol.rsplit(".", 1)[0].rsplit(".", 1)[-1]
        class_segments = {segment for segment in classname.replace("::", ".").split(".") if segment}
        if class_part and class_part not in class_segments:
            # Still accept an exact symbol suffix match (classname may be a
            # full module path that ends with the class).
            if not classname.replace("::", ".").endswith(symbol):
                return False
    path = str(added.get("path") or added.get("file_path") or "")
    if path:
        if row_file and not _modules_align(row_file, path):
            return False
        if classname and not _modules_align(classname, path):
            return False
    return True


def _collection_error_entries(rc_rows: list[dict[str, Any]], explicit: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for row in rc_rows:
        error_type = str(row.get("error_type") or "")
        message = str(row.get("message") or "")
        if row.get("status") == "error" and (
            error_type in _COLLECTION_ERROR_TYPES
            or "ImportError" in message
            or "ModuleNotFoundError" in message
            or "No module named" in message
        ):
            entries.append(
                {
                    "classname": row.get("classname", ""),
                    "name": row.get("name", ""),
                    "message": message,
                    "error_type": error_type or "ImportError",
                    "source": "rc_junit",
                }
            )
    if explicit is not None:
        raw_items = explicit if isinstance(explicit, (list, tuple, set)) else [explicit]
        for item in raw_items:
            if isinstance(item, Mapping):
                entries.append(
                    {
                        "classname": str(item.get("classname") or ""),
                        "name": str(item.get("name") or item.get("module") or ""),
                        "message": str(item.get("message") or item),
                        "error_type": str(item.get("error_type") or item.get("type") or "ImportError"),
                        "source": "explicit",
                    }
                )
            else:
                entries.append(
                    {
                        "classname": "",
                        "name": "",
                        "message": str(item),
                        "error_type": "ImportError",
                        "source": "explicit",
                    }
                )
    return entries


def _added_source_token_sets(added_source_symbols: Any) -> tuple[set[str], set[str]]:
    modules: set[str] = set()
    symbols: set[str] = set()
    if isinstance(added_source_symbols, Mapping):
        for key in ("added_modules", "modules", "added_module_paths", "added_paths", "added_files"):
            values = added_source_symbols.get(key) or []
            if isinstance(values, (list, tuple, set)):
                for value in values:
                    modules.add(str(value))
                    modules.update(_module_name_variants(str(value)))
        for key in ("added_symbols", "symbols", "added_symbol_names"):
            values = added_source_symbols.get(key) or []
            if isinstance(values, (list, tuple, set)):
                for value in values:
                    symbols.add(str(value))
        by_module = added_source_symbols.get("symbols_by_module")
        if isinstance(by_module, Mapping):
            for module_name, values in by_module.items():
                modules.add(str(module_name))
                if isinstance(values, (list, tuple, set)):
                    for value in values:
                        symbols.add(str(value))
    elif isinstance(added_source_symbols, (list, tuple, set, frozenset)):
        for value in added_source_symbols:
            symbols.add(str(value))
            modules.add(str(value))
    elif isinstance(added_source_symbols, str):
        symbols.add(added_source_symbols)
        modules.add(added_source_symbols)
    return modules, symbols


def _token_candidate_match(token: str, candidate: str) -> bool:
    """Strict exact or dotted-segment boundary match (never bare substring)."""

    if not token or not candidate:
        return False
    left = token.replace("/", ".").strip(".")
    right = candidate.replace("/", ".").strip(".")
    if not left or not right:
        return False
    if left == right:
        return True
    if left.endswith("." + right) or right.endswith("." + left):
        return True
    if left.startswith(right + ".") or right.startswith(left + "."):
        return True
    return False


def _collection_error_is_counted(
    entry: Mapping[str, Any], modules: set[str], symbols: set[str]
) -> bool:
    haystack = " ".join(
        str(entry.get(key) or "") for key in ("message", "error_type", "name", "classname")
    )
    if not haystack.strip():
        return False
    tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", haystack))
    # Also consider slash paths mentioned in the message.
    for path_token in re.findall(r"[^\s'\"]+\.(?:py|ts|tsx|js|jsx)", haystack):
        tokens.add(path_token)
        tokens.update(_module_name_variants(path_token))
    known = modules | symbols
    for token in tokens:
        if token in known:
            return True
        for candidate in known:
            if _token_candidate_match(token, candidate):
                return True
    # Bare symbol names count only as whole words.
    for symbol in symbols:
        bare = symbol.rsplit(".", 1)[-1]
        if bare and re.search(rf"\b{re.escape(bare)}\b", haystack):
            # Require the error to be import-flavoured for bare-name hits.
            if "import" in haystack.lower() or "module" in haystack.lower() or "cannot import" in haystack.lower():
                return True
    return False


def _collection_error_entry_tokens(entry: Mapping[str, Any]) -> set[str]:
    tokens: set[str] = set()
    for field in ("classname", "name"):
        raw = str(entry.get(field) or "").strip()
        if raw:
            tokens.add(raw)
            canonical = _canonical_module_dotted(raw)
            if canonical:
                tokens.add(canonical)
    message = str(entry.get("message") or "")
    for path_token in re.findall(r"[^\s'\":]+\.(?:py|ts|tsx|js|jsx)", message):
        tokens.add(path_token)
    for module_token in re.findall(
        r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+", message
    ):
        tokens.add(module_token)
    return tokens


def _test_file_imports_added_symbol(
    added_path: str,
    *,
    added_modules: set[str],
    added_symbols: set[str],
    repo_dir: Any,
    head_sha: str | None,
) -> bool:
    if repo_dir is None or not head_sha or not added_path:
        return False
    try:
        blob = git_show(repo_dir, head_sha, added_path)
    except Exception:
        return False
    if blob is None:
        return False
    try:
        text = blob.decode("utf-8", "replace") if isinstance(blob, (bytes, bytearray)) else str(blob)
    except Exception:
        return False
    import_lines = [
        line
        for line in text.splitlines()
        if re.match(r"\s*(?:from\s+\S+\s+import\b|import\s+)", line)
    ]
    if not import_lines:
        return False
    imports_text = "\n".join(import_lines)
    for symbol in added_symbols:
        bare = symbol.rsplit(".", 1)[-1]
        if bare and re.search(rf"\b{re.escape(bare)}\b", imports_text):
            return True
    for module in added_modules:
        if not module:
            continue
        candidates = {module, module.replace("/", ".").strip(".")}
        for candidate in candidates:
            if candidate and re.search(
                rf"(?<![A-Za-z0-9_.]){re.escape(candidate)}(?![A-Za-z0-9_])",
                imports_text,
            ):
                return True
    return False


def _collection_error_applies_to_added_test(
    entry: Mapping[str, Any],
    added: Mapping[str, Any],
    *,
    added_modules: set[str],
    added_symbols: set[str],
    repo_dir: Any = None,
    head_sha: str | None = None,
) -> bool:
    added_path = str(added.get("path") or added.get("file_path") or "")
    if not added_path:
        # Without file metadata the per-file boundary cannot be narrowed;
        # preserve symbol-only callers while rc rows still take precedence.
        return True
    for token in _collection_error_entry_tokens(entry):
        canonical = _canonical_module_dotted(token)
        if canonical and _modules_align(canonical, added_path):
            return True
    return _test_file_imports_added_symbol(
        added_path,
        added_modules=added_modules,
        added_symbols=added_symbols,
        repo_dir=repo_dir,
        head_sha=head_sha,
    )


def evaluate_reverse_classical(
    head_rows: Any = None,
    rc_rows: Any = None,
    added_tests: Any = None,
    *,
    change_type: str = "feature",
    added_source_symbols: Any = None,
    collection_errors: Any = None,
    repo_dir: Any = None,
    base_sha: str | None = None,
    head_sha: str | None = None,
    config: Mapping[str, Any] | None = None,
    head_junit: Any = None,
    rc_junit: Any = None,
    head_passed: bool | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run head-pass + per-function Reverse-Classical reconciliation.

    Positional arguments are ``(head_rows, rc_rows, added_tests)`` where
    the row arguments may be parsed JUnit row lists, XML text/bytes, or
    paths. Keyword aliases ``head_junit`` / ``rc_junit`` are accepted.
    """

    if head_rows is None and head_junit is not None:
        head_rows = head_junit
    if rc_rows is None and rc_junit is not None:
        rc_rows = rc_junit
    if head_rows is None and "head" in kwargs:
        head_rows = kwargs.pop("head")
    if rc_rows is None and "rc" in kwargs:
        rc_rows = kwargs.pop("rc")
    if added_tests is None and "added" in kwargs:
        added_tests = kwargs.pop("added")
    for alias in ("added_test_functions", "added_test_symbols", "added_symbols", "tests"):
        if added_tests is None and alias in kwargs:
            added_tests = kwargs.pop(alias)
    for alias in ("added_sources", "source_symbols", "new_source_symbols"):
        if added_source_symbols is None and alias in kwargs:
            added_source_symbols = kwargs.pop(alias)
    if change_type == "feature" and isinstance(kwargs.get("changeType"), str):
        change_type = str(kwargs.pop("changeType"))
    if config is None and isinstance(kwargs.get("unit_tests_cfg"), Mapping):
        config = kwargs.pop("unit_tests_cfg")
    if head_passed is None and isinstance(kwargs.get("head_ok"), bool):
        head_passed = kwargs.pop("head_ok")

    # Config kill-switch (unit_tests.reverse_classical_enabled: false).
    cfg_mapping: Mapping[str, Any] = config if isinstance(config, Mapping) else {}
    unit_cfg = cfg_mapping.get("unit_tests") if isinstance(cfg_mapping, Mapping) else None
    if isinstance(unit_cfg, Mapping) and unit_cfg.get("reverse_classical_enabled") is False:
        return {
            "status": "NOT_RUN",
            "passed": True,
            "blocking": False,
            "violations": [],
            "failure_codes": [],
            "head_unit_tests_passed": None,
            "masked_tests": [],
            "satisfied_tests": [],
            "added_tests": [],
            "collection_errors": [],
            "collection_errors_counted": 0,
            "change_type": change_type,
        }

    if added_tests is None and repo_dir is not None and base_sha and head_sha:
        added_tests = discover_added_or_modified_tests(repo_dir, base_sha, head_sha, config)
        if added_source_symbols is None:
            added_source_symbols = discover_added_source_symbols(
                repo_dir, base_sha, head_sha, config
            )

    head_list = _normalize_rows(head_rows)
    rc_list = _normalize_rows(rc_rows)
    added = _added_test_identifiers(added_tests)

    violations: list[dict[str, Any]] = []

    # Step A -- head unit tests must pass (missing/unparseable fails closed).
    if head_passed is not None:
        head_ok = bool(head_passed)
    else:
        head_ok = bool(head_list) and all(
            str(row.get("status")) == "passed" for row in head_list
        )
    if not head_ok:
        violations.append(
            {
                "code": "HEAD_UNIT_TESTS_FAILED",
                "message": "head_sha unit tests did not all pass",
                "path": "",
            }
        )

    # Feature Import Collection Rule.
    collection_entries = _collection_error_entries(rc_list, collection_errors)
    modules, symbols = _added_source_token_sets(added_source_symbols)
    counted_errors: list[dict[str, Any]] = []
    uncounted_errors: list[dict[str, Any]] = []
    for entry in collection_entries:
        entry_type = str(entry.get("error_type") or "")
        if entry_type not in _COLLECTION_ERROR_TYPES and "Import" not in str(entry.get("message") or ""):
            continue
        if change_type == "feature" and _collection_error_is_counted(entry, modules, symbols):
            counted_errors.append(dict(entry))
        else:
            uncounted_errors.append(dict(entry))
            violations.append(
                {
                    "code": "COLLECTION_ERROR_NOT_COUNTED",
                    "message": (
                        "import/collection error does not reference a newly added "
                        "module/symbol in base_sha..head_sha (or change_type is not feature)"
                    ),
                    "path": str(entry.get("classname") or entry.get("name") or ""),
                }
            )

    # Step B -- every added/modified test needs >=1 failing row on base.
    satisfied: list[str] = []
    masked: list[str] = []
    for entry in added:
        symbol = str(entry.get("symbol") or "")
        matching = [row for row in rc_list if _row_matches_added(row, entry)]
        failing = [
            row
            for row in matching
            if str(row.get("status")) in {"failed", "error"}
            and str(row.get("error_type") or "") not in _COLLECTION_ERROR_TYPES
        ]
        # Collection-error rows for this exact function also count only when
        # this specific row was counted under the Feature Import Collection Rule.
        failing += [
            row
            for row in matching
            if str(row.get("status")) == "error"
            and str(row.get("error_type") or "") in _COLLECTION_ERROR_TYPES
            and change_type == "feature"
            and bool(counted_errors)
            and _collection_error_is_counted(
                {
                    "classname": str(row.get("classname") or ""),
                    "name": str(row.get("name") or ""),
                    "message": str(row.get("message") or ""),
                    "error_type": str(row.get("error_type") or ""),
                },
                modules,
                symbols,
            )
        ]
        if failing:
            satisfied.append(symbol)
            continue
        if not matching and counted_errors:
            excused = any(
                _collection_error_applies_to_added_test(
                    counted_entry,
                    entry,
                    added_modules=modules,
                    added_symbols=symbols,
                    repo_dir=repo_dir,
                    head_sha=head_sha,
                )
                for counted_entry in counted_errors
            )
            if excused:
                satisfied.append(symbol)
                continue
        reason = (
            "no rc-image testcase row found"
            if not matching
            else "all rc-image testcase rows passed on base_sha (masked/vacuous)"
        )
        masked.append(symbol)
        violations.append(
            {
                "code": "REVERSE_CLASSICAL_MASKED_TEST",
                "message": f"added/modified test {symbol!r}: {reason}",
                "path": str(entry.get("path") or ""),
                "symbol": symbol,
            }
        )

    failure_codes = sorted({str(v.get("code")) for v in violations})
    passed = not violations
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "blocking": True,
        "violations": violations,
        "failure_codes": failure_codes,
        "head_unit_tests_passed": head_ok,
        "added_tests": [str(e.get("symbol")) for e in added],
        "satisfied_tests": satisfied,
        "masked_tests": masked,
        "collection_errors": uncounted_errors,
        "collection_errors_counted": len(counted_errors),
        "counted_collection_errors": counted_errors,
        "change_type": change_type,
    }


# ---------------------------------------------------------------------------
# Mutation gate evaluation
# ---------------------------------------------------------------------------


def _default_mutmut_runner(cmd: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            cmd, capture_output=True, text=True, timeout=600, check=False
        )
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "returncode": 1,
            "stdout": "",
            "stderr": str(exc),
        }
    payload: dict[str, Any] = {
        "returncode": completed.returncode,
        "stdout": stdout,
        "stderr": stderr,
    }
    counts = _parse_mutmut_text_counts(stdout) or _parse_mutmut_text_counts(stderr)
    if counts is not None:
        payload.update(counts)
    return payload


def _call_mutation_runner(
    runner: Callable[..., Any] | None,
    cmd: list[str],
    *,
    scope_globs: list[str],
    touched_lines: dict[str, list[int]],
) -> Any:
    effective = runner or _default_mutmut_runner
    attempts: list[Callable[[], Any]] = [
        lambda: effective(cmd),  # type: ignore[operator]
        lambda: effective(cmd=cmd, scope_globs=scope_globs, touched_lines=touched_lines),  # type: ignore[operator]
        lambda: effective(scope_globs, touched_lines),  # type: ignore[operator]
        lambda: effective(),  # type: ignore[operator]
    ]
    last_exc: Exception | None = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    return None  # pragma: no cover


def _parse_mutmut_text_counts(text: str) -> dict[str, int] | None:
    """Parse common real ``mutmut run`` / ``mutmut results`` text output formats."""

    if not isinstance(text, str) or not text.strip():
        return None
    killed_m = re.search(r"🎉\ufe0f?\s*(\d+)", text)
    survived_m = re.search(r"🙁\ufe0f?\s*(\d+)", text)
    timeout_m = re.search(r"(?:⏰|⏱|⌛)\ufe0f?\s*(\d+)", text)
    suspicious_m = re.search(r"🤔\ufe0f?\s*(\d+)", text)
    if killed_m or survived_m:
        return {
            "killed": int(killed_m.group(1)) if killed_m else 0,
            "survived": int(survived_m.group(1)) if survived_m else 0,
            "timeout": int(timeout_m.group(1)) if timeout_m else 0,
            "suspicious": int(suspicious_m.group(1)) if suspicious_m else 0,
        }

    header_patterns = {
        "killed": r"(?im)^\s*(?:-+\s*)?Killed\s*\((\d+)\)",
        "survived": r"(?im)^\s*(?:-+\s*)?Survived\s*\((\d+)\)",
        "timeout": r"(?im)^\s*(?:-+\s*)?(?:Timed\s+out|Timeout)\s*\((\d+)\)",
        "suspicious": r"(?im)^\s*(?:-+\s*)?Suspicious\s*\((\d+)\)",
    }
    header_counts: dict[str, int | None] = {}
    for key, pattern in header_patterns.items():
        match = re.search(pattern, text)
        header_counts[key] = int(match.group(1)) if match else None
    if any(value is not None for value in header_counts.values()):
        return {
            key: int(value or 0) for key, value in header_counts.items()
        }

    label_counts: dict[str, int] = {}
    label_re = re.compile(
        r"(?i)(?<![A-Za-z0-9_])"
        r"(killed|survived|timed\s+out|timeout|suspicious)"
        r"\s*[:=]\s*(\d+)\b"
    )
    for match in label_re.finditer(text):
        key = re.sub(r"\s+", " ", match.group(1).lower())
        key = "timeout" if key in {"timed out", "timeout"} else key
        label_counts[key] = int(match.group(2))
    if not label_counts:
        line_re = re.compile(
            r"(?im)^\s*(killed|survived|timed\s+out|timeout|suspicious)\s+(\d+)\b"
        )
        for match in line_re.finditer(text):
            key = re.sub(r"\s+", " ", match.group(1).lower())
            key = "timeout" if key in {"timed out", "timeout"} else key
            label_counts[key] = int(match.group(2))
    if label_counts:
        return {
            key: int(label_counts.get(key, 0))
            for key in ("killed", "survived", "timeout", "suspicious")
        }
    if re.search(r"(?i)\b(?:total|mutants)\s*[:=]\s*0\b", text) or re.search(
        r"(?i)\b0\s+mutants?\b", text
    ):
        return {"killed": 0, "survived": 0, "timeout": 0, "suspicious": 0}
    return None


def _mutation_result_details(
    result: Any, touched_lines: Mapping[str, list[int]]
) -> dict[str, Any]:
    def _ok(
        ratio: float, killed: int, survived: int, *, recognized: bool = True, error: bool = False
    ) -> dict[str, Any]:
        return {
            "ratio": float(ratio),
            "killed": int(killed),
            "survived": int(survived),
            "recognized": recognized,
            "runner_error": error,
        }

    def _fail(killed: int = 0, survived: int = 1) -> dict[str, Any]:
        return _ok(0.0, killed, survived, recognized=False, error=True)

    if isinstance(result, Mapping):
        rc = result.get("returncode", result.get("return_code"))
        rc_error = isinstance(rc, (int, float)) and not isinstance(rc, bool) and rc != 0
        if isinstance(rc, bool) and rc:
            rc_error = True

        if "diff_kill_ratio" in result or "kill_ratio" in result:
            ratio_key = "diff_kill_ratio" if "diff_kill_ratio" in result else "kill_ratio"
            try:
                ratio = float(result[ratio_key])  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return _fail()
            killed_raw = result.get("killed", result.get("kill_count", 0))
            survived_raw = result.get("survived", result.get("survive_count", 0))
            try:
                killed_i = int(killed_raw)  # type: ignore[arg-type]
                survived_i = int(survived_raw)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                killed_i, survived_i = 0, 0
            if rc_error:
                return _fail(killed_i, survived_i)
            return _ok(ratio, killed_i, survived_i)

        mutants = None
        for list_key in ("mutants", "results", "tests"):
            if isinstance(result.get(list_key), (list, tuple)):
                mutants = list(result[list_key])
                break
        if mutants is not None:
            parsed_list = _mutation_result_details(mutants, touched_lines)
            if rc_error:
                return _fail(parsed_list["killed"], parsed_list["survived"])
            return parsed_list

        count_keys = (
            "killed",
            "kill_count",
            "survived",
            "survive_count",
            "timeout",
            "timed_out",
            "suspicious",
            "total",
            "mutants_total",
        )
        if any(key in result for key in count_keys):
            killed_raw = result.get("killed", result.get("kill_count", 0))
            survived_raw = result.get("survived", result.get("survive_count", 0))
            timeout_raw = result.get("timeout", result.get("timed_out", 0))
            suspicious_raw = result.get("suspicious", 0)
            try:
                killed_i = int(killed_raw or 0)  # type: ignore[arg-type]
                survived_i = int(survived_raw or 0)  # type: ignore[arg-type]
                timeout_i = int(timeout_raw or 0)  # type: ignore[arg-type]
                suspicious_i = int(suspicious_raw or 0)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return _fail()
            total_raw = result.get("total", result.get("mutants_total"))
            total_i: int | None = None
            if isinstance(total_raw, (int, float)) and not isinstance(total_raw, bool):
                total_i = int(total_raw)
            if (
                killed_i + survived_i + timeout_i + suspicious_i == 0
                and total_i is not None
                and total_i > 0
            ):
                survived_i = max(0, total_i - killed_i - timeout_i - suspicious_i)
            if rc_error:
                return _fail(killed_i, survived_i)
            denom = killed_i + survived_i
            explicit_zero = total_i == 0 or any(
                key in result
                for key in ("killed", "kill_count", "survived", "survive_count")
            ) and denom == 0
            if denom > 0:
                return _ok(killed_i / denom, killed_i, survived_i)
            if timeout_i + suspicious_i > 0:
                return _ok(0.0, killed_i, survived_i)
            if explicit_zero:
                return _ok(1.0, killed_i, survived_i)
            return _fail(killed_i, survived_i)

        stdout = result.get("stdout")
        stderr = result.get("stderr")
        if isinstance(stdout, str) or isinstance(stderr, str):
            text = stdout if isinstance(stdout, str) else ""
            if text:
                ratio_match = re.search(
                    r"diff_kill_ratio[\"']?\s*[:=]\s*([0-9]*\.?[0-9]+)", text
                )
                if ratio_match and not rc_error:
                    return _ok(float(ratio_match.group(1)), 0, 0)
            counts = _parse_mutmut_text_counts(text)
            if counts is None and not text.strip() and isinstance(stderr, str):
                counts = _parse_mutmut_text_counts(stderr)
            if counts is not None:
                killed_i = counts["killed"]
                survived_i = counts["survived"]
                if rc_error:
                    return _fail(killed_i, survived_i)
                denom = killed_i + survived_i
                if denom > 0:
                    ratio = killed_i / denom
                    return _ok(ratio, killed_i, survived_i)
                if counts.get("timeout", 0) + counts.get("suspicious", 0) > 0:
                    return _ok(0.0, killed_i, survived_i)
                return _ok(1.0, killed_i, survived_i)
            return _fail()

        if rc_error:
            return _fail()
        return _fail()

    if isinstance(result, (list, tuple)):
        killed = 0
        survived = 0
        recognized_items = 0
        filtered_items = 0
        for item in result:
            if not isinstance(item, Mapping):
                continue
            path = str(item.get("path") or item.get("file") or item.get("file_path") or "")
            line_value = item.get("line") or item.get("line_number") or item.get("lineno")
            if touched_lines and path:
                allowed = touched_lines.get(path)
                if allowed is None:
                    continue
                try:
                    if line_value is not None and int(line_value) not in allowed:  # type: ignore[arg-type]
                        continue
                except (TypeError, ValueError):
                    pass
            elif touched_lines and line_value is not None:
                try:
                    wanted = int(line_value)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    wanted = None
                if wanted is not None and not any(
                    wanted in lines for lines in touched_lines.values()
                ):
                    continue
            filtered_items += 1
            status = str(item.get("status") or item.get("result") or "").strip().lower()
            if status in {"killed", "kill", "passed", "detected"}:
                killed += 1
                recognized_items += 1
            elif status in {
                "survived",
                "survive",
                "undetected",
                "failed",
                "timeout",
                "timed_out",
                "timedout",
                "suspicious",
            }:
                survived += 1
                recognized_items += 1
        if filtered_items == 0:
            touched_empty = not touched_lines or all(
                not lines for lines in touched_lines.values()
            )
            if touched_empty:
                return _ok(1.0, 0, 0)
            if result:
                # Mutants existed only outside the diff-scoped touched lines.
                return _ok(1.0, 0, 0)
            return _fail()
        if recognized_items == 0:
            return _fail()
        denom = killed + survived
        if denom == 0:
            return _ok(1.0, 0, 0)
        return _ok(killed / denom, killed, survived)

    if hasattr(result, "stdout"):
        return _mutation_result_details(
            {
                "returncode": getattr(result, "returncode", 0),
                "stdout": str(getattr(result, "stdout") or ""),
                "stderr": str(getattr(result, "stderr") or ""),
            },
            touched_lines,
        )
    if isinstance(result, (int, float)) and not isinstance(result, bool):
        return _ok(float(result), 0, 0)
    return _fail()


def _mutation_ratio_from_result(
    result: Any, touched_lines: Mapping[str, list[int]]
) -> tuple[float, int, int]:
    """Return ``(diff_kill_ratio, killed, survived)`` from varied runner shapes."""

    details = _mutation_result_details(result, touched_lines)
    return details["ratio"], details["killed"], details["survived"]


def evaluate_mutation_gate(
    mutation_cfg: Mapping[str, Any] | None = None,
    runner: Callable[..., Any] | None = None,
    *,
    repo_dir: Any = None,
    base_sha: str | None = None,
    head_sha: str | None = None,
    config: Mapping[str, Any] | None = None,
    diff_touched_lines: Any = None,
    touched_lines: Any = None,
    scope_globs: Sequence[str] | None = None,
    image: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate the optional diff-scoped ``mutmut`` hygiene gate.

    ``mutation_cfg`` is the ``unit_tests.mutation_gate`` mapping (a full
    config containing it is also accepted). Disabled gates return the
    exact ``NOT_RUN`` shape; non-``mutmut`` tools fail closed with
    ``UNSUPPORTED_CAPABILITY``.
    """

    if callable(mutation_cfg) and runner is None:
        runner = mutation_cfg  # type: ignore[assignment]
        mutation_cfg = None
    cfg: Mapping[str, Any] = mutation_cfg if isinstance(mutation_cfg, Mapping) else {}
    if cfg and isinstance(cfg.get("unit_tests"), Mapping):
        nested = cfg["unit_tests"].get("mutation_gate")  # type: ignore[union-attr]
        cfg = nested if isinstance(nested, Mapping) else {}
    elif isinstance(config, Mapping):
        unit = config.get("unit_tests")
        if isinstance(unit, Mapping) and isinstance(unit.get("mutation_gate"), Mapping):
            cfg = unit["mutation_gate"]  # type: ignore[assignment]
    if "mutation_gate" in kwargs and isinstance(kwargs["mutation_gate"], Mapping):
        cfg = kwargs.pop("mutation_gate")
    if runner is None and callable(kwargs.get("mutmut_runner")):
        runner = kwargs.pop("mutmut_runner")
    if runner is None and callable(kwargs.get("executor")):
        runner = kwargs.pop("executor")

    if cfg.get("enabled") is not True:
        # Treat an explicit enabled:false (and a missing gate) as NOT_RUN.
        return {"status": "NOT_RUN", "blocking": False, "passed": True}

    tool = str(cfg.get("tool") or "mutmut")
    if tool != "mutmut":
        return {
            "status": "FAIL",
            "passed": False,
            "blocking": True,
            "violations": [
                {
                    "code": "UNSUPPORTED_CAPABILITY",
                    "message": f"mutation tool {tool!r} is a Phase-2 capability and fails closed in v1.0",
                    "path": "",
                }
            ],
            "failure_codes": ["UNSUPPORTED_CAPABILITY"],
            "diff_kill_ratio": None,
            "tool": tool,
        }

    effective_scope: list[str] = []
    for source in (scope_globs, cfg.get("scope_globs"), cfg.get("scope")):
        if source:
            effective_scope = [str(g) for g in source if isinstance(g, str)]  # type: ignore[union-attr]
            break

    raw_touched = diff_touched_lines if diff_touched_lines is not None else touched_lines
    if raw_touched is None and repo_dir is not None and base_sha and head_sha:
        touched = compute_diff_touched_lines(repo_dir, base_sha, head_sha, effective_scope)
    else:
        touched = _normalize_touched_lines(raw_touched, effective_scope or None)

    cmd: list[str] = ["docker", "run", "--rm", "--network=none"]
    if image:
        cmd.append(str(image))
    cmd.extend(["mutmut", "run"])

    runner_result = _call_mutation_runner(
        runner, cmd, scope_globs=effective_scope, touched_lines=touched
    )
    details = _mutation_result_details(runner_result, touched)
    ratio = details["ratio"]
    killed = details["killed"]
    survived = details["survived"]
    runner_failed = bool(details.get("runner_error")) or not bool(
        details.get("recognized", False)
    )

    threshold_raw = cfg.get("min_diff_kill_ratio", cfg.get("min_kill_ratio", 0.80))
    try:
        threshold = float(threshold_raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        threshold = 0.80
    blocking_flag = cfg.get("blocking") is True

    violations: list[dict[str, Any]] = []
    if runner_failed:
        violations.append(
            {
                "code": "MUTATION_RUNNER_ERROR",
                "message": "mutmut runner produced an unrecognized, empty, or errored payload",
                "path": "",
            }
        )
        violations.append(
            {
                "code": "MUTATION_KILL_RATIO_BELOW_THRESHOLD",
                "message": (
                    f"diff kill ratio {ratio:.4f} is below threshold {threshold:.4f} "
                    "(mutmut runner failed closed)"
                ),
                "path": "",
            }
        )
        below = True
    else:
        below = ratio < threshold
        if below:
            violations.append(
                {
                    "code": "MUTATION_KILL_RATIO_BELOW_THRESHOLD",
                    "message": (
                        f"diff kill ratio {ratio:.4f} is below threshold {threshold:.4f}"
                    ),
                    "path": "",
                }
            )

    passed = (not below) or (not blocking_flag)
    status = "PASS" if not below else ("FAIL" if blocking_flag else "FLAGGED")
    return {
        "status": status,
        "passed": passed,
        "blocking": blocking_flag if below else False,
        "violations": violations,
        "failure_codes": sorted({str(v["code"]) for v in violations}),
        "diff_kill_ratio": ratio,
        "kill_ratio": ratio,
        "min_diff_kill_ratio": threshold,
        "killed": killed,
        "survived": survived,
        "runner_error": runner_failed,
        "tool": tool,
        "scope_globs": effective_scope,
        "touched_lines": {k: list(v) for k, v in touched.items()},
        "command": cmd,
    }


# Friendly aliases for callers using gate-suffixed names.
evaluate_reverse_classical_gate = evaluate_reverse_classical
evaluate_mutation_testing_gate = evaluate_mutation_gate
