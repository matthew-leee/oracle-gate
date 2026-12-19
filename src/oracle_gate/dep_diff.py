"""Deterministic manifest/lockfile dependency diff over Git blobs.

Implements SPEC.md §1.4.1(6): the Private Case File and Auditor Context Pack
receive a deterministic list of dependency additions/removals/changes plus
``conftest.py`` diff flags.  Parsing is purely read-only over Git blobs; no
repository code is ever executed.
"""

from __future__ import annotations

import json
import pathlib
import re
import tomllib
from typing import Any

from .locked_paths import diff_tree, git_show
from .yaml_io import StrictLoadError, load_yaml_text

MANIFEST_NAMES: frozenset[str] = frozenset(
    {
        "package.json",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "pyproject.toml",
        "poetry.lock",
        "uv.lock",
        "Cargo.toml",
        "Cargo.lock",
        "go.mod",
        "go.sum",
    }
)

_REQUIREMENTS_RE = re.compile(r"^requirements.*\.txt$")
_REQUIREMENT_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)")
_YARN_HEADER_RE = re.compile(r'^"?([^@"\s]+)@([^:"]+)"?:\s*$')
_YARN_VERSION_RE = re.compile(r'^\s+version\s+"?([^"\s]+)"?\s*$')
_PNPM_KEY_RE = re.compile(r"^/?((?:@[^/@]+/)?[^@/]+)@([^()/]+)")


def _basename(path: str) -> str:
    return pathlib.PurePosixPath(path).name


def is_manifest_path(path: str) -> bool:
    name = _basename(path)
    return name in MANIFEST_NAMES or bool(_REQUIREMENTS_RE.match(name))


def is_conftest_path(path: str) -> bool:
    return _basename(path) == "conftest.py"


def _text(data: bytes | None) -> str | None:
    if data is None:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _load_json(data: bytes | None) -> dict[str, Any]:
    text = _text(data)
    if text is None:
        return {}
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _load_toml(data: bytes | None) -> dict[str, Any]:
    if data is None:
        return {}
    try:
        parsed = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _load_yaml(data: bytes | None) -> dict[str, Any]:
    text = _text(data)
    if text is None:
        return {}
    try:
        parsed = load_yaml_text(text)
    except StrictLoadError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _string_map(value: Any) -> dict[str, str]:
    result: dict[str, str] = {}
    if not isinstance(value, dict):
        return result
    for name, spec in value.items():
        if not isinstance(name, str) or not name:
            continue
        if isinstance(spec, str):
            result[name] = spec
        elif isinstance(spec, dict):
            version = spec.get("version")
            if isinstance(version, str):
                result[name] = version
            else:
                result[name] = "*"
        else:
            result[name] = str(spec)
    return result


def _requirement_name(spec: str) -> str | None:
    match = _REQUIREMENT_NAME_RE.match(spec)
    if not match:
        return None
    return match.group(1)


def _parse_package_json(data: bytes | None) -> dict[str, str]:
    parsed = _load_json(data)
    result: dict[str, str] = {}
    for key in (
        "dependencies",
        "devDependencies",
        "optionalDependencies",
        "peerDependencies",
    ):
        result.update(_string_map(parsed.get(key)))
    return result


def _parse_package_lock(data: bytes | None) -> dict[str, str]:
    parsed = _load_json(data)
    result: dict[str, str] = {}
    packages = parsed.get("packages")
    if isinstance(packages, dict):
        for key, value in packages.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            name = key.rsplit("node_modules/", 1)[-1]
            if not name:
                continue
            version = value.get("version")
            result[name] = version if isinstance(version, str) else "*"
    dependencies = parsed.get("dependencies")
    if isinstance(dependencies, dict):
        for name, value in dependencies.items():
            if not isinstance(name, str) or not isinstance(value, dict):
                continue
            version = value.get("version")
            result[name] = version if isinstance(version, str) else "*"
    return result


def _parse_pnpm_lock(data: bytes | None) -> dict[str, str]:
    parsed = _load_yaml(data)
    result: dict[str, str] = {}
    importers = parsed.get("importers")
    if isinstance(importers, dict):
        for importer in importers.values():
            if not isinstance(importer, dict):
                continue
            for section in (
                "dependencies",
                "devDependencies",
                "optionalDependencies",
            ):
                entries = importer.get(section)
                if not isinstance(entries, dict):
                    continue
                for name, value in entries.items():
                    if not isinstance(name, str):
                        continue
                    if isinstance(value, dict):
                        version = value.get("version")
                        result[name] = version if isinstance(version, str) else "*"
                    elif isinstance(value, str):
                        result[name] = value
    packages = parsed.get("packages")
    if isinstance(packages, dict):
        for key, value in packages.items():
            if not isinstance(key, str):
                continue
            match = _PNPM_KEY_RE.match(key)
            if not match:
                continue
            name = match.group(1)
            version = value.get("version") if isinstance(value, dict) else None
            result[name] = version if isinstance(version, str) else match.group(2)
    return result


def _parse_yarn_lock(data: bytes | None) -> dict[str, str]:
    text = _text(data)
    if text is None:
        return {}
    result: dict[str, str] = {}
    current: str | None = None
    for line in text.splitlines():
        header = _YARN_HEADER_RE.match(line)
        if header:
            current = header.group(1)
            result.setdefault(current, header.group(2))
            continue
        version = _YARN_VERSION_RE.match(line)
        if version and current is not None:
            result[current] = version.group(1)
    return result


def _parse_pyproject(data: bytes | None) -> dict[str, str]:
    parsed = _load_toml(data)
    result: dict[str, str] = {}
    project = parsed.get("project")
    if isinstance(project, dict):
        for spec in project.get("dependencies") or []:
            if not isinstance(spec, str):
                continue
            name = _requirement_name(spec)
            if name:
                result[name] = spec.strip()
        optional = project.get("optional-dependencies")
        if isinstance(optional, dict):
            for specs in optional.values():
                if not isinstance(specs, list):
                    continue
                for spec in specs:
                    if not isinstance(spec, str):
                        continue
                    name = _requirement_name(spec)
                    if name:
                        result[name] = spec.strip()
    tool = parsed.get("tool")
    poetry = tool.get("poetry") if isinstance(tool, dict) else None
    if isinstance(poetry, dict):
        result.update(_string_map(poetry.get("dependencies")))
        result.pop("python", None)
        result.update(_string_map(poetry.get("dev-dependencies")))
        groups = poetry.get("group")
        if isinstance(groups, dict):
            for group in groups.values():
                if isinstance(group, dict):
                    result.update(_string_map(group.get("dependencies")))
    return result


def _parse_requirements(data: bytes | None) -> dict[str, str]:
    text = _text(data)
    if text is None:
        return {}
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = _requirement_name(line)
        if name:
            result[name] = line
    return result


def _parse_lock_packages(data: bytes | None) -> dict[str, str]:
    parsed = _load_toml(data)
    result: dict[str, str] = {}
    packages = parsed.get("package")
    if isinstance(packages, list):
        for item in packages:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            version = item.get("version")
            if isinstance(name, str) and isinstance(version, str):
                result[name] = version
    return result


def _parse_cargo_toml(data: bytes | None) -> dict[str, str]:
    parsed = _load_toml(data)
    result: dict[str, str] = {}
    for section in (
        "dependencies",
        "dev-dependencies",
        "build-dependencies",
        "workspace",
    ):
        value = parsed.get(section)
        if section == "workspace" and isinstance(value, dict):
            value = value.get("dependencies")
        result.update(_string_map(value))
    return result


def _parse_go_mod(data: bytes | None) -> dict[str, str]:
    text = _text(data)
    if text is None:
        return {}
    result: dict[str, str] = {}
    in_block = False
    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("require ("):
            in_block = True
            continue
        if in_block and line == ")":
            in_block = False
            continue
        if line.startswith("require "):
            line = line[len("require ") :].strip()
        elif not in_block:
            continue
        parts = line.split()
        if len(parts) >= 2:
            result[parts[0]] = parts[1]
    return result


_PARSERS = {
    "package.json": _parse_package_json,
    "package-lock.json": _parse_package_lock,
    "pnpm-lock.yaml": _parse_pnpm_lock,
    "yarn.lock": _parse_yarn_lock,
    "pyproject.toml": _parse_pyproject,
    "poetry.lock": _parse_lock_packages,
    "uv.lock": _parse_lock_packages,
    "Cargo.toml": _parse_cargo_toml,
    "Cargo.lock": _parse_lock_packages,
    "go.mod": _parse_go_mod,
    "go.sum": lambda data: {},
}


def _parser_for(path: str):
    name = _basename(path)
    if _REQUIREMENTS_RE.match(name):
        return _parse_requirements
    return _PARSERS.get(name)


def parse_manifest(path: str, data: bytes | None) -> dict[str, str]:
    parser = _parser_for(path)
    if parser is None:
        return {}
    return parser(data)


def compute_dependency_diff(
    repo_dir: str | pathlib.Path, base_sha: str, head_sha: str
) -> dict[str, Any]:
    """Return deterministic dependency + ``conftest.py`` diff metadata."""

    entries = diff_tree(repo_dir, base_sha, head_sha)
    manifest_files: list[str] = []
    conftest_paths: list[str] = []
    added: list[str] = []
    removed: list[str] = []
    changed: list[str] = []

    for entry in entries:
        path = entry["path"]
        status = entry.get("status", "M")
        if is_conftest_path(path):
            conftest_paths.append(path)
        if not is_manifest_path(path):
            continue
        manifest_files.append(path)
        base_map = parse_manifest(
            path,
            None if status == "A" else git_show(repo_dir, base_sha, path),
        )
        head_map = parse_manifest(
            path,
            None if status == "D" else git_show(repo_dir, head_sha, path),
        )
        for name in sorted(set(head_map) - set(base_map)):
            added.append(f"{path}:{name}@{head_map[name]}")
        for name in sorted(set(base_map) - set(head_map)):
            removed.append(f"{path}:{name}@{base_map[name]}")
        for name in sorted(set(base_map) & set(head_map)):
            if base_map[name] != head_map[name]:
                changed.append(
                    f"{path}:{name}@{base_map[name]}->{head_map[name]}"
                )

    manifest_files.sort()
    conftest_paths.sort()
    added.sort()
    removed.sort()
    changed.sort()

    notes: list[str] = []
    if manifest_files:
        notes.append(
            f"{len(added)} added, {len(removed)} removed, "
            f"{len(changed)} changed across {len(manifest_files)} manifest file(s)"
        )
    else:
        notes.append("no manifest or lockfile changes")
    if conftest_paths:
        notes.append(
            "conftest.py modified: " + ", ".join(conftest_paths)
        )

    return {
        "manifest_files": manifest_files,
        "added": added,
        "removed": removed,
        "changed": changed,
        "counts": {
            "added": len(added),
            "removed": len(removed),
            "changed": len(changed),
        },
        "notes": notes,
        "conftest_diff": {
            "conftest_modified": bool(conftest_paths),
            "conftest_paths": conftest_paths,
        },
    }


__all__ = [
    "MANIFEST_NAMES",
    "compute_dependency_diff",
    "is_conftest_path",
    "is_manifest_path",
    "parse_manifest",
]
