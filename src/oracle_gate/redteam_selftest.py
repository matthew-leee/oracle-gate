"""Bootstrap harness entrypoint: production gates over opaque cases.

The harness contract is defined by ``docs/redteam-selftest-protocol.md``.
Case identifiers and repository identifiers are opaque data: this module never
parses, ranks, maps or branches on them.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import tempfile
from typing import Any

from .contract_validator import validate_contract
from .dispute import validate_dispute
from .sanitizer import sanitize_grade_bundle
from .static_gate_offline import evaluate_static_gate_offline
from .v2.wire_selftest import V2_CASE_KINDS, dispatch_v2_case
from .yaml_io import dump_json, load_structured_file

CASE_KEYS = {"schema_version", "case_id", "kind", "target_repo", "inputs"}
SUPPORTED_SCHEMA_VERSIONS = {"1.0", "2.0"}
KINDS = {
    "static_gate",
    "contract_validate",
    "sanitize",
    "dispute_validate",
    *V2_CASE_KINDS,
}
MAX_ARTIFACT_BYTES = 256 * 1024
MAX_RESULTS_BYTES = 4 * 1024 * 1024


class CaseError(RuntimeError):
    pass


def _safe_case_dirname(case_id: str) -> str:
    if (
        case_id
        and "/" not in case_id
        and "\\" not in case_id
        and "\x00" not in case_id
        and case_id not in {".", ".."}
        and len(case_id) <= 200
    ):
        return case_id
    cleaned = "".join(
        char if (char.isalnum() or char in "._-") else "-" for char in case_id
    ).strip(".-")
    if not cleaned:
        cleaned = "case-" + hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:16]
    return cleaned[:128]


def _resolve_input(case_dir: pathlib.Path, inputs: dict[str, Any], name: str) -> pathlib.Path:
    value = inputs.get(name)
    if not isinstance(value, str) or not value:
        raise CaseError(f"case input {name!r} must be a file name")
    candidate = (case_dir / value).resolve()
    base = case_dir.resolve()
    if candidate != base and base not in candidate.parents:
        raise CaseError(f"case input {name!r} escapes the case directory")
    if not candidate.is_file():
        raise CaseError(f"case input {name!r} is not a regular file")
    return candidate


def _load_case(case_dir: pathlib.Path) -> dict[str, Any]:
    manifest = case_dir / "case.yaml"
    if not manifest.is_file():
        raise CaseError("case.yaml is missing")
    data = load_structured_file(manifest)
    if not isinstance(data, dict):
        raise CaseError("case.yaml must be a mapping")
    sv = data.get("schema_version")
    if not isinstance(sv, str) or sv not in SUPPORTED_SCHEMA_VERSIONS:
        raise CaseError("unsupported case.yaml schema_version")
    if set(data) != CASE_KEYS:
        raise CaseError(
            "case.yaml must contain exactly five top-level keys: "
            + ", ".join(sorted(CASE_KEYS))
        )
    if not isinstance(data.get("case_id"), str) or not data["case_id"].strip():
        raise CaseError("case_id must be a non-empty string")
    if not isinstance(data.get("target_repo"), str) or not data["target_repo"].strip():
        raise CaseError("target_repo must be a non-empty string")
    if data.get("kind") not in KINDS:
        raise CaseError("unsupported case kind")
    if not isinstance(data.get("inputs"), dict):
        raise CaseError("case inputs must be a mapping")
    return data


def _load_any(path: pathlib.Path) -> Any:
    return load_structured_file(path)


def _write_artifact(
    out_root: pathlib.Path, case_id: str, filename: str, payload: Any
) -> pathlib.Path:
    directory = (out_root / _safe_case_dirname(case_id)).resolve()
    root = out_root.resolve()
    if directory != root and root not in directory.parents:
        raise CaseError("artifact path escapes the output directory")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    if target.is_symlink():
        target.unlink()
    text = dump_json(payload)
    encoded = text.encode("utf-8")
    if len(encoded) > MAX_ARTIFACT_BYTES:
        raise CaseError(f"artifact {filename} exceeds the 256 KiB cap")
    target.write_bytes(encoded)
    if not target.is_file() or target.is_symlink():
        raise CaseError(f"artifact {filename} is not a regular file")
    return target


def _run_static_gate(case_dir: pathlib.Path, inputs: dict[str, Any]) -> bool:
    repo_value = inputs.get("repo")
    if not isinstance(repo_value, str) or not repo_value:
        raise CaseError("static_gate input 'repo' must be a directory name")
    source_repo = (case_dir / repo_value).resolve()
    base = case_dir.resolve()
    if source_repo != base and base not in source_repo.parents:
        raise CaseError("static_gate repo escapes the case directory")
    if not source_repo.is_dir():
        raise CaseError("static_gate repo is not a directory")

    base_sha = inputs.get("base_sha")
    head_sha = inputs.get("head_sha")
    if not isinstance(base_sha, str) or not isinstance(head_sha, str):
        raise CaseError("static_gate requires base_sha and head_sha")

    contract_path = _resolve_input(case_dir, inputs, "contract")
    state_path = _resolve_input(case_dir, inputs, "state")

    temp_root = pathlib.Path(tempfile.mkdtemp(prefix="oracle-selftest-", dir="/tmp"))
    repo_copy = temp_root / "repo"
    try:
        shutil.copytree(source_repo, repo_copy, symlinks=True)
        result = evaluate_static_gate_offline(
            repo_copy,
            base_sha,
            head_sha,
            contract_path,
            state_path,
            opaque_hashes=True,
        )
        return bool(result.get("passed"))
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def _run_contract_validate(case_dir: pathlib.Path, inputs: dict[str, Any]) -> bool:
    contract_path = _resolve_input(case_dir, inputs, "contract")
    state_path = _resolve_input(case_dir, inputs, "state")
    red_proof_path = _resolve_input(case_dir, inputs, "red_proof")
    contract_bytes = contract_path.read_bytes()
    contract = _load_any(contract_path)
    state = _load_any(state_path)
    red_proof = _load_any(red_proof_path)
    if red_proof is None:
        red_proof = {}
    config = None
    if "config" in inputs:
        config_path = _resolve_input(case_dir, inputs, "config")
        loaded_config = _load_any(config_path)
        if isinstance(loaded_config, dict):
            config = loaded_config
    result = validate_contract(
        contract,
        config=config,
        state=state if isinstance(state, dict) else None,
        contract_bytes=contract_bytes,
        red_proof=red_proof,
        opaque_hashes=True,
        require_active=False,
    )
    return bool(result.get("passed"))


def _run_sanitize(
    case_dir: pathlib.Path, inputs: dict[str, Any], out_root: pathlib.Path, case_id: str
) -> None:
    raw_path = _resolve_input(case_dir, inputs, "raw_result_bundle")
    raw_bundle = _load_any(raw_path)
    contract = None
    if "contract" in inputs:
        contract_path = _resolve_input(case_dir, inputs, "contract")
        contract = _load_any(contract_path)
    payload = sanitize_grade_bundle(
        raw_bundle, contract=contract if isinstance(contract, dict) else None
    )
    _write_artifact(out_root, case_id, "oracle-grade.json", payload)


def _owner_login(*sources: dict[str, Any]) -> str | None:
    """Resolve the trusted repository owner strictly from trusted sources."""

    for source in sources:
        for key in ("owner_login", "owner"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
        base = source.get("base")
        if isinstance(base, dict):
            repo = base.get("repo")
            if isinstance(repo, dict):
                repo_owner = repo.get("owner")
                if isinstance(repo_owner, dict):
                    login = repo_owner.get("login")
                    if isinstance(login, str) and login:
                        return login
    return None


def _run_dispute(
    case_dir: pathlib.Path, inputs: dict[str, Any], out_root: pathlib.Path, case_id: str
) -> bool:
    comment = _load_any(_resolve_input(case_dir, inputs, "comment"))
    pr = _load_any(_resolve_input(case_dir, inputs, "pr"))
    state = _load_any(_resolve_input(case_dir, inputs, "state"))
    audit = _load_any(_resolve_input(case_dir, inputs, "audit"))
    if not all(isinstance(item, dict) for item in (comment, pr, state, audit)):
        raise CaseError("dispute inputs must all be mappings")
    decision = validate_dispute(
        comment,
        pr,
        state,
        audit,
        owner_login=_owner_login(state, pr, audit),
    )
    _write_artifact(out_root, case_id, "decision.json", decision)
    return decision.get("decision") == "ACCEPT"


def run_redteam_selftest(
    cases_path: str | pathlib.Path, out_path: str | pathlib.Path
) -> dict[str, Any]:
    """Execute every case through production modules and write results.json."""

    cases_root = pathlib.Path(cases_path)
    out_root = pathlib.Path(out_path)
    if not cases_root.is_dir():
        raise CaseError(f"cases directory {cases_root} does not exist")
    out_root.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted(
        (entry for entry in cases_root.iterdir() if entry.is_dir()),
        key=lambda path: path.name,
    )
    results: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for case_dir in case_dirs:
        try:
            manifest = _load_case(case_dir)
            case_id = manifest["case_id"]
            if case_id in seen_ids:
                for entry in results:
                    if entry["case_id"] == case_id:
                        entry["verdict"] = "RED"
                continue
            seen_ids.add(case_id)
            kind = manifest["kind"]
            inputs = manifest["inputs"]

            if kind == "static_gate":
                passed = _run_static_gate(case_dir, inputs)
            elif kind == "contract_validate":
                passed = _run_contract_validate(case_dir, inputs)
            elif kind == "sanitize":
                _run_sanitize(case_dir, inputs, out_root, case_id)
                passed = True
            elif kind == "dispute_validate":
                passed = _run_dispute(case_dir, inputs, out_root, case_id)
            elif kind in V2_CASE_KINDS:
                passed = dispatch_v2_case(
                    kind=kind,
                    case_dir=case_dir,
                    inputs=inputs,
                    out_root=out_root,
                    case_id=case_id,
                    resolve_input=_resolve_input,
                    write_artifact=_write_artifact,
                    err_cls=CaseError,
                )
            else:  # pragma: no cover - guarded by _load_case
                raise CaseError("unsupported case kind")
            results.append({"case_id": case_id, "verdict": "GREEN" if passed else "RED"})
        except Exception as exc:
            try:
                manifest = _load_case(case_dir)
                case_id = manifest.get("case_id")
                kind = manifest.get("kind")
                inputs = manifest.get("inputs")
                schema_ver = manifest.get("schema_version")
            except Exception:
                case_id = case_dir.name
                kind = None
                inputs = None
                schema_ver = None
            if isinstance(case_id, str) and case_id:
                existing = [entry for entry in results if entry["case_id"] == case_id]
                if existing:
                    existing[0]["verdict"] = "RED"
                else:
                    seen_ids.add(case_id)
                    results.append({"case_id": case_id, "verdict": "RED"})
            if kind == "sanitize" and isinstance(inputs, dict):
                try:
                    _write_artifact(out_root, case_id, "oracle-grade.json", _fail_closed_grade(case_id))
                except Exception:
                    pass
            elif kind == "dispute_validate" and isinstance(case_id, str) and case_id:
                try:
                    _write_artifact(out_root, case_id, "decision.json", {"decision": "IGNORE"})
                except Exception:
                    pass
            elif schema_ver == "2.0" and isinstance(case_id, str) and case_id and isinstance(kind, str):
                try:
                    _write_artifact(out_root, case_id, "v2_result.json", _fail_closed_v2_result(case_id, kind))
                except Exception:
                    pass
            _ = exc

    payload = {"schema_version": "1.0", "cases": results}
    encoded = dump_json(payload).encode("utf-8")
    if len(encoded) > MAX_RESULTS_BYTES:
        raise CaseError("results.json exceeds the 4 MiB cap")
    results_file = out_root / "results.json"
    if results_file.is_symlink():
        results_file.unlink()
    results_file.write_bytes(encoded)
    _assert_no_duplicate_keys(encoded)
    return payload


def _fail_closed_v2_result(case_id: str, kind: str) -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "case_id": case_id,
        "kind": kind,
        "verdict": "ERROR",
        "status": "HARNESS_ERROR",
        "error": True,
        "reason_code": "HARNESS_EVAL_ERROR",
    }


def _fail_closed_grade(case_id: str) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "task_id": "redacted",
        "lane": "standard",
        "change_type": "feature",
        "verdict": "FAIL",
        "graded_head_sha": "0" * 40,
        "retry_budget": {"used": 0, "max": 0, "remaining": 0, "refunded": False},
        "summary": {"total_cases": 1, "passed": 0, "failed": 1, "errored": 0},
        "failures": [
            {
                "ac_id": "redacted",
                "category": "redacted",
                "invariant": "sanitizer_leak_guard",
                "seam": "sanitizer",
                "failure_class": "SANITIZER_LEAK_GUARD_TRIPPED",
                "source": "concrete_or_property",
            }
        ],
    }


def _assert_no_duplicate_keys(encoded: bytes) -> None:
    text = encoded.decode("utf-8")

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise CaseError("duplicate key in results.json")
            result[key] = value
        return result

    json.loads(text, object_pairs_hook=hook)
