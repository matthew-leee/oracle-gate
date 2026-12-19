"""Two-job lean ``Job G`` (``build-and-grade``) pipeline steps.

Implements SPEC sections 1.4.2, 1.3.3, 4.3 and 5.1 on top of the seams in
``seams.py``:

* Step 1 (zero secrets, no oracle checkout): verified archive extraction and
  the container build of every configured service.
* Step 2a (``GITHUB_TOKEN`` only in the workflow): ``engine.lock`` and pinned
  version verification, digest-pinned trusted images, pure-data regressions.
* Step 2b (zero secrets): offline grading over ``sut-net`` with UDS Twins and
  role-separated Postgres, plus white-box hygiene after head tests pass.
* Step 3 (step-scoped Judge App + token in the workflow): pre-sign
  re-verification, ledger settlement, allowlist sanitizer, the 14-day private
  case file, and unconditional lease release in a ``finally`` block.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import inspect
import pathlib
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence

from .archive_stage import ArchiveStageError, extract_verified_archive
from .case_file import build_case_file, render_case_file_markdown, write_private_evidence_bundle
from .docker_runtime import (
    DockerOrchestrator,
    DockerRuntimeError,
    SecretIsolationError,
    SubprocessDockerExecutor,
    SutBuildError,
    build_sut_run_cmd,
    build_trusted_image_cmd,
    pull_digest_pinned_image_cmd,
    read_validated_iidfile,
    assert_zero_secrets,
    scrub_untrusted_env,
    validate_digest_pinned_ref,
)
from .engine_lock import EngineLockError, load_engine_lock
from .hypothesis_grader import grade_contract_holdouts
from .ledger import (
    REFUNDABLE_REASONS,
    FencingTokenError,
    format_external_id,
    merge_budgets,
    release_lease,
    settle_ledger_attempt,
)
from .sanitizer import sanitize_grade_bundle
from .seams import SeamError, create_seam_invoker
from .whitebox_hygiene import (
    build_unit_test_command,
    discover_added_or_modified_tests,
    discover_added_source_symbols,
    evaluate_mutation_gate,
    evaluate_reverse_classical,
    parse_junit_xml,
)
from .yaml_io import (
    StrictLoadError,
    dump_json,
    dump_yaml,
    load_structured_file,
    load_yaml_file,
    sha256_bytes,
)

_ALLOWED_FAILURES = frozenset(
    {
        "BEHAVIORAL_ASSERTION_FAILURE", "MISSING_CAPABILITY", "HARNESS_OR_STARTUP_FAILURE",
        "SUT_STARTUP_TIMEOUT", "SUT_CRASH_SIGNAL", "SUT_NON_JSON_OUTPUT", "SUT_READINESS_FAILED",
        "CASE_TIMEOUT", "ARCHIVE_TREE_MISMATCH", "DB_VIEW_TAMPERED", "SUT_BUILD_FAILED",
        "SUT_BUILD_TIMEOUT", "PROPERTY_GENERATOR_FAILURE", "SANITIZER_LEAK_GUARD_TRIPPED",
    }
)


def _pick(kwargs: dict[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in kwargs and kwargs[name] is not None:
            return kwargs.pop(name)
    return default


def _load_mapping(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (str, pathlib.Path)):
        path = pathlib.Path(value)
        if path.is_file():
            try:
                loaded = load_structured_file(path)
            except Exception:
                return None
            return dict(loaded) if isinstance(loaded, Mapping) else None
    return None


def _handoff_get(handoff: Any, *keys: str, default: Any = None) -> Any:
    if isinstance(handoff, Mapping):
        for key in keys:
            if key in handoff and handoff[key] is not None:
                return handoff[key]
    return default


def _persist_state(path: Any, state: Mapping[str, Any]) -> None:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        text = dump_json(dict(state))
    else:
        text = dump_yaml(dict(state))
    target.write_text(text, encoding="utf-8", newline="\n")


def _lane_max_retries(config: Mapping[str, Any] | None, lane: str) -> int:
    budgets = merge_budgets(dict(config) if isinstance(config, Mapping) else None)
    by_lane = budgets.get("by_lane") if isinstance(budgets, Mapping) else None
    values: Mapping[str, Any] = {}
    if isinstance(by_lane, Mapping):
        cand = by_lane.get(lane)
        if isinstance(cand, Mapping):
            values = cand
        elif isinstance(by_lane.get("standard"), Mapping):
            values = by_lane["standard"]
    value = values.get("max_grading_retries_per_task", 3)
    if not isinstance(value, int) or isinstance(value, bool):
        value = 3
    return max(1, min(5, value))


def _archive_parts(value: Any, sha_value: Any, handoff: Any, *handoff_keys: str) -> tuple[Any, str | None]:
    """Normalize an archive spec (path / job_r dict / sha side-channel)."""

    archive: Any = value
    sha: str | None = str(sha_value) if sha_value else None
    if isinstance(archive, Mapping):
        sha = sha or (str(archive["sha256"]) if archive.get("sha256") else None)
        archive = archive.get("archive_path") or archive.get("path") or archive.get("file")
    if archive is None and handoff is not None:
        for key in handoff_keys:
            cand = _handoff_get(handoff, key)
            if cand is not None:
                archive = cand
                if isinstance(cand, Mapping) and cand.get("sha256") and not sha:
                    sha = str(cand["sha256"])
                break
    if not sha and handoff is not None:
        # Scope SHA fallback strictly to the requested archive: the RC
        # archive must never inherit the SUT archive digest (and vice versa).
        is_rc = any(str(k).lower().startswith("rc") for k in handoff_keys)
        sha_keys = ("rc_archive_sha256",) if is_rc else ("sut_archive_sha256",)
        for key in sha_keys:
            cand = _handoff_get(handoff, key)
            if isinstance(cand, str) and len(cand) == 64:
                sha = cand
                break
    return archive, sha


def _call_builder(builder: Callable[..., Any], workspace: pathlib.Path, config: Mapping[str, Any],
                  *, rc_workspace: pathlib.Path | None, timeout_seconds: float,
                  gha_cache: bool, slug: str, iid_dir: pathlib.Path | None) -> Any:
    available: dict[str, Any] = {
        "workspace_dir": workspace,
        "config": dict(config),
        "rc_workspace_dir": rc_workspace,
        "timeout_seconds": timeout_seconds,
        "gha_cache": gha_cache,
        "cache_scope_slug": slug,
        "iid_dir": iid_dir,
    }
    try:
        params = inspect.signature(builder).parameters
        accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params, accepts_kw = {}, True
    attempts: list[Callable[[], Any]] = []
    if accepts_kw or params:
        kw = {k: v for k, v in available.items() if accepts_kw or k in params}
        if kw:
            attempts.append(lambda kw=kw: builder(**kw))
    attempts.append(lambda: builder(workspace, dict(config)))
    attempts.append(lambda: builder(workspace))
    last_type_error: Exception | None = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:
            last_type_error = exc
            continue
    raise last_type_error or TypeError("builder could not be called")


def _normalize_images(result: Any) -> dict[str, str]:
    if isinstance(result, Mapping):
        for key in ("built_images", "service_image_ids", "images", "image_ids"):
            if isinstance(result.get(key), Mapping):
                return _normalize_images(result[key])
        out: dict[str, str] = {}
        for k, v in result.items():
            if isinstance(v, str) and v:
                out[str(k)] = v
        return out
    if isinstance(result, str) and result:
        return {"sut": result}
    return {}


# ---------------------------------------------------------------------------
# Step 1: zero-secret build
# ---------------------------------------------------------------------------


def run_job_g_step1_build(
    workspace_dir: Any = None,
    config: Any = None,
    *,
    env: Mapping[str, str] | None = None,
    handoff: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    sut_archive: Any = None,
    sut_archive_sha256: str | None = None,
    rc_archive: Any = None,
    rc_archive_sha256: str | None = None,
    extract_dir: Any = None,
    dest_dir: Any = None,
    work_dir: Any = None,
    builder: Callable[..., Any] | None = None,
    build_services: Callable[..., Any] | None = None,
    docker_orchestrator: Any = None,
    orchestrator: Any = None,
    executor: Any = None,
    target_repo: str | None = None,
    cache_scope_slug: str | None = None,
    timeout_seconds: float | None = None,
    max_sut_build_seconds: Any = None,
    gha_cache: bool = True,
    iid_dir: Any = None,
    rc_workspace_dir: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Step 1 (``SECRETS: NONE``, no oracle checkout): extract + build SUT."""

    # Positional type repair: a mapping first argument is a config.
    if isinstance(workspace_dir, Mapping) and config is None:
        config, workspace_dir = workspace_dir, None
    workspace_in = workspace_dir or _pick(kwargs, "sut_workspace_dir", "source_dir", "repo_dir", "sut_dir", "workspace")
    handoff = handoff or manifest or _pick(kwargs, "job_r_manifest", "handoff_manifest")
    if sut_archive is None:
        sut_archive = _pick(kwargs, "sut_source_tar", "sut_tar", "archive_path", "sut_source_archive")
    if rc_archive is None:
        rc_archive = _pick(kwargs, "rc_source_tar", "rc_tar", "rc_source_archive")
    sut_sha = sut_archive_sha256 or _pick(kwargs, "sut_source_sha256", "expected_sha256", "archive_sha256", "sut_sha256")
    rc_sha = rc_archive_sha256 or _pick(kwargs, "rc_source_sha256", "rc_sha256")
    builder = builder or build_services or _pick(kwargs, "docker_builder", "build_fn", "build_callable")
    orchestrator = orchestrator or docker_orchestrator or _pick(kwargs, "docker_orchestrator")
    executor = executor or _pick(kwargs, "docker_executor")
    extract_dir = extract_dir or dest_dir or _pick(kwargs, "extract_dir", "dest_dir")
    work_dir = work_dir or kwargs.get("work_dir")
    if config is not None and isinstance(config, (str, pathlib.Path)):
        config = _load_mapping(config) or {}
    config_dict: dict[str, Any] = dict(config) if isinstance(config, Mapping) else {}

    # Zero-secret guard: raises SecretIsolationError fail-closed.
    assert_zero_secrets(env, stage="job_g_step1_build")

    work_root = pathlib.Path(work_dir) if work_dir else None
    sut_archive_value, sut_sha = _archive_parts(sut_archive, sut_sha, handoff, "sut_archive", "sut_source", "sut_source_tar")
    rc_archive_value, rc_sha = _archive_parts(rc_archive, rc_sha, handoff, "rc_archive", "rc_source")

    sut_workspace: pathlib.Path | None = pathlib.Path(workspace_in) if workspace_in else None
    rc_workspace: pathlib.Path | None = pathlib.Path(rc_workspace_dir) if rc_workspace_dir else None
    extracted: dict[str, Any] = {}

    def _resolve_archive_path(value: Any) -> pathlib.Path | None:
        if value is None:
            return None
        p = pathlib.Path(str(value))
        if p.is_file():
            return p
        for base in (work_root, pathlib.Path(extract_dir) if extract_dir else None, pathlib.Path.cwd()):
            if base is not None and (base / p).is_file():
                return base / p
            if base is not None and (base / p.name).is_file():
                return base / p.name
        return p

    try:
        if sut_archive_value is not None:
            archive_path = _resolve_archive_path(sut_archive_value)
            if archive_path is None or not sut_sha:
                raise ArchiveStageError("ARCHIVE_SHA256_MISMATCH", "sut archive SHA-256 is required")
            base = pathlib.Path(extract_dir) if extract_dir else (work_root / "sut" if work_root else pathlib.Path(".sut-extracted"))
            sut_workspace = extract_verified_archive(archive_path, str(sut_sha), base)
            extracted["sut_archive"] = str(archive_path)
            extracted["sut_archive_sha256"] = str(sut_sha)
        if rc_archive_value is not None:
            rc_path = _resolve_archive_path(rc_archive_value)
            if rc_path is None or not rc_sha:
                raise ArchiveStageError("ARCHIVE_SHA256_MISMATCH", "rc archive SHA-256 is required")
            rc_base = pathlib.Path(rc_workspace_dir) if rc_workspace_dir else (work_root / "rc" if work_root else pathlib.Path(".rc-extracted"))
            rc_workspace = extract_verified_archive(rc_path, str(rc_sha), rc_base)
            extracted["rc_archive"] = str(rc_path)
            extracted["rc_archive_sha256"] = str(rc_sha)
    except ArchiveStageError as exc:
        code = str(getattr(exc, "code", "ARCHIVE_TREE_MISMATCH") or "ARCHIVE_TREE_MISMATCH")
        failure = code if code in _ALLOWED_FAILURES else "SUT_BUILD_FAILED"
        return {
            "passed": False, "status": failure, "code": code, "failure_class": failure,
            "chargeable": True, "step": "build", "secrets": "NONE",
            "sut_workspace_dir": str(sut_workspace) if sut_workspace else None,
            "rc_workspace_dir": str(rc_workspace) if rc_workspace else None,
            **extracted,
        }

    if sut_workspace is None:
        return {
            "passed": False, "status": "SUT_BUILD_FAILED", "code": "SUT_BUILD_FAILED",
            "failure_class": "SUT_BUILD_FAILED", "chargeable": True, "step": "build",
            "secrets": "NONE", "message": "no SUT workspace or archive was provided",
        }
    sut_workspace = pathlib.Path(sut_workspace)
    if not config_dict:
        # Never trust oracle.config.yaml from the extracted untrusted head
        # workspace; only explicit config or the trusted base handoff.
        base_cfg = _handoff_get(handoff, "base_config")
        if isinstance(base_cfg, Mapping) and base_cfg:
            config_dict = dict(base_cfg)
        else:
            return {
                "passed": False, "status": "MISSING_BASE_CONFIG", "code": "MISSING_BASE_CONFIG",
                "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
                "reason": "INFRA_OUTAGE", "outcome": "refunded", "step": "build",
                "secrets": "NONE", "message": "no trusted base config was provided",
                "sut_workspace_dir": str(sut_workspace),
                "rc_workspace_dir": str(rc_workspace) if rc_workspace else None,
                **extracted,
            }

    budgets = merge_budgets(config_dict)
    budget_value = timeout_seconds
    if budget_value is None:
        budget_value = max_sut_build_seconds or timeout_seconds or budgets.get("max_sut_build_seconds")
    try:
        budget_seconds = float(budget_value) if budget_value is not None else 600.0
    except Exception:
        budget_seconds = 600.0

    slug_source = cache_scope_slug or target_repo or _handoff_get(handoff, "target_repo")
    if not slug_source:
        services = config_dict.get("services") or []
        if services and isinstance(services[0], Mapping) and services[0].get("name"):
            slug_source = str(services[0]["name"])
    slug = str(slug_source or "sut")
    iid_path = pathlib.Path(iid_dir) if iid_dir else None
    if iid_path is not None:
        iid_path.mkdir(parents=True, exist_ok=True)
    rc_ws_path = pathlib.Path(rc_workspace) if rc_workspace else None

    try:
        if builder is not None:
            built = _call_builder(
                builder, sut_workspace, config_dict,
                rc_workspace=rc_ws_path, timeout_seconds=budget_seconds,
                gha_cache=bool(gha_cache), slug=slug, iid_dir=iid_path,
            )
            images = _normalize_images(built)
        elif orchestrator is not None and hasattr(orchestrator, "build_services"):
            built = orchestrator.build_services(
                sut_workspace, config_dict,
                rc_workspace_dir=rc_ws_path, timeout_seconds=budget_seconds,
                gha_cache=bool(gha_cache), cache_scope_slug=slug, iid_dir=iid_path,
            )
            images = _normalize_images(built)
        else:
            env_map = dict(env) if isinstance(env, Mapping) else None
            stage_env = scrub_untrusted_env(env_map) if env_map else scrub_untrusted_env(None)
            orch = DockerOrchestrator(executor or SubprocessDockerExecutor(), base_env=stage_env) if executor is not None else DockerOrchestrator(base_env=stage_env)
            built = orch.build_services(
                sut_workspace, config_dict,
                rc_workspace_dir=rc_ws_path, timeout_seconds=budget_seconds,
                gha_cache=bool(gha_cache), cache_scope_slug=slug, iid_dir=iid_path,
            )
            images = _normalize_images(built)
    except SutBuildError as exc:
        return {
            "passed": False, "status": exc.failure_class, "code": exc.failure_class,
            "failure_class": exc.failure_class, "chargeable": True, "step": "build",
            "secrets": "NONE", "service_name": getattr(exc, "service_name", ""),
            "stderr": (getattr(exc, "stderr", "") or "")[:2000],
            "sut_workspace_dir": str(sut_workspace), "rc_workspace_dir": str(rc_workspace) if rc_workspace else None,
            "cache_scope_slug": f"sut-{slug}", "timeout_seconds": budget_seconds, **extracted,
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False, "status": "SUT_BUILD_TIMEOUT", "code": "SUT_BUILD_TIMEOUT",
            "failure_class": "SUT_BUILD_TIMEOUT", "chargeable": True, "step": "build",
            "secrets": "NONE", "sut_workspace_dir": str(sut_workspace),
            "cache_scope_slug": f"sut-{slug}", "timeout_seconds": budget_seconds, **extracted,
        }
    except SecretIsolationError:
        raise
    except DockerRuntimeError as exc:
        # Docker-daemon / runtime faults (not a SUT build defect) refund.
        return {
            "passed": False, "status": "INFRA_OUTAGE", "code": "INFRA_OUTAGE",
            "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
            "reason": "INFRA_OUTAGE", "outcome": "refunded", "step": "build",
            "secrets": "NONE", "error_type": type(exc).__name__,
            "sut_workspace_dir": str(sut_workspace), "rc_workspace_dir": str(rc_workspace) if rc_workspace else None,
            "cache_scope_slug": f"sut-{slug}", "timeout_seconds": budget_seconds, **extracted,
        }
    except ArchiveStageError as exc:
        code = str(getattr(exc, "code", "SUT_BUILD_FAILED"))
        return {
            "passed": False, "status": "SUT_BUILD_FAILED", "code": code,
            "failure_class": "SUT_BUILD_FAILED", "chargeable": True, "step": "build",
            "secrets": "NONE", "sut_workspace_dir": str(sut_workspace), **extracted,
        }
    except Exception as exc:
        if exc.__class__.__name__ == "TimeoutExpired":
            failure = "SUT_BUILD_TIMEOUT"
        else:
            failure = "SUT_BUILD_FAILED"
        return {
            "passed": False, "status": failure, "code": failure,
            "failure_class": failure, "chargeable": True, "step": "build",
            "secrets": "NONE", "error_type": type(exc).__name__,
            "sut_workspace_dir": str(sut_workspace), "rc_workspace_dir": str(rc_workspace) if rc_workspace else None,
            "cache_scope_slug": f"sut-{slug}", "timeout_seconds": budget_seconds, **extracted,
        }

    return {
        "passed": True, "status": "PASS", "code": None, "failure_class": None,
        "chargeable": False, "step": "build", "secrets": "NONE",
        "built_images": images, "service_image_ids": images, "images": images,
        "sut_workspace_dir": str(sut_workspace),
        "workspace_dir": str(sut_workspace),
        "rc_workspace_dir": str(rc_workspace) if rc_workspace else None,
        "cache_scope_slug": f"sut-{slug}", "timeout_seconds": budget_seconds,
        "config": config_dict, **extracted,
    }


# ---------------------------------------------------------------------------
# Step 2a: oracle preparation
# ---------------------------------------------------------------------------


def compute_regressions_sha(source: Any) -> str:
    """Deterministic SHA over regression files (or in-memory rows)."""

    digest = hashlib.sha256()
    rows: list[dict[str, Any]] = []
    files: list[pathlib.Path] = []
    if isinstance(source, (str, pathlib.Path)) and pathlib.Path(source).is_dir():
        files = sorted([p for p in pathlib.Path(source).rglob("*") if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"}])
    elif isinstance(source, (list, tuple)):
        for item in source:
            if isinstance(item, (str, pathlib.Path)) and pathlib.Path(item).is_file():
                files.append(pathlib.Path(item))
            elif isinstance(item, Mapping):
                rows.append(dict(item))
    if files:
        root = files[0].parent
        # Use the common parent when files share one; names stay stable for
        # directory inputs because callers pass one directory tree.
        for path in sorted(files):
            try:
                rel = str(path.relative_to(root))
            except ValueError:
                rel = path.name
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()
    for row in rows:
        digest.update(dump_json(row).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def load_regressions(
    regressions: Any = None,
    regressions_dir: Any = None,
    regression_files: Any = None,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Load pure-data regression rows from mappings, files, or a directory."""

    rows: list[dict[str, Any]] = []

    def _add_loaded(loaded: Any) -> str | None:
        candidates: list[Any] = []
        if isinstance(loaded, list):
            candidates = list(loaded)
        elif isinstance(loaded, Mapping):
            for key in ("regressions", "cases", "holdouts", "rows"):
                if isinstance(loaded.get(key), list):
                    candidates = list(loaded[key])
                    break
            else:
                candidates = [loaded]
        else:
            return "regression document must be a mapping or list"
        for cand in candidates:
            if not isinstance(cand, Mapping):
                return "regression row must be a mapping"
            row = dict(cand)
            # Unwrap holder shapes the grader also understands.
            if isinstance(row.get("property"), Mapping) and "generators" not in row:
                nested = dict(row["property"])
                if "id" not in nested and "id" in row:
                    nested["id"] = row["id"]
                row = nested
            elif isinstance(row.get("case"), Mapping) and "input" not in row:
                nested = dict(row["case"])
                if "id" not in nested and "id" in row:
                    nested["id"] = row["id"]
                row = nested
            if any(k in row for k in ("script", "shell", "exec")):
                return "regression rows must be pure data (no scripts)"
            if not any(k in row for k in ("id", "input", "generators", "postconditions", "request_template", "input_template", "case", "property", "ac_id")):
                return "regression row lacks id/input/generators"
            rows.append(row)
        return None

    if isinstance(regressions, Mapping):
        err = _add_loaded(regressions)
        if err:
            return rows, "REGRESSIONS_INVALID", err
    elif isinstance(regressions, (list, tuple)):
        # A list of file paths is also accepted.
        path_items = [x for x in regressions if isinstance(x, (str, pathlib.Path))]
        if path_items and len(path_items) == len(regressions):
            regression_files = list(regressions)
        else:
            err = _add_loaded(list(regressions))
            if err:
                return rows, "REGRESSIONS_INVALID", err
    elif regressions is not None:
        err = _add_loaded(regressions)
        if err:
            return rows, "REGRESSIONS_INVALID", err

    files: list[pathlib.Path] = []
    if regression_files:
        if isinstance(regression_files, (str, pathlib.Path)):
            regression_files = [regression_files]
        files.extend(pathlib.Path(f) for f in regression_files)
    if regressions_dir:
        root = pathlib.Path(regressions_dir)
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"}))
    for path in files:
        try:
            loaded = load_structured_file(path)
        except Exception as exc:
            return rows, "REGRESSIONS_INVALID", f"{path}: {type(exc).__name__}"
        err = _add_loaded(loaded)
        if err:
            return rows, "REGRESSIONS_INVALID", f"{path}: {err}"
    return rows, None, None


def _git_head_sha(directory: pathlib.Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    value = (completed.stdout or "").strip()
    return value if len(value) == 40 and all(c in "0123456789abcdefABCDEF" for c in value) else None


def run_job_g_step2a_prepare_oracle(
    oracle_repo_dir: Any = None,
    config: Any = None,
    *,
    engine_lock_path: Any = None,
    handoff: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    expected_engine_lock_sha: str | None = None,
    engine_lock_sha: str | None = None,
    expected_oracle_repo_sha: str | None = None,
    oracle_repo_sha: str | None = None,
    expected_regressions_sha: str | None = None,
    regressions_sha: str | None = None,
    regressions: Any = None,
    regressions_dir: Any = None,
    regression_files: Any = None,
    trusted_images: Any = None,
    grader_image: Any = None,
    twin_image: Any = None,
    twin_images: Any = None,
    executor: Any = None,
    docker_executor: Any = None,
    iid_dir: Any = None,
    work_dir: Any = None,
    env: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Step 2a: verify pinned oracle versions, trusted images, regressions."""

    handoff = handoff or manifest
    oracle_dir = oracle_repo_dir or _pick(kwargs, "oracle_dir", "oracle_repo", "oracle_root")
    lock_path_in = engine_lock_path or _pick(kwargs, "engine_lock", "lock_path")
    if lock_path_in is None and oracle_dir is not None:
        cand = pathlib.Path(str(oracle_dir))
        if cand.is_file() and cand.name.startswith("engine.lock"):
            lock_path_in = cand
            oracle_dir = cand.parent
        else:
            probe = cand / "engine.lock"
            if probe.is_file():
                lock_path_in = probe
    if lock_path_in is not None and not pathlib.Path(str(lock_path_in)).is_file() and oracle_dir is not None:
        probe = pathlib.Path(str(oracle_dir)) / str(lock_path_in)
        if probe.is_file():
            lock_path_in = probe

    exp_lock_sha = expected_engine_lock_sha or engine_lock_sha or _handoff_get(handoff, "engine_lock_sha") or _pick(kwargs, "expected_engine_lock_sha")
    exp_oracle_sha = expected_oracle_repo_sha or oracle_repo_sha or _handoff_get(handoff, "oracle_repo_sha")
    exp_regr_sha = expected_regressions_sha or regressions_sha or _handoff_get(handoff, "regressions_sha")

    lock_info: dict[str, Any] | None = None
    actual_lock_sha: str | None = None
    violations: list[dict[str, Any]] = []

    def _fail(code: str, message: str, failure: str = "HARNESS_OR_STARTUP_FAILURE") -> dict[str, Any]:
        return {
            "passed": False, "status": code, "code": code, "failure_class": failure,
            "chargeable": False, "reason": "INFRA_OUTAGE", "outcome": "refunded",
            "step": "prepare_oracle", "secrets": "GITHUB_TOKEN_ONLY",
            "violations": violations + [{"code": code, "message": message, "path": ""}],
            "engine_lock": lock_info, "engine_lock_sha": actual_lock_sha,
            "regressions_sha": regr_sha_actual, "regressions": regr_rows,
            "trusted_images": trusted, "image_ids": trusted, "commands": commands,
        }

    regr_rows, regr_err_code, regr_err = load_regressions(
        regressions if regressions is not None else _handoff_get(handoff, "regressions"),
        regressions_dir or _pick(kwargs, "regressions_path", "regression_dir"),
        regression_files,
    )
    regr_sha_actual: str | None = None
    if regressions_dir or regression_files:
        regr_sha_actual = compute_regressions_sha(regressions_dir or regression_files)
    elif regr_rows:
        regr_sha_actual = compute_regressions_sha(regr_rows)
    elif exp_regr_sha:
        regr_sha_actual = str(exp_regr_sha)

    if regr_err_code:
        violations.append({"code": regr_err_code, "message": regr_err or "invalid regressions", "path": ""})
        commands: list[list[str]] = []
        trusted: dict[str, str] = {}
        return _fail(regr_err_code, regr_err or "invalid regressions")

    if lock_path_in is not None:
        lock_file = pathlib.Path(str(lock_path_in))
        if not lock_file.is_file():
            violations.append({"code": "ENGINE_LOCK_NOT_FOUND", "message": f"engine.lock not found at {lock_file}", "path": ""})
            commands = []
            trusted = {}
            return _fail("ORACLE_VERSION_MISMATCH", "engine.lock is missing")
        try:
            lock_info = load_engine_lock(lock_file)
        except EngineLockError as exc:
            violations.append({"code": exc.code, "message": str(exc), "path": ""})
            commands = []
            trusted = {}
            return _fail("ORACLE_VERSION_MISMATCH", str(exc))
        actual_lock_sha = sha256_bytes(lock_file.read_bytes())
        if exp_lock_sha and str(exp_lock_sha) != actual_lock_sha:
            commands = []
            trusted = {}
            return _fail("ORACLE_VERSION_MISMATCH", "engine_lock_sha does not match Job R pinned output")
    elif exp_lock_sha or oracle_dir is not None:
        # An expected pin (or an oracle dir) with no lock to verify fails closed.
        if oracle_dir is not None:
            commands = []
            trusted = {}
            return _fail("ORACLE_VERSION_MISMATCH", "engine.lock is missing for pinned verification")

    oracle_sha_actual: str | None = None
    if oracle_dir is not None and pathlib.Path(str(oracle_dir)).is_dir():
        oracle_sha_actual = _git_head_sha(pathlib.Path(str(oracle_dir)))
    if exp_oracle_sha:
        if oracle_sha_actual is None:
            # No git checkout to compare: the pinned value is carried forward
            # only when no oracle directory was supplied at all.
            if oracle_dir is not None:
                commands = []
                trusted = {}
                return _fail("ORACLE_VERSION_MISMATCH", "oracle repo SHA could not be determined")
            oracle_sha_actual = str(exp_oracle_sha)
        elif str(exp_oracle_sha) != oracle_sha_actual:
            commands = []
            trusted = {}
            return _fail("ORACLE_VERSION_MISMATCH", "oracle_repo_sha does not match Job R pinned output")

    if exp_regr_sha and regr_sha_actual and str(exp_regr_sha) != regr_sha_actual:
        commands = []
        trusted = {}
        return _fail("ORACLE_VERSION_MISMATCH", "regressions_sha does not match Job R pinned output")

    # Trusted images ---------------------------------------------------------
    commands = []
    trusted = {}
    specs: list[Any] = []
    for source in (trusted_images, _handoff_get(handoff, "trusted_images"), grader_image, twin_image, twin_images, kwargs.get("trusted_image")):
        if source is None:
            continue
        if isinstance(source, Mapping):
            # Either a single spec or a name -> spec/image mapping.
            if any(k in source for k in ("image_ref", "ref", "dockerfile", "image")) and not all(isinstance(v, (str, Mapping)) for v in source.values()):
                specs.append(source)
            elif any(k in source for k in ("image_ref", "ref", "dockerfile")):
                specs.append(source)
            else:
                for name_key, spec_val in source.items():
                    if isinstance(spec_val, Mapping):
                        entry = dict(spec_val)
                        entry.setdefault("name", str(name_key))
                        specs.append(entry)
                    elif isinstance(spec_val, str):
                        specs.append({"name": str(name_key), "image_ref": spec_val})
        elif isinstance(source, (list, tuple)):
            specs.extend(list(source))
        elif isinstance(source, str):
            specs.append(source)

    exe = executor or docker_executor or kwargs.get("executor")
    iid_root = pathlib.Path(iid_dir) if iid_dir else (pathlib.Path(work_dir) / "iid" if work_dir else None)
    if iid_root is not None:
        iid_root.mkdir(parents=True, exist_ok=True)
    stage_env = scrub_untrusted_env(dict(env)) if isinstance(env, Mapping) else scrub_untrusted_env(None)

    for index, spec in enumerate(specs):
        if isinstance(spec, str):
            spec = {"name": f"image-{index}", "image_ref": spec}
        if not isinstance(spec, Mapping):
            return _fail("UNPINNED_IMAGE", f"trusted image spec {index} is not a mapping")
        name_value = str(spec.get("name") or spec.get("role") or f"image-{index}")
        ref = spec.get("image_ref") or spec.get("ref")
        dockerfile = spec.get("dockerfile")
        try:
            if dockerfile:
                dockerfile_path = pathlib.Path(str(dockerfile))
                if not dockerfile_path.is_absolute() and oracle_dir is not None:
                    candidate = pathlib.Path(str(oracle_dir)) / dockerfile_path
                    if candidate.is_file():
                        dockerfile_path = candidate
                context = spec.get("context") or str(dockerfile_path.parent)
                iidfile = spec.get("iidfile") or spec.get("iid_file")
                iid_path = pathlib.Path(str(iidfile)) if iidfile else (iid_root / f"{name_value}.iid" if iid_root else pathlib.Path(f"{name_value}.iid"))
                if iid_root is not None:
                    iid_path.parent.mkdir(parents=True, exist_ok=True)
                cmd = build_trusted_image_cmd(
                    dockerfile_path, context, iidfile_path=iid_path,
                    base_image_refs=spec.get("base_image_refs"),
                    image_tag=spec.get("image_tag") or spec.get("tag"),
                    target_stage=spec.get("target_stage"),
                )
                commands.append(list(cmd))
                if exe is not None:
                    completed = exe.run(cmd, env=stage_env, timeout=600)
                    if getattr(completed, "returncode", 1) != 0:
                        return _fail("TRUSTED_IMAGE_BUILD_FAILED", f"trusted image build failed for {name_value}")
                    trusted[name_value] = read_validated_iidfile(iid_path)
                elif iid_path.is_file():
                    trusted[name_value] = read_validated_iidfile(iid_path)
                else:
                    return _fail("TRUSTED_IMAGE_BUILD_FAILED", f"no executor and no iidfile for {name_value}")
            elif ref:
                image_ref = validate_digest_pinned_ref(str(ref))
                cmd = pull_digest_pinned_image_cmd(image_ref)
                commands.append(list(cmd))
                if exe is not None:
                    completed = exe.run(cmd, env=stage_env, timeout=600)
                    if getattr(completed, "returncode", 1) != 0:
                        return _fail("TRUSTED_IMAGE_PULL_FAILED", f"trusted image pull failed for {name_value}")
                trusted[name_value] = "sha256:" + image_ref.split("@sha256:", 1)[1]
            else:
                return _fail("UNPINNED_IMAGE", f"trusted image spec {name_value!r} has neither ref nor dockerfile")
        except Exception as exc:
            code = getattr(exc, "code", None) or type(exc).__name__
            if code == "UNPINNED_IMAGE" or "UNPINNED" in str(code):
                return _fail("UNPINNED_IMAGE", str(exc))
            return _fail(str(code) if isinstance(code, str) else "TRUSTED_IMAGE_FAILED", str(exc))

    return {
        "passed": True, "status": "PASS", "code": None, "failure_class": None,
        "step": "prepare_oracle", "secrets": "GITHUB_TOKEN_ONLY",
        "engine_lock": lock_info, "engine_lock_sha": actual_lock_sha,
        "oracle_repo_sha": oracle_sha_actual or (str(exp_oracle_sha) if exp_oracle_sha else None),
        "regressions_sha": regr_sha_actual or (str(exp_regr_sha) if exp_regr_sha else None),
        "regressions": regr_rows, "trusted_images": trusted, "image_ids": trusted,
        "grader_image_id": trusted.get("grader"), "commands": commands, "violations": [],
    }


# ---------------------------------------------------------------------------
# Step 2b: offline grading + white-box hygiene
# ---------------------------------------------------------------------------


def _run_unit_tests_local(workspace: pathlib.Path, config: Mapping[str, Any], env_base: Mapping[str, str] | None) -> tuple[list[dict[str, Any]] | None, bool, str | None]:
    """Offline toy-harness runner only (explicit local mode). Never production."""
    unit_cfg = config.get("unit_tests") if isinstance(config, Mapping) else None
    if not isinstance(unit_cfg, Mapping) or not unit_cfg.get("command"):
        return [], False, None
    junit_dir = workspace / ".oracle-junit"
    try:
        junit_dir.mkdir(parents=True, exist_ok=True)
        argv, junit_path = build_unit_test_command(unit_cfg, junit_dir=str(junit_dir))
    except Exception:
        return [], False, None
    argv = [str(a) for a in argv]
    if argv and argv[0] == "pytest":
        argv = [sys.executable, "-m", "pytest", *argv[1:]]
    env_extra: dict[str, str] = {}
    src = workspace / "src"
    if src.is_dir():
        env_extra["PYTHONPATH"] = str(src)
    env = scrub_untrusted_env(dict(env_base) if isinstance(env_base, Mapping) else None, env_extra)
    # scrub keeps an explicit PYTHONPATH extra even though it is not allowlisted ambient.
    if "PYTHONPATH" in env_extra:
        env["PYTHONPATH"] = env_extra["PYTHONPATH"]
    try:
        completed = subprocess.run(argv, cwd=str(workspace), env=env, capture_output=True, text=True, timeout=300, check=False)
    except Exception:
        return [], False, None
    jp = pathlib.Path(junit_path)
    if not jp.is_file():
        # Fail closed: an exit-0 process that never produced the expected
        # JUnit XML must never read as a vacuous PASS with empty rows.
        return None, False, "JUNIT_XML_MISSING"
    try:
        rows = parse_junit_xml(jp)
    except Exception:
        return None, False, "JUNIT_PARSE_ERROR"
    return rows, completed.returncode == 0, None


def _resolve_unit_executor(executor: Any, orchestrator: Any) -> Any:
    if executor is not None:
        return executor
    if orchestrator is not None:
        inner = getattr(orchestrator, "executor", None)
        if inner is not None:
            return inner
        if callable(getattr(orchestrator, "run", None)):
            return orchestrator
    return SubprocessDockerExecutor()


class _UnitContainerResult(tuple):
    """Four-tuple ``(rows, passed, error_code, command)`` with infra metadata.

    Unpacks exactly like the historical plain tuple while also carrying
    ``infra_error`` / ``code`` / ``chargeable`` attributes, so Docker
    daemon or executor transport failures can be told apart from a missing
    image configuration or a genuine test failure upstream.
    """

    def __new__(
        cls,
        rows: list[dict[str, Any]] | None,
        passed: bool,
        error_code: str | None,
        command: list[str] | None,
        *,
        infra_error: bool = False,
        code: str | None = None,
        chargeable: bool = True,
    ) -> "_UnitContainerResult":
        self = super().__new__(cls, (rows, passed, error_code, command))
        self.rows = rows
        self.passed = passed
        self.error_code = error_code
        self.command = command
        self.infra_error = bool(infra_error)
        self.code = code or error_code
        self.chargeable = bool(chargeable)
        return self


def _unit_container_infra_result(command: list[str]) -> _UnitContainerResult:
    return _UnitContainerResult(
        None,
        False,
        "INFRA_OUTAGE",
        list(command),
        infra_error=True,
        code="INFRA_OUTAGE",
        chargeable=False,
    )


def _run_unit_tests_container(
    image: Any,
    config: Mapping[str, Any],
    env_base: Mapping[str, str] | None,
    executor: Any,
) -> _UnitContainerResult:
    """Production runner: unit tests only inside a hardened SUT container."""
    unit_cfg = config.get("unit_tests") if isinstance(config, Mapping) else None
    if not isinstance(unit_cfg, Mapping) or not unit_cfg.get("command"):
        return _UnitContainerResult([], False, None, None)
    if not image or not isinstance(image, str):
        return _UnitContainerResult(None, False, "UNIT_TEST_CONTAINER_REQUIRED", None)
    try:
        argv, junit_container_path = build_unit_test_command(unit_cfg, junit_dir="/oracle-out")
    except Exception:
        return _UnitContainerResult([], False, None, None)
    argv = [str(a) for a in argv]
    junit_name = pathlib.Path(junit_container_path).name
    fresh_dir = pathlib.Path(tempfile.mkdtemp(prefix="oracle-unit-out-"))
    try:
        cmd = build_sut_run_cmd(
            image,
            network="none",
            container_hardening={"read_only_rootfs": True, "cap_drop_all": True},
            config=dict(config),
            case_output_dir=fresh_dir,
            command=argv,
        )
    except Exception:
        return _UnitContainerResult(None, False, "UNIT_TEST_CONTAINER_REQUIRED", None)
    exe = _resolve_unit_executor(executor, None)
    env = scrub_untrusted_env(dict(env_base) if isinstance(env_base, Mapping) else None)
    try:
        completed = exe.run(cmd, env=env, timeout=300)
    except TypeError:
        # Executor without the env/timeout keyword shape: retry bare, but a
        # failure on the retry is still an infra outage.
        try:
            completed = exe.run(cmd)
        except Exception:
            return _unit_container_infra_result(list(cmd))
    except Exception:
        # Docker daemon / executor transport failure (DockerRuntimeError,
        # OSError, timeouts, or any other executor-side blow-up): not the
        # Builder's fault, so Step 3 must refund (INFRA_OUTAGE) instead of
        # charging.  UNIT_TEST_CONTAINER_REQUIRED is reserved above for a
        # missing or unusable image configuration.
        return _unit_container_infra_result(list(cmd))
    host_junit = fresh_dir / junit_name
    rc = getattr(completed, "returncode", 1)
    stderr_text = str(getattr(completed, "stderr", "") or "").lower()
    _docker_infra_markers = (
        "cannot connect to the docker daemon",
        "is the docker daemon running",
        "error during connect",
        "failed to connect to the docker api",
        "no such image",
        "unable to find image",
        "docker: error response from daemon",
    )
    if not host_junit.is_file() and (
        rc in (125, 126, 127)
        or any(marker in stderr_text for marker in _docker_infra_markers)
    ):
        return _unit_container_infra_result(list(cmd))
    if not host_junit.is_file():
        # Fail closed: exit 0 without the expected JUnit XML is never a
        # vacuous PASS (rows=[] + passed=True would mask missing tests).
        return _UnitContainerResult(None, False, "JUNIT_XML_MISSING", list(cmd))
    try:
        rows = parse_junit_xml(host_junit)
    except Exception:
        return _UnitContainerResult(None, False, "JUNIT_PARSE_ERROR", list(cmd))
    ok = getattr(completed, "returncode", 1) == 0
    return _UnitContainerResult(rows, ok, None, list(cmd))


def _call_unit_test_runner(runner: Any, workspace: pathlib.Path, config: Mapping[str, Any], env_base: Any) -> tuple[list[dict[str, Any]] | None, bool, str | None]:
    """Call an explicit test callback with whatever shape it accepts."""
    available: dict[str, Any] = {
        "workspace": workspace,
        "workspace_dir": workspace,
        "config": dict(config) if isinstance(config, Mapping) else config,
        "env": env_base,
        "env_base": env_base,
    }
    try:
        params = inspect.signature(runner).parameters
        accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params, accepts_kw = {}, True
    attempts: list[Callable[[], Any]] = []
    if accepts_kw or params:
        kw = {k: v for k, v in available.items() if accepts_kw or k in params}
        if kw:
            attempts.append(lambda kw=kw: runner(**kw))
    attempts.append(lambda: runner(workspace, dict(config), env_base))
    attempts.append(lambda: runner(workspace, dict(config)))
    attempts.append(lambda: runner(workspace))
    result: Any = None
    last_exc: Exception | None = None
    for attempt in attempts:
        try:
            result = attempt()
            break
        except TypeError as exc:
            last_exc = exc
            continue
    else:
        _ = last_exc
        return None, False, "JUNIT_PARSE_ERROR"
    if isinstance(result, tuple) and len(result) == 3:
        rows_value, ok_value, err_value = result
        return rows_value, bool(ok_value), (str(err_value) if err_value else None)  # type: ignore[return-value]
    if isinstance(result, tuple) and len(result) == 2:
        rows_value, ok_value = result
        return rows_value, bool(ok_value), None  # type: ignore[return-value]
    if isinstance(result, Mapping):
        rows_value = result.get("rows") or result.get("testcases") or result.get("head_rows") or []
        return rows_value, bool(result.get("passed", result.get("ok", False))), None  # type: ignore[return-value]
    if isinstance(result, list):
        return result, all(str(r.get("status")) == "passed" for r in result if isinstance(r, Mapping)), None
    return [], bool(result), None


def _whitebox_hygiene(
    *,
    config: Mapping[str, Any],
    contract: Mapping[str, Any],
    repo_dir: Any,
    base_sha: Any,
    head_sha: Any,
    sut_workspace: pathlib.Path | None,
    rc_workspace: pathlib.Path | None,
    head_rows: Any,
    rc_rows: Any,
    head_junit: Any,
    rc_junit: Any,
    head_passed: Any,
    added_tests: Any,
    mutation_runner: Any,
    env: Mapping[str, str] | None,
    local: bool | None = None,
    mode: str | None = None,
    executor: Any = None,
    orchestrator: Any = None,
    service_image_ids: Mapping[str, Any] | None = None,
    unit_test_runner: Any = None,
    run_unit_tests: Any = None,
) -> dict[str, Any]:
    unit_cfg = config.get("unit_tests") if isinstance(config.get("unit_tests"), Mapping) else {}
    mutation_cfg = unit_cfg.get("mutation_gate") if isinstance(unit_cfg.get("mutation_gate"), Mapping) else {}
    rc_enabled = unit_cfg.get("reverse_classical_enabled") is True
    mutation_enabled = isinstance(mutation_cfg, Mapping) and mutation_cfg.get("enabled") is True
    change_type = str(contract.get("change_type") or "feature")
    if not rc_enabled and not mutation_enabled:
        return {
            "status": "NOT_RUN", "passed": True, "blocking": False,
            "reverse_classical": {"status": "NOT_RUN", "passed": True, "violations": []},
            "mutation_gate": {"status": "NOT_RUN", "passed": True, "blocking": False},
        }

    rc_result: dict[str, Any] | None = None
    unit_infra = False
    explicit = any(v is not None for v in (head_rows, rc_rows, head_junit, rc_junit, added_tests, head_passed))
    if explicit:
        rc_result = evaluate_reverse_classical(
            head_rows, rc_rows, added_tests,
            change_type=change_type, config=dict(config),
            repo_dir=repo_dir, base_sha=str(base_sha) if base_sha else None,
            head_sha=str(head_sha) if head_sha else None,
            head_junit=head_junit, rc_junit=rc_junit,
            head_passed=head_passed if isinstance(head_passed, bool) else None,
        )
    elif repo_dir and base_sha and head_sha and sut_workspace is not None:
        # Only auto-run when the configured test path exists in the workspace.
        command = unit_cfg.get("command") if isinstance(unit_cfg, Mapping) else None
        test_target_ok = False
        if isinstance(command, (list, tuple)) and command:
            for token in command:
                text = str(token)
                if text.startswith("-"):
                    continue
                cand = sut_workspace / text
                if cand.exists():
                    test_target_ok = True
                    break
            if not test_target_ok and (sut_workspace / "tests").is_dir():
                test_target_ok = True
        if test_target_ok:
            try:
                discovered = discover_added_or_modified_tests(repo_dir, str(base_sha), str(head_sha), dict(config))
            except Exception:
                discovered = added_tests or []
            images_map: dict[str, Any] = dict(service_image_ids) if isinstance(service_image_ids, Mapping) else {}
            runner_cb = unit_test_runner if unit_test_runner is not None else run_unit_tests
            is_local = local is True or mode == "local"
            unit_errors: list[str] = []

            def _auto_run(ws: pathlib.Path, *, is_rc: bool) -> tuple[list[dict[str, Any]] | None, bool]:
                nonlocal unit_infra
                if runner_cb is not None:
                    rows_cb, ok_cb, err_cb = _call_unit_test_runner(runner_cb, ws, dict(config), env)
                    if err_cb:
                        unit_errors.append(err_cb)
                    if err_cb == "INFRA_OUTAGE":
                        unit_infra = True
                    return rows_cb, ok_cb
                if is_local:
                    rows_l, ok_l, err_l = _run_unit_tests_local(ws, dict(config), env)
                    if err_l:
                        unit_errors.append(err_l)
                    if err_l == "INFRA_OUTAGE":
                        unit_infra = True
                    return rows_l, ok_l
                if is_rc:
                    image_sel = images_map.get("rc-image") or images_map.get("rc_image")
                else:
                    image_sel = (
                        images_map.get("unit_tests")
                        or images_map.get(str(unit_cfg.get("target_stage") or ""))
                        or images_map.get(str(unit_cfg.get("service") or ""))
                    )
                container_result = _run_unit_tests_container(
                    image_sel, dict(config), env,
                    _resolve_unit_executor(executor, orchestrator),
                )
                rows_c, ok_c, err_c, _cmd_c = container_result
                if err_c:
                    unit_errors.append(err_c)
                if getattr(container_result, "infra_error", False) or err_c == "INFRA_OUTAGE":
                    unit_infra = True
                return rows_c, ok_c

            head_local_rows, head_ok = _auto_run(sut_workspace, is_rc=False)
            if unit_errors:
                head_ok = False
            if not discovered:
                rc_result = evaluate_reverse_classical(
                    head_local_rows, [], [],
                    change_type=change_type, config=dict(config), head_passed=head_ok if isinstance(head_ok, bool) else False,
                )
            else:
                rc_local_rows: list[dict[str, Any]] | None = []
                if rc_workspace is not None and (rc_workspace / "tests").is_dir():
                    rc_local_rows, _rc_ok = _auto_run(rc_workspace, is_rc=True)
                    if unit_errors:
                        rc_local_rows = rc_local_rows if rc_local_rows is not None else []
                try:
                    added_source = discover_added_source_symbols(repo_dir, str(base_sha), str(head_sha), dict(config))
                except Exception:
                    added_source = None
                rc_result = evaluate_reverse_classical(
                    head_local_rows, rc_local_rows, discovered,
                    change_type=change_type, config=dict(config),
                    added_source_symbols=added_source, head_passed=head_ok if isinstance(head_ok, bool) else False,
                )
            if unit_errors:
                rc_result = dict(rc_result)
                violations_list = list(rc_result.get("violations") or [])
                codes_list = list(rc_result.get("failure_codes") or [])
                for err_code in dict.fromkeys(unit_errors):
                    if err_code not in codes_list:
                        codes_list.append(err_code)
                    violations_list.append({"code": err_code, "message": f"unit test execution failed closed: {err_code}", "path": ""})
                rc_result["violations"] = violations_list
                rc_result["failure_codes"] = sorted(set(codes_list))
                rc_result["passed"] = False
                rc_result["blocking"] = True
                rc_result["status"] = "FAIL"
            if unit_infra:
                rc_result = dict(rc_result)
                rc_result["infra_error"] = True
                rc_result["code"] = "INFRA_OUTAGE"
                rc_result["reason"] = "INFRA_OUTAGE"
                rc_result["chargeable"] = False
                infra_codes = list(rc_result.get("failure_codes") or [])
                if "INFRA_OUTAGE" not in infra_codes:
                    infra_codes.append("INFRA_OUTAGE")
                rc_result["failure_codes"] = sorted(set(infra_codes))
                rc_result["passed"] = False
                rc_result["blocking"] = True
                rc_result["status"] = "FAIL"
    if rc_result is None:
        rc_result = {"status": "NOT_RUN", "passed": True, "blocking": False, "violations": [], "failure_codes": []}

    mutation_result: dict[str, Any] = {"status": "NOT_RUN", "passed": True, "blocking": False}
    if mutation_enabled and rc_result.get("passed", True):
        if mutation_runner is not None or mutation_cfg.get("image"):
            try:
                mutation_result = evaluate_mutation_gate(
                    dict(mutation_cfg), runner=mutation_runner,
                    repo_dir=repo_dir, base_sha=str(base_sha) if base_sha else None,
                    head_sha=str(head_sha) if head_sha else None, config=dict(config),
                    image=str(mutation_cfg["image"]) if mutation_cfg.get("image") else None,
                )
            except Exception as exc:
                mutation_result = {"status": "FAIL", "passed": False, "blocking": mutation_cfg.get("blocking") is True,
                                   "violations": [{"code": "MUTATION_GATE_ERROR", "message": type(exc).__name__, "path": ""}],
                                   "failure_codes": ["MUTATION_GATE_ERROR"]}
    passed = bool(rc_result.get("passed", True)) and bool(mutation_result.get("passed", True))
    blocking = bool(rc_result.get("blocking", False) and not rc_result.get("passed", True)) or bool(mutation_result.get("blocking", False) and not mutation_result.get("passed", True))
    status = "PASS" if passed else "FAIL"
    if rc_result.get("status") == "NOT_RUN" and mutation_result.get("status") == "NOT_RUN":
        status = "NOT_RUN"
    infra = bool(unit_infra or rc_result.get("infra_error") is True)
    return {
        "status": status, "passed": passed, "blocking": blocking,
        "reverse_classical": rc_result, "mutation_gate": mutation_result,
        "failure_codes": list(rc_result.get("failure_codes") or []) + list(mutation_result.get("failure_codes") or []),
        "infra_error": infra,
        "code": "INFRA_OUTAGE" if infra else rc_result.get("code"),
        "reason": "INFRA_OUTAGE" if infra else rc_result.get("reason"),
        "chargeable": False if infra else rc_result.get("chargeable", True),
    }


def run_job_g_step2b_grade(
    contract: Any = None,
    config: Any = None,
    *,
    workspace_dir: Any = None,
    sut_workspace_dir: Any = None,
    rc_workspace_dir: Any = None,
    repo_dir: Any = None,
    base_sha: Any = None,
    head_sha: Any = None,
    invoke_seam: Callable[..., Any] | None = None,
    seam_invoker: Any = None,
    seams: Any = None,
    context: Any = None,
    seam_context: Any = None,
    twin_clients: Any = None,
    postgres_backend: Any = None,
    view_snapshots: Any = None,
    dataset_roots: Any = None,
    regressions: Any = None,
    ephemeral_seed: str | None = None,
    contract_sha256: str | None = None,
    contract_path: Any = None,
    work_dir: Any = None,
    out_dir: Any = None,
    private_out_dir: Any = None,
    env: Mapping[str, str] | None = None,
    orchestrator: Any = None,
    executor: Any = None,
    network: str | None = None,
    head_rows: Any = None,
    rc_rows: Any = None,
    head_junit: Any = None,
    rc_junit: Any = None,
    head_passed: Any = None,
    added_tests: Any = None,
    mutation_runner: Any = None,
    run_unit_tests: Any = None,
    unit_test_runner: Any = None,
    trusted_images: Any = None,
    max_grade_seconds: float | None = None,
    local: bool | None = None,
    mode: str | None = None,
    service_image_ids: Mapping[str, str] | None = None,
    built_images: Mapping[str, str] | None = None,
    handoff: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Step 2b (zero secrets): offline holdout grading + white-box hygiene."""

    if isinstance(contract, (str, pathlib.Path)) and contract_path is None:
        contract_path = contract
        contract = None
    contract_dict = _load_mapping(contract) or _load_mapping(contract_path) or {}
    if contract is None and contract_path is not None:
        cpath = pathlib.Path(str(contract_path))
        contract_bytes_for_sha = cpath.read_bytes() if cpath.is_file() else None
    else:
        contract_bytes_for_sha = None
    if config is not None and isinstance(config, (str, pathlib.Path)):
        config = _load_mapping(config) or {}
    workspace_in = sut_workspace_dir or workspace_dir or _pick(kwargs, "sut_workspace", "workspace", "source_dir")
    workspace_path = pathlib.Path(str(workspace_in)) if workspace_in else None
    if workspace_path is None and repo_dir:
        workspace_path = pathlib.Path(str(repo_dir))
    config_dict: dict[str, Any] = dict(config) if isinstance(config, Mapping) else {}
    if not config_dict:
        # Never load oracle.config.yaml from the untrusted head workspace.
        base_cfg = _handoff_get(handoff, "base_config") or _handoff_get(kwargs.get("manifest"), "base_config")
        if isinstance(base_cfg, Mapping) and base_cfg:
            config_dict = dict(base_cfg)
        else:
            synth = _synthetic_raw(
                contract_dict, failure_class="HARNESS_OR_STARTUP_FAILURE",
                code="MISSING_BASE_CONFIG", category="config", invariant="trusted_base_config",
                head_sha=str(head_sha) if head_sha else None,
                contract_sha=str(contract_sha256) if contract_sha256 else None,
            )
            return {
                "passed": False, "verdict": "FAIL", "status": "MISSING_BASE_CONFIG",
                "code": "MISSING_BASE_CONFIG", "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                "chargeable": False, "reason": "INFRA_OUTAGE", "outcome": "refunded",
                "step": "grade", "secrets": "NONE",
                "grade": {}, "grade_result": {}, "raw_result_bundle": synth,
                "whitebox_hygiene": {"status": "FAIL", "passed": False, "blocking": True, "failure_codes": ["MISSING_BASE_CONFIG"]},
                "whitebox": {"status": "FAIL", "passed": False, "blocking": True, "failure_codes": ["MISSING_BASE_CONFIG"]},
                "summary": synth.get("summary"), "failures": synth.get("failures"),
                "contract_sha256": str(contract_sha256 or ""),
                "sut_workspace_dir": str(workspace_path) if workspace_path else None,
            }
    rc_workspace = pathlib.Path(str(rc_workspace_dir)) if rc_workspace_dir else None
    if rc_workspace is None and kwargs.get("rc_workspace"):
        rc_workspace = pathlib.Path(str(kwargs["rc_workspace"]))
    env = env if env is not None else kwargs.get("env")
    assert_zero_secrets(env, stage="job_g_step2b_grade")

    sha_value = contract_sha256 or kwargs.get("contract_sha256")
    if not sha_value:
        if contract_bytes_for_sha is not None:
            sha_value = sha256_bytes(contract_bytes_for_sha)
        elif contract_dict:
            sha_value = sha256_bytes(dump_yaml(contract_dict).encode("utf-8"))
        else:
            sha_value = ""

    roots_in = dataset_roots if dataset_roots is not None else kwargs.get("dataset_roots")
    roots: list[pathlib.Path] = []
    if roots_in is not None:
        if isinstance(roots_in, (str, pathlib.Path)):
            roots_in = [roots_in]
        roots = [pathlib.Path(str(r)) for r in roots_in]
    elif workspace_path is not None:
        for cand in (workspace_path / "datasets", workspace_path):
            if cand.is_dir():
                roots.append(cand)

    images: dict[str, str] = {}
    for src in (service_image_ids, built_images, kwargs.get("service_image_ids"), kwargs.get("built_images"), kwargs.get("images"), _handoff_get(handoff, "built_images"), _handoff_get(handoff, "service_image_ids"), _handoff_get(handoff, "images")):
        if isinstance(src, Mapping):
            images.update({str(k): str(v) for k, v in src.items() if isinstance(v, str)})
    trusted_map: dict[str, str] = {}
    for src in (trusted_images, kwargs.get("trusted_images"), _handoff_get(handoff, "trusted_images")):
        if isinstance(src, Mapping):
            for _tk, _tv in src.items():
                if isinstance(_tv, str):
                    trusted_map[str(_tk)] = _tv
                elif isinstance(_tv, Mapping) and isinstance(_tv.get("image_id"), str):
                    trusted_map[str(_tk)] = str(_tv["image_id"])

    network_name = network or kwargs.get("network_name") or "sut-net"
    network_created = False
    orch = orchestrator or kwargs.get("docker_orchestrator")
    if orch is not None and network_name not in {None, "none"}:
        create_fn = getattr(orch, "create_internal_network", None) or getattr(orch, "create_network", None)
        if callable(create_fn):
            try:
                create_fn(str(network_name))
                network_created = True
            except TypeError:
                create_fn()
                network_created = True

    invoker_obj: Any = None
    created_invoker = False
    if seam_invoker is not None:
        invoker_obj = seam_invoker
    elif invoke_seam is not None:
        invoker_obj = invoke_seam
    elif seams is not None and hasattr(seams, "__call__"):
        invoker_obj = seams
    elif context is not None and hasattr(context, "__call__"):
        invoker_obj = context
    else:
        snap = view_snapshots if view_snapshots is not None else kwargs.get("snapshots") or kwargs.get("db_snapshots")
        bk = postgres_backend if postgres_backend is not None else kwargs.get("db_backend") or kwargs.get("backend")
        tc = twin_clients if twin_clients is not None else kwargs.get("twins") or kwargs.get("twin_servers")
        invoker_obj = create_seam_invoker(
            config_dict,
            contract=contract_dict or None,
            context=context if context is not None and not hasattr(context, "__call__") else None,
            workspace_dir=workspace_path,
            dataset_roots=roots,
            twin_clients=tc,
            twin_servers=kwargs.get("twin_servers"),
            twin_base_urls=kwargs.get("twin_base_urls"),
            postgres_backend=bk,
            view_snapshots=snap,
            service_image_ids=images or None,
            executor=executor or kwargs.get("docker_executor"),
            trusted_images=trusted_map or None,
            network_managed_externally=network_created,
            base_url=kwargs.get("base_url") or kwargs.get("server_url"),
            local=local, mode=mode,
            max_case_timeout_seconds=kwargs.get("max_case_timeout_seconds"),
            env=env if isinstance(env, Mapping) else None,
            extra_env=kwargs.get("extra_env"),
            regressions=regressions if regressions is not None else (),
        )
        created_invoker = True

    try:
        grade = grade_contract_holdouts(
            contract_dict,
            str(sha_value),
            config=config_dict or None,
            invoke_seam=invoker_obj,
            ephemeral_seed=ephemeral_seed,
            regressions=regressions if regressions is not None else (),
            dataset_roots=roots,
            max_grade_seconds=max_grade_seconds,
        )
    finally:
        try:
            if created_invoker and hasattr(invoker_obj, "close"):
                invoker_obj.close()
        except Exception:
            pass
        if network_created and orch is not None:
            remove_fn = getattr(orch, "remove_network", None) or getattr(orch, "remove_internal_network", None)
            if callable(remove_fn):
                try:
                    remove_fn(str(network_name))
                except Exception:
                    pass

    whitebox = _whitebox_hygiene(
        config=config_dict, contract=contract_dict,
        repo_dir=repo_dir or kwargs.get("repo_dir"),
        base_sha=base_sha or kwargs.get("base_sha"),
        head_sha=head_sha or kwargs.get("head_sha"),
        sut_workspace=workspace_path, rc_workspace=rc_workspace,
        head_rows=head_rows, rc_rows=rc_rows, head_junit=head_junit, rc_junit=rc_junit,
        head_passed=head_passed, added_tests=added_tests,
        mutation_runner=mutation_runner, env=env,
        local=local if local is not None else kwargs.get("local"),
        mode=mode if mode is not None else kwargs.get("mode"),
        executor=executor or kwargs.get("docker_executor"),
        orchestrator=orch,
        service_image_ids=images or None,
        unit_test_runner=unit_test_runner if unit_test_runner is not None else (run_unit_tests if run_unit_tests is not None else kwargs.get("unit_test_runner")),
        run_unit_tests=run_unit_tests if run_unit_tests is not None else kwargs.get("run_unit_tests"),
    )

    raw_bundle = copy.deepcopy(grade.get("raw_result_bundle") or {})
    verdict = str(grade.get("verdict") or raw_bundle.get("verdict") or "FAIL")
    wb_infra = bool(
        whitebox.get("infra_error") is True
        or whitebox.get("code") == "INFRA_OUTAGE"
        or "INFRA_OUTAGE" in (whitebox.get("failure_codes") or [])
    )
    if whitebox.get("blocking") and not whitebox.get("passed", True):
        verdict = "FAIL"
        failures = list(raw_bundle.get("failures") or [])
        packet = contract_dict.get("public_packet") if isinstance(contract_dict.get("public_packet"), Mapping) else {}
        first_ac = "TASK"
        crit = packet.get("acceptance_criteria") if isinstance(packet, Mapping) else None
        if isinstance(crit, list) and crit and isinstance(crit[0], Mapping) and crit[0].get("id"):
            first_ac = str(crit[0]["id"])
        failures.append({
            "ac_id": first_ac, "category": "whitebox_hygiene", "invariant": "reverse_classical",
            "seam": "static", "failure_class": "BEHAVIORAL_ASSERTION_FAILURE",
            "source": "concrete_or_property",
            "chargeable": False if wb_infra else True,
        })
        raw_bundle["failures"] = failures
        raw_bundle["verdict"] = "FAIL"
    raw_bundle["whitebox_hygiene"] = whitebox
    if wb_infra:
        raw_bundle["infra_error"] = True
        raw_bundle["chargeable"] = False
        raw_bundle["code"] = "INFRA_OUTAGE"
        raw_bundle["reason"] = "INFRA_OUTAGE"
        raw_warnings = raw_bundle.get("warnings") if isinstance(raw_bundle.get("warnings"), list) else []
        if "INFRA_OUTAGE" not in raw_warnings:
            raw_warnings = [*raw_warnings, "INFRA_OUTAGE"]
        raw_bundle["warnings"] = raw_warnings

    private_path: str | None = None
    out_root = None
    for cand in (private_out_dir, out_dir, work_dir, kwargs.get("private_dir")):
        if cand:
            out_root = pathlib.Path(str(cand))
            break
    if out_root is None and workspace_path is not None:
        out_root = workspace_path.parent / "private-raw"
    if out_root is not None:
        try:
            out_root.mkdir(parents=True, exist_ok=True)
            bundle_path = out_root / "private-raw-results.json"
            bundle_path.write_text(dump_json({"grade": grade, "raw_result_bundle": raw_bundle, "whitebox_hygiene": whitebox}), encoding="utf-8", newline="\n")
            private_path = str(bundle_path)
        except Exception:
            private_path = None

    return {
        "passed": verdict == "PASS", "verdict": verdict,
        "status": "PASS" if verdict == "PASS" else "FAIL",
        "code": "INFRA_OUTAGE" if wb_infra else (None if verdict == "PASS" else "GRADE_FAILED"),
        "reason": "INFRA_OUTAGE" if wb_infra else None,
        "infra_error": wb_infra,
        "chargeable": False if wb_infra else True,
        "failure_class": None if verdict == "PASS" else ((raw_bundle.get("failures") or [{}])[0].get("failure_class") if raw_bundle.get("failures") else "BEHAVIORAL_ASSERTION_FAILURE"),
        "step": "grade", "secrets": "NONE",
        "grade": grade, "grade_result": grade, "raw_result_bundle": raw_bundle,
        "whitebox_hygiene": whitebox, "whitebox": whitebox,
        "summary": grade.get("summary"), "failures": grade.get("failures"),
        "warnings": grade.get("warnings"),
        "contract_sha256": str(sha_value),
        "network_created": network_created, "network": str(network_name),
        "private_raw_path": private_path, "private_bundle_path": private_path,
        "sut_workspace_dir": str(workspace_path) if workspace_path else None,
        "rc_workspace_dir": str(rc_workspace) if rc_workspace else None,
    }


# ---------------------------------------------------------------------------
# Step 3: verdict (pre-sign re-verification, settlement, sanitizer, case file)
# ---------------------------------------------------------------------------


def _call_lookup(fn: Any, *candidates: Any) -> Any:
    if not callable(fn):
        return fn
    errors: list[Exception] = []
    attempts: list[tuple[Any, ...]] = [()] + [(c,) for c in candidates if c is not None]
    seen: set[tuple[Any, ...]] = set()
    for call_args in attempts:
        if call_args in seen:
            continue
        seen.add(call_args)
        try:
            return fn(*call_args)
        except TypeError as exc:
            errors.append(exc)
            continue
    if errors:
        raise errors[-1]
    return None


def _pr_info(value: Any) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, str):
        return value, None
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return (str(value[0]) if value[0] else None), (str(value[1]) if value[1] else None)
    if isinstance(value, Mapping):
        state = value.get("state") or value.get("status")
        head = value.get("head_sha") or value.get("headSha") or value.get("sha")
        head_obj = value.get("head")
        if isinstance(head_obj, Mapping) and head_obj.get("sha"):
            head = head_obj["sha"]
        elif isinstance(head_obj, str) and not head:
            head = head_obj
        return (str(state) if state else None), (str(head) if head else None)
    return None, None


def _main_info(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("sha", "main_sha", "current_main_sha", "head_sha", "head"):
            val = value.get(key)
            if isinstance(val, str):
                return val
            if isinstance(val, Mapping) and val.get("sha"):
                return str(val["sha"])
    return None


def _persist_if_path(path: Any, state: Mapping[str, Any]) -> None:
    if path:
        try:
            _persist_state(path, state)
        except Exception:
            pass


def run_job_g_step3_verdict(
    contract: Any = None,
    config: Any = None,
    *,
    state: Mapping[str, Any] | None = None,
    state_path: Any = None,
    raw_bundle: Any = None,
    grade_result: Any = None,
    step2b_result: Mapping[str, Any] | None = None,
    step_result: Mapping[str, Any] | None = None,
    handoff: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    attempt_id: str | None = None,
    run_id: Any = None,
    fencing_token: Any = None,
    graded_head_sha: str | None = None,
    head_sha: str | None = None,
    graded_base_sha: str | None = None,
    base_sha: str | None = None,
    head_tree_sha: str | None = None,
    contract_sha256: str | None = None,
    regressions_sha: str | None = None,
    engine_lock_sha: str | None = None,
    oracle_repo_sha: str | None = None,
    content_id: str | None = None,
    pr_lookup: Any = None,
    main_sha_lookup: Any = None,
    pr: Any = None,
    pr_snapshot: Any = None,
    current_main_sha: Any = None,
    main_sha: Any = None,
    current_pr_head_sha: Any = None,
    out_dir: Any = None,
    private_out_dir: Any = None,
    work_dir: Any = None,
    dependency_diff: Any = None,
    whitebox_hygiene: Any = None,
    ephemeral_seeds: Any = None,
    now: _dt.datetime | None = None,
    reason: str | None = None,
    settlement_reason: str | None = None,
    infra_outage: bool = False,
    require_presign_verify: bool = False,
    step2a_result: Mapping[str, Any] | None = None,
    max_slug_chars: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Step 3: re-verify, settle, sanitize, case-file, always release lease."""

    # Positional swap repair for step3(state, contract) style calls.
    def _looks_like_state(value: Any) -> bool:
        return isinstance(value, Mapping) and ("status" in value and "task_id" in value) and "public_packet" not in value and "contract_version" not in value

    def _looks_like_contract(value: Any) -> bool:
        return isinstance(value, Mapping) and ("public_packet" in value or "contract_version" in value)

    if _looks_like_state(contract) and _looks_like_contract(config):
        contract, config, state = config, None, dict(contract)  # type: ignore[assignment]

    contract_dict = _load_mapping(contract) or {}
    if isinstance(config, (str, pathlib.Path)):
        config = _load_mapping(config) or {}
    config_dict: dict[str, Any] = dict(config) if isinstance(config, Mapping) else {}
    handoff_map = handoff or manifest or step_result or {}
    if state is None and state_path is not None:
        loaded_state = _load_mapping(state_path)
        state = loaded_state
    state_dict: dict[str, Any] | None = dict(state) if isinstance(state, Mapping) else None
    # Preserve object identity for callers holding the same state dict: ledger
    # helpers mutate in place, and dict(state) would fork it. Re-bind when the
    # caller passed a real dict.
    if isinstance(state, dict):
        state_dict = state

    fencing_token = fencing_token if fencing_token is not None else _handoff_get(handoff_map, "fencing_token", "lease_fencing_token", "token")
    if fencing_token is None and kwargs.get("fencing_token") is not None:
        fencing_token = kwargs["fencing_token"]
    attempt_id = attempt_id or _handoff_get(handoff_map, "attempt_id")
    run_id = run_id if run_id is not None else _handoff_get(handoff_map, "run_id")
    if run_id is None and state_dict is not None and attempt_id:
        events = state_dict.get("ledger_events")
        if isinstance(events, list):
            for event in reversed(events):
                if isinstance(event, Mapping) and str(event.get("attempt_id")) == str(attempt_id):
                    run_id = event.get("run_id")
                    break

    # Raw bundle extraction.
    raw: dict[str, Any] = {}
    step2b = step2b_result or (step_result if isinstance(step_result, Mapping) and ("raw_result_bundle" in step_result or "grade" in step_result) else None)
    for source in (raw_bundle, grade_result, step2b, kwargs.get("step2b")):
        if isinstance(source, Mapping):
            if isinstance(source.get("raw_result_bundle"), Mapping):
                raw = copy.deepcopy(dict(source["raw_result_bundle"]))
                break
            if isinstance(source.get("grade"), Mapping) and isinstance(source["grade"].get("raw_result_bundle"), Mapping):
                raw = copy.deepcopy(dict(source["grade"]["raw_result_bundle"]))
                break
            raw = copy.deepcopy(dict(source))
            break
    step1_failure = kwargs.get("step1_result") or kwargs.get("build_result") or kwargs.get("step1") or _handoff_get(handoff_map, "step1_result")
    step2a_failure = step2a_result or kwargs.get("step2a_result") or kwargs.get("step2a") or kwargs.get("prepare_result") or _handoff_get(handoff_map, "step2a_result")
    if isinstance(step1_failure, Mapping) and step1_failure.get("passed") is False and not raw:
        fc = str(step1_failure.get("failure_class") or step1_failure.get("code") or "SUT_BUILD_FAILED")
        if fc not in _ALLOWED_FAILURES:
            fc = "SUT_BUILD_FAILED"
        packet = contract_dict.get("public_packet") if isinstance(contract_dict.get("public_packet"), Mapping) else {}
        first_ac = "TASK"
        crit = packet.get("acceptance_criteria") if isinstance(packet, Mapping) else None
        if isinstance(crit, list) and crit and isinstance(crit[0], Mapping) and crit[0].get("id"):
            first_ac = str(crit[0]["id"])
        raw = {
            "task_id": contract_dict.get("task_id") or "TASK",
            "lane": contract_dict.get("lane") or "standard",
            "change_type": contract_dict.get("change_type") or "feature",
            "verdict": "FAIL",
            "summary": {"total_cases": 1, "passed": 0, "failed": 1, "errored": 0},
            "failures": [{"ac_id": first_ac, "category": "sut_build", "invariant": "container_build",
                          "seam": "static", "failure_class": fc, "source": "concrete_or_property"}],
            "cases": [],
            "warnings": [str(step1_failure.get("code") or fc)],
        }
    if not isinstance(raw, dict):
        raw = {}

    graded_head = graded_head_sha or head_sha or _handoff_get(handoff_map, "head_sha", "graded_head_sha") or raw.get("graded_head_sha") or raw.get("head_sha") or ""
    graded_base = graded_base_sha or base_sha or _handoff_get(handoff_map, "graded_base_sha", "base_sha")
    handoff_contract_sha = contract_sha256 or _handoff_get(handoff_map, "contract_sha256") or raw.get("contract_sha256")
    result: dict[str, Any] = {"step": "verdict", "secrets": "ORACLE_JUDGE_AND_GITHUB_TOKEN"}
    settlement: dict[str, Any] | None = None
    lease_released = False
    try:
        # ---- Pre-sign re-verification (anti-TOCTOU) --------------------------
        toctou_code: str | None = None
        pr_value = pr if pr is not None else pr_snapshot if pr_snapshot is not None else kwargs.get("pr_state")
        pr_number = _handoff_get(handoff_map, "pr_number") or kwargs.get("pr_number")
        presign_required = bool(
            require_presign_verify
            or kwargs.get("require_presign_verify")
            or pr_lookup is not None
            or main_sha_lookup is not None
        )
        try:
            if pr_lookup is not None:
                pr_value = _call_lookup(pr_lookup, pr_number, graded_head)
            pr_state_value, pr_head_value = _pr_info(pr_value)
            if current_pr_head_sha and not pr_head_value:
                pr_head_value = str(current_pr_head_sha)
            if kwargs.get("pr_head_sha") and not pr_head_value:
                pr_head_value = str(kwargs.get("pr_head_sha"))
            if presign_required:
                if not pr_state_value or not str(pr_state_value).strip() or not pr_head_value or not str(pr_head_value).strip():
                    toctou_code = "PRESIGN_VERIFY_UNAVAILABLE"
                elif str(pr_state_value).lower() != "open":
                    toctou_code = "SUPERSEDED_BY_NEW_PUSH"
                elif graded_head and str(pr_head_value) != str(graded_head):
                    toctou_code = "SUPERSEDED_BY_NEW_PUSH"
                if toctou_code is None:
                    main_value = current_main_sha if current_main_sha is not None else main_sha if main_sha is not None else kwargs.get("current_main")
                    if main_sha_lookup is not None:
                        main_value = _call_lookup(main_sha_lookup, graded_base)
                    current_main = _main_info(main_value)
                    if not current_main or not str(current_main).strip():
                        toctou_code = "PRESIGN_VERIFY_UNAVAILABLE"
                    elif graded_base and str(current_main) != str(graded_base):
                        toctou_code = "STALE_BASE_REBASE_REQUIRED"
            else:
                if pr_state_value is not None and str(pr_state_value).lower() != "open":
                    toctou_code = "SUPERSEDED_BY_NEW_PUSH"
                elif pr_head_value and graded_head and str(pr_head_value) != str(graded_head):
                    toctou_code = "SUPERSEDED_BY_NEW_PUSH"
                if toctou_code is None:
                    main_value = current_main_sha if current_main_sha is not None else main_sha if main_sha is not None else kwargs.get("current_main")
                    if main_sha_lookup is not None:
                        main_value = _call_lookup(main_sha_lookup, graded_base)
                    current_main = _main_info(main_value)
                    if current_main and graded_base and str(current_main) != str(graded_base):
                        toctou_code = "STALE_BASE_REBASE_REQUIRED"
        except Exception:
            toctou_code = "PRESIGN_VERIFY_UNAVAILABLE" if presign_required else "INFRA_OUTAGE"

        computed_verdict = str(raw.get("verdict") or "FAIL").upper()
        if computed_verdict not in {"PASS", "FAIL"}:
            computed_verdict = "FAIL"
        whitebox_in = whitebox_hygiene or (step2b.get("whitebox_hygiene") if isinstance(step2b, Mapping) else None) or raw.get("whitebox_hygiene")
        if isinstance(whitebox_in, Mapping) and whitebox_in.get("blocking") and whitebox_in.get("passed") is False:
            computed_verdict = "FAIL"

        final_verdict = "FAIL" if toctou_code else computed_verdict
        explicit_reason = settlement_reason or reason or kwargs.get("settlement_reason")
        first_failure = (raw.get("failures") or [{}])[0] if isinstance(raw.get("failures"), list) and raw.get("failures") else {}
        first_class = str(first_failure.get("failure_class") or "") if isinstance(first_failure, Mapping) else ""

        # Upstream infra detection: honour chargeable=False / infra codes
        # carried by failed Step 1 / 2a / 2b results and raw warnings.
        upstream_infra = False
        _infra_exact = {
            "INFRA_OUTAGE", "ORACLE_VERSION_MISMATCH", "SECRET_ISOLATION_VIOLATION",
            "TRUSTED_IMAGE_PULL_FAILED", "TRUSTED_IMAGE_BUILD_FAILED",
            "PRESIGN_VERIFY_UNAVAILABLE",
        }
        for _up in (step1_failure, step2a_failure, step2b):
            if isinstance(_up, Mapping) and _up.get("passed") is False:
                _vals = [str(_up.get(_k) or "") for _k in ("code", "status", "failure_class", "reason")]
                if any(v in _infra_exact or v.startswith("ENGINE_LOCK") for v in _vals):
                    upstream_infra = True
                elif _up.get("chargeable") is False and (
                    str(_up.get("failure_class") or "") == "HARNESS_OR_STARTUP_FAILURE"
                    or str(_up.get("reason") or "") == "INFRA_OUTAGE"
                ):
                    upstream_infra = True
                if _up.get("infra_error") is True:
                    upstream_infra = True
                _wb_up = _up.get("whitebox_hygiene") or _up.get("whitebox")
                if isinstance(_wb_up, Mapping) and (
                    _wb_up.get("infra_error") is True or _wb_up.get("code") == "INFRA_OUTAGE"
                ):
                    upstream_infra = True
        if raw.get("chargeable") is False:
            upstream_infra = True
        if raw.get("infra_error") is True or raw.get("code") == "INFRA_OUTAGE" or raw.get("reason") == "INFRA_OUTAGE":
            upstream_infra = True
        if isinstance(whitebox_in, Mapping) and (
            whitebox_in.get("infra_error") is True or whitebox_in.get("code") == "INFRA_OUTAGE"
        ):
            upstream_infra = True
        if isinstance(first_failure, Mapping) and first_failure.get("chargeable") is False:
            upstream_infra = True
        _raw_warnings = raw.get("warnings") if isinstance(raw.get("warnings"), list) else []
        for _w in _raw_warnings:
            if isinstance(_w, str) and (_w in _infra_exact or _w.startswith("ENGINE_LOCK")):
                upstream_infra = True

        if toctou_code == "PRESIGN_VERIFY_UNAVAILABLE":
            outcome, settle_reason = "refunded", "INFRA_OUTAGE"
        elif toctou_code == "INFRA_OUTAGE":
            outcome, settle_reason = "refunded", "INFRA_OUTAGE"
        elif toctou_code:
            outcome, settle_reason = "refunded", toctou_code
        elif upstream_infra:
            outcome, settle_reason = "refunded", "INFRA_OUTAGE"
        elif infra_outage or kwargs.get("infra_outage") is True:
            outcome, settle_reason = "refunded", "INFRA_OUTAGE"
        elif explicit_reason and str(explicit_reason) in REFUNDABLE_REASONS:
            outcome, settle_reason = "refunded", str(explicit_reason)
        elif first_class in REFUNDABLE_REASONS:
            outcome, settle_reason = "refunded", first_class
        else:
            outcome = "charged"
            settle_reason = str(explicit_reason) if explicit_reason else (first_class or "GRADE_COMPLETED")

        # ---- Ledger settlement (before release) ------------------------------
        if state_dict is not None and attempt_id and run_id is not None and fencing_token is not None:
            try:
                settlement = settle_ledger_attempt(
                    state_dict,
                    attempt_id=str(attempt_id),
                    run_id=run_id,
                    fencing_token=fencing_token,
                    outcome=outcome,  # type: ignore[arg-type]
                    reason=settle_reason,
                    verdict=final_verdict,
                    graded_base_sha=str(graded_base) if graded_base else None,
                    head_tree_sha=str(head_tree_sha or _handoff_get(handoff_map, "head_tree_sha")) if (head_tree_sha or _handoff_get(handoff_map, "head_tree_sha")) else None,
                    contract_sha256=str(handoff_contract_sha) if handoff_contract_sha else None,
                    regressions_sha=str(regressions_sha or _handoff_get(handoff_map, "regressions_sha") or "") or None,
                    engine_lock_sha=str(engine_lock_sha or _handoff_get(handoff_map, "engine_lock_sha") or "") or None,
                    content_id=str(content_id or _handoff_get(handoff_map, "content_id")) if (content_id or _handoff_get(handoff_map, "content_id")) else None,
                    now=now,
                )
            except FencingTokenError:
                settlement = {"settled": False, "code": "FENCING_TOKEN_MISMATCH", "outcome": None, "reason": settle_reason}
                final_verdict = "FAIL"
            except Exception as exc:
                settlement = {"settled": False, "code": "SETTLEMENT_FAILED", "error_type": type(exc).__name__, "reason": settle_reason}

        # ---- Sanitized public payload ----------------------------------------
        lane = str(raw.get("lane") or contract_dict.get("lane") or "standard")
        if lane not in {"fast", "standard", "high-risk"}:
            lane = "standard"
        retries_used = 0
        if state_dict is not None and isinstance(state_dict.get("retries_used"), int):
            retries_used = int(state_dict["retries_used"])
        retry_max = _lane_max_retries(config_dict, lane)
        refunded = bool(settlement and settlement.get("outcome") == "refunded")
        failures: list[dict[str, Any]] = []
        if isinstance(raw.get("failures"), list):
            failures = [dict(f) for f in raw["failures"] if isinstance(f, Mapping)]
        if final_verdict == "FAIL" and not failures:
            packet = contract_dict.get("public_packet") if isinstance(contract_dict.get("public_packet"), Mapping) else {}
            first_ac = "TASK"
            crit = packet.get("acceptance_criteria") if isinstance(packet, Mapping) else None
            if isinstance(crit, list) and crit and isinstance(crit[0], Mapping) and crit[0].get("id"):
                first_ac = str(crit[0]["id"])
            if toctou_code in {"SUPERSEDED_BY_NEW_PUSH", "STALE_BASE_REBASE_REQUIRED", "PRESIGN_VERIFY_UNAVAILABLE"}:
                failures = [{"ac_id": first_ac, "category": "pre_sign_reverification", "invariant": "head_and_base_unchanged",
                             "seam": "static", "failure_class": "HARNESS_OR_STARTUP_FAILURE", "source": "concrete_or_property"}]
            elif first_class in _ALLOWED_FAILURES:
                failures = [{"ac_id": first_ac, "category": "grade_failure", "invariant": "holdout_grade",
                             "seam": "static", "failure_class": first_class, "source": "concrete_or_property"}]
            else:
                failures = [{"ac_id": first_ac, "category": "grade_failure", "invariant": "holdout_grade",
                             "seam": "static", "failure_class": "BEHAVIORAL_ASSERTION_FAILURE", "source": "concrete_or_property"}]
        if toctou_code in {"SUPERSEDED_BY_NEW_PUSH", "STALE_BASE_REBASE_REQUIRED", "PRESIGN_VERIFY_UNAVAILABLE"}:
            # Discard the computed verdict's failures in favour of the
            # re-verification failure.
            packet = contract_dict.get("public_packet") if isinstance(contract_dict.get("public_packet"), Mapping) else {}
            first_ac = "TASK"
            crit = packet.get("acceptance_criteria") if isinstance(packet, Mapping) else None
            if isinstance(crit, list) and crit and isinstance(crit[0], Mapping) and crit[0].get("id"):
                first_ac = str(crit[0]["id"])
            failures = [{"ac_id": first_ac, "category": "pre_sign_reverification", "invariant": "head_and_base_unchanged",
                         "seam": "static", "failure_class": "HARNESS_OR_STARTUP_FAILURE", "source": "concrete_or_property"}]

        summary_in = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else {}
        summary = {
            "total_cases": int(summary_in.get("total_cases") or (len(raw.get("cases") or []) if isinstance(raw.get("cases"), list) else 0) or (1 if final_verdict == "FAIL" else 0)),
            "passed": int(summary_in.get("passed") or 0),
            "failed": int(summary_in.get("failed") or (1 if final_verdict == "FAIL" and failures else 0)),
            "errored": int(summary_in.get("errored") or 0),
        }
        if final_verdict == "FAIL" and summary["failed"] == 0 and summary["errored"] == 0:
            summary["failed"] = len(failures) or 1
            summary["total_cases"] = max(summary["total_cases"], summary["failed"] + summary["passed"])

        sanitized_raw = copy.deepcopy(raw)
        sanitized_raw.update({
            "task_id": raw.get("task_id") or contract_dict.get("task_id") or "TASK",
            "lane": lane,
            "change_type": raw.get("change_type") or contract_dict.get("change_type") or "feature",
            "verdict": final_verdict,
            "graded_head_sha": graded_head,
            "retry_budget": {"used": retries_used, "max": retry_max,
                             "remaining": max(0, retry_max - retries_used), "refunded": refunded},
            "summary": summary,
            "failures": failures,
        })
        slug_limit = max_slug_chars or kwargs.get("max_slug_chars")
        if slug_limit is None:
            budgets = merge_budgets(config_dict)
            slug_limit = budgets.get("sanitizer_max_slug_chars", 96)
        try:
            public_payload = sanitize_grade_bundle(sanitized_raw, contract=contract_dict or None, max_slug_chars=int(slug_limit or 96))
        except Exception:
            fallback_raw = {
                "task_id": sanitized_raw.get("task_id"), "lane": lane,
                "change_type": sanitized_raw.get("change_type"), "verdict": "FAIL",
                "graded_head_sha": graded_head,
                "retry_budget": sanitized_raw["retry_budget"], "summary": summary,
                "failures": [{"ac_id": "sanitizer", "category": "sanitizer_leak_guard",
                              "invariant": "sanitizer_leak_guard", "seam": "sanitizer",
                              "failure_class": "SANITIZER_LEAK_GUARD_TRIPPED", "source": "concrete_or_property"}],
            }
            public_payload = sanitize_grade_bundle(fallback_raw, contract=contract_dict or None, max_slug_chars=int(slug_limit or 96))
            final_verdict = "FAIL"

        try:
            external_id = format_external_id(
                task_id=str(contract_dict.get("task_id") or raw.get("task_id") or ""),
                contract_sha256=str(handoff_contract_sha or ""),
                head_sha=str(graded_head),
                lane=lane,
                regressions_sha=str(regressions_sha or _handoff_get(handoff_map, "regressions_sha") or ""),
                dep_update=bool(_handoff_get(handoff_map, "dep_update") or kwargs.get("dep_update")),
            )
        except Exception:
            task_part = str(contract_dict.get("task_id") or raw.get("task_id") or "TASK")
            external_id = f"{task_part}:{handoff_contract_sha or ''}:{graded_head}"

        # ---- Private case file (14-day retention) ----------------------------
        warnings: list[str] = []
        if isinstance(raw.get("warnings"), list):
            warnings.extend(str(w) for w in raw["warnings"])
        if toctou_code:
            warnings.append(toctou_code)
        ac_rows: list[dict[str, Any]] = []
        packet = contract_dict.get("public_packet") if isinstance(contract_dict.get("public_packet"), Mapping) else {}
        ac_status_map = raw.get("ac_status_map") if isinstance(raw.get("ac_status_map"), Mapping) else {}
        crit = packet.get("acceptance_criteria") if isinstance(packet, Mapping) else None
        cases_list = raw.get("cases") if isinstance(raw.get("cases"), list) else []
        if isinstance(crit, list):
            for ac in crit:
                if not isinstance(ac, Mapping) or not ac.get("id"):
                    continue
                ac_id = str(ac["id"])
                status_value = str(ac_status_map.get(ac_id) or "").upper()
                if status_value not in {"PASS", "FAIL", "UNOBSERVED"}:
                    rows_for_ac = [c for c in cases_list if isinstance(c, Mapping) and c.get("ac_id") == ac_id]
                    if rows_for_ac and all(str(r.get("status")) == "PASS" for r in rows_for_ac):
                        status_value = "PASS"
                    elif rows_for_ac:
                        status_value = "FAIL"
                    else:
                        status_value = "FAIL" if final_verdict == "FAIL" else "UNOBSERVED"
                if toctou_code:
                    status_value = status_value  # evidence rows preserved; banner verdict is FAIL
                ac_rows.append({
                    "ac_id": ac_id, "ac_kind": str(ac.get("ac_kind") or "change"),
                    "status": status_value,
                    "evidence_count": len([c for c in cases_list if isinstance(c, Mapping) and c.get("ac_id") == ac_id]),
                })
        if not ac_rows and isinstance(ac_status_map, Mapping):
            for ac_id, status_value in ac_status_map.items():
                ac_rows.append({"ac_id": str(ac_id), "ac_kind": "change",
                                "status": str(status_value).upper() if str(status_value).upper() in {"PASS", "FAIL"} else "UNOBSERVED",
                                "evidence_count": 0})

        if toctou_code:
            summary_text = f"{toctou_code}: computed verdict discarded before signing."
        elif first_class in {"SUT_BUILD_FAILED", "SUT_BUILD_TIMEOUT"}:
            summary_text = f"{first_class}: SUT build failed before grading."
        else:
            summary_text = f"verdict {final_verdict}: {summary['passed']}/{summary['total_cases']} cases passed."
        if isinstance(step1_failure, Mapping) and step1_failure.get("failure_class") in {"SUT_BUILD_FAILED", "SUT_BUILD_TIMEOUT"}:
            summary_text = f"{step1_failure.get('failure_class')}: SUT build failed before grading."

        case_file: dict[str, Any] | None = None
        case_markdown: str | None = None
        bundle_manifest: dict[str, Any] | None = None
        case_error: str | None = None
        try:
            case_file = build_case_file(
                task_id=str(contract_dict.get("task_id") or raw.get("task_id") or "TASK"),
                verdict=final_verdict,
                audit_status=str(state_dict.get("last_audit_status") or "NOT_RUN") if state_dict else "NOT_RUN",
                audited_head_sha=str(state_dict.get("audited_head_sha") or "") if state_dict else "",
                warnings=warnings,
                summary=summary_text,
                ac_rows=ac_rows,
                examiner_b_only_failures=raw.get("examiner_b_only_failures") or [],
                dependency_diff=dependency_diff if dependency_diff is not None else raw.get("dependency_diff") or _handoff_get(handoff_map, "dependency_diff"),
                whitebox_hygiene=whitebox_in,
                ephemeral_seeds=ephemeral_seeds if ephemeral_seeds is not None else raw.get("ephemeral_seeds") or ({"ephemeral_seed": raw.get("ephemeral_seed")} if raw.get("ephemeral_seed") else {}),
            )
            case_markdown = render_case_file_markdown(case_file)
            bundle_root = None
            for cand in (private_out_dir, out_dir, work_dir, kwargs.get("private_dir")):
                if cand:
                    bundle_root = pathlib.Path(str(cand))
                    break
            if bundle_root is None:
                bundle_root = pathlib.Path("private-case-file")
                if work_dir:
                    bundle_root = pathlib.Path(str(work_dir)) / "private-case-file"
            twin_logs: list[Any] = []
            stderr_parts: list[str] = []
            for case_row in cases_list:
                if not isinstance(case_row, Mapping):
                    continue
                obs_row = case_row.get("observation")
                if isinstance(obs_row, Mapping):
                    if obs_row.get("twin_call_logs") is not None:
                        twin_logs.append(obs_row["twin_call_logs"])
                    if isinstance(obs_row.get("stderr"), str) and obs_row["stderr"]:
                        stderr_parts.append(obs_row["stderr"][:4000])
            bundle_manifest = write_private_evidence_bundle(
                bundle_root, case_file,
                twin_call_logs=twin_logs or None,
                raw_stderr="\n".join(stderr_parts)[:20000] if stderr_parts else None,
                raw_results=raw,
            )
        except Exception as exc:
            case_error = type(exc).__name__

        status_code = toctou_code or ("INFRA_OUTAGE" if upstream_infra else ("PASS" if final_verdict == "PASS" else (first_class or settle_reason or "FAIL")))
        result.update({
            "passed": final_verdict == "PASS" and not toctou_code,
            "verdict": final_verdict,
            "status": status_code,
            "code": toctou_code if toctou_code else (None if final_verdict == "PASS" else settle_reason),
            "reason": settle_reason,
            "failure_class": (failures[0].get("failure_class") if failures and final_verdict == "FAIL" else None),
            "toctou_code": toctou_code,
            "presign_required": presign_required,
            "upstream_infra": upstream_infra,
            "computed_verdict": computed_verdict,
            "settlement": settlement, "ledger_settlement": settlement,
            "settlement_outcome": settlement.get("outcome") if isinstance(settlement, Mapping) else None,
            "public_grade_payload": public_payload, "oracle_grade": public_payload,
            "sanitized_payload": public_payload, "sanitized_bundle": public_payload,
            "external_id": external_id,
            "case_file": case_file, "case_file_markdown": case_markdown,
            "private_bundle": bundle_manifest, "bundle_manifest": bundle_manifest,
            "case_file_error": case_error,
            "retention_days": 14,
            "warnings": warnings,
            "attempt_id": str(attempt_id) if attempt_id else None,
            "run_id": run_id, "fencing_token": fencing_token,
            "graded_head_sha": graded_head, "graded_base_sha": graded_base,
            "contract_sha256": str(handoff_contract_sha or ""),
            "state": state_dict,
        })
        return result
    finally:
        # Unconditional lease release (workflow `if: always()` step semantics).
        if state_dict is not None and fencing_token is not None:
            try:
                released = release_lease(state_dict, fencing_token)
                lease_released = bool(released.get("released"))
            except Exception:
                lease_released = False
        result["lease_released"] = lease_released
        if state_dict is not None:
            result["state"] = state_dict
            target_path = state_path or kwargs.get("state_file")
            if target_path:
                _persist_if_path(target_path, state_dict)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def _synthetic_raw(contract: Mapping[str, Any], *, failure_class: str, code: str, category: str, invariant: str, head_sha: str | None, contract_sha: str | None) -> dict[str, Any]:
    packet = contract.get("public_packet") if isinstance(contract.get("public_packet"), Mapping) else {}
    first_ac = "TASK"
    crit = packet.get("acceptance_criteria") if isinstance(packet, Mapping) else None
    if isinstance(crit, list) and crit and isinstance(crit[0], Mapping) and crit[0].get("id"):
        first_ac = str(crit[0]["id"])
    fc = failure_class if failure_class in _ALLOWED_FAILURES else "HARNESS_OR_STARTUP_FAILURE"
    return {
        "task_id": contract.get("task_id") or "TASK",
        "lane": contract.get("lane") or "standard",
        "change_type": contract.get("change_type") or "feature",
        "verdict": "FAIL",
        "graded_head_sha": head_sha or "",
        "summary": {"total_cases": 1, "passed": 0, "failed": 1, "errored": 0},
        "failures": [{"ac_id": first_ac, "category": category, "invariant": invariant,
                      "seam": "static", "failure_class": fc, "source": "concrete_or_property"}],
        "cases": [], "contract_sha256": contract_sha or "",
        "warnings": [code],
    }


def _local_build_ok(workspace_dir: Any = None, config: Any = None, **kwargs: Any) -> dict[str, str]:
    return {}


def run_job_g_pipeline(
    contract: Any = None,
    config: Any = None,
    *args: Any,
    handoff: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    state_path: Any = None,
    work_dir: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """End-to-end Step 1 -> 2a -> 2b -> 3 coordinator.

    Step 1 failures still flow into Step 3 so the sanitized build failure is
    posted, the retry is charged, a case file is written, and the lease is
    unconditionally released.
    """

    # Positional repair: a lone mapping with archive keys is a handoff.
    if args and handoff is None and isinstance(args[0], Mapping) and ("sut_archive" in args[0] or "attempt_id" in args[0]):
        handoff = dict(args[0])
    handoff_map = handoff or manifest or kwargs.get("job_r_result") or {}
    if isinstance(contract, Mapping) and contract.get("sut_archive") is not None and _handoff_get(contract, "attempt_id") is not None and "task_id" not in contract:
        handoff_map = dict(contract)
        contract = _load_mapping(_handoff_get(handoff_map, "contract_path"))
    contract_dict = _load_mapping(contract) or _load_mapping(_handoff_get(handoff_map, "contract_path")) or {}
    if isinstance(config, (str, pathlib.Path)):
        config = _load_mapping(config) or {}
    config_dict: dict[str, Any] = dict(config) if isinstance(config, Mapping) else {}
    if not config_dict:
        _hb_cfg = _handoff_get(handoff_map, "base_config")
        if isinstance(_hb_cfg, Mapping) and _hb_cfg:
            config_dict = dict(_hb_cfg)
    if state is None and state_path is not None:
        state = _load_mapping(state_path)
    state_dict: dict[str, Any] | None = state if isinstance(state, dict) else (dict(state) if isinstance(state, Mapping) else None)
    if isinstance(state, Mapping) and not isinstance(state, dict):
        state_dict = dict(state)
    elif isinstance(state, dict):
        state_dict = state

    env = kwargs.get("env")
    head_sha = kwargs.get("head_sha") or _handoff_get(handoff_map, "head_sha", "graded_head_sha")
    contract_sha = kwargs.get("contract_sha256") or _handoff_get(handoff_map, "contract_sha256")

    # ---- Step 1 --------------------------------------------------------------
    step1: dict[str, Any]
    try:
        step1 = run_job_g_step1_build(
            kwargs.get("workspace_dir") or kwargs.get("sut_workspace_dir") or kwargs.get("repo_dir"),
            config_dict or None,
            env=env,
            handoff=handoff_map if isinstance(handoff_map, Mapping) else None,
            sut_archive=kwargs.get("sut_archive"),
            sut_archive_sha256=kwargs.get("sut_archive_sha256"),
            rc_archive=kwargs.get("rc_archive"),
            rc_archive_sha256=kwargs.get("rc_archive_sha256"),
            work_dir=work_dir or kwargs.get("work_dir"),
            extract_dir=kwargs.get("extract_dir"),
            builder=kwargs.get("builder") or kwargs.get("build_services") or (_local_build_ok if (kwargs.get("local") or kwargs.get("mode") == "local") and not kwargs.get("orchestrator") and not kwargs.get("docker_orchestrator") and not kwargs.get("executor") and not kwargs.get("docker_executor") else None),
            orchestrator=kwargs.get("orchestrator") or kwargs.get("docker_orchestrator"),
            executor=kwargs.get("executor") or kwargs.get("docker_executor"),
            target_repo=kwargs.get("target_repo"),
            timeout_seconds=kwargs.get("timeout_seconds"),
            rc_workspace_dir=kwargs.get("rc_workspace_dir"),
            iid_dir=kwargs.get("iid_dir"),
        )
    except SecretIsolationError:
        step1 = {"passed": False, "status": "SECRET_ISOLATION_VIOLATION", "code": "SECRET_ISOLATION_VIOLATION",
                 "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
                 "reason": "INFRA_OUTAGE", "outcome": "refunded", "step": "build"}
    except DockerRuntimeError as exc:
        if isinstance(exc, SutBuildError):
            step1 = {"passed": False, "status": "SUT_BUILD_FAILED", "code": "SUT_BUILD_FAILED",
                     "failure_class": "SUT_BUILD_FAILED", "chargeable": True, "step": "build",
                     "error_type": type(exc).__name__}
        else:
            step1 = {"passed": False, "status": "INFRA_OUTAGE", "code": "INFRA_OUTAGE",
                     "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
                     "reason": "INFRA_OUTAGE", "outcome": "refunded", "step": "build",
                     "error_type": type(exc).__name__}
    except Exception as exc:
        step1 = {"passed": False, "status": "SUT_BUILD_FAILED", "code": "SUT_BUILD_FAILED",
                 "failure_class": "SUT_BUILD_FAILED", "chargeable": True, "step": "build",
                 "error_type": type(exc).__name__}

    if not config_dict and isinstance(step1.get("config"), Mapping):
        config_dict = dict(step1["config"])

    # ---- Step 2a -------------------------------------------------------------
    step2a: dict[str, Any] = {"passed": False, "status": "SKIPPED", "code": "STEP1_FAILED", "step": "prepare_oracle"}
    if step1.get("passed"):
        try:
            step2a = run_job_g_step2a_prepare_oracle(
                kwargs.get("oracle_repo_dir") or kwargs.get("oracle_dir"),
                config_dict or None,
                engine_lock_path=kwargs.get("engine_lock_path") or kwargs.get("engine_lock"),
                handoff=handoff_map if isinstance(handoff_map, Mapping) else None,
                expected_engine_lock_sha=kwargs.get("expected_engine_lock_sha") or kwargs.get("engine_lock_sha"),
                expected_oracle_repo_sha=kwargs.get("expected_oracle_repo_sha") or kwargs.get("oracle_repo_sha"),
                expected_regressions_sha=kwargs.get("expected_regressions_sha") or kwargs.get("regressions_sha"),
                regressions=kwargs.get("regressions"),
                regressions_dir=kwargs.get("regressions_dir"),
                regression_files=kwargs.get("regression_files"),
                trusted_images=kwargs.get("trusted_images") or kwargs.get("grader_image"),
                executor=kwargs.get("executor") or kwargs.get("docker_executor"),
                iid_dir=kwargs.get("iid_dir"),
                work_dir=work_dir or kwargs.get("work_dir"),
                env=env,
            )
        except Exception as exc:
            step2a = {"passed": False, "status": "ORACLE_VERSION_MISMATCH", "code": "ORACLE_VERSION_MISMATCH",
                      "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
                      "reason": "INFRA_OUTAGE", "outcome": "refunded", "step": "prepare_oracle",
                      "error_type": type(exc).__name__, "regressions": [], "trusted_images": {}}

    regressions_list = step2a.get("regressions") if isinstance(step2a.get("regressions"), list) else (kwargs.get("regressions") or [])

    # ---- Step 2b -------------------------------------------------------------
    step2b: dict[str, Any] = {"passed": False, "status": "SKIPPED", "code": "PREVIOUS_STEP_FAILED", "step": "grade"}
    raw_for_step3: dict[str, Any] | None = None
    if step1.get("passed") and step2a.get("passed"):
        try:
            step2b = run_job_g_step2b_grade(
                contract_dict or None,
                config_dict or None,
                workspace_dir=step1.get("sut_workspace_dir") or kwargs.get("workspace_dir"),
                rc_workspace_dir=step1.get("rc_workspace_dir") or kwargs.get("rc_workspace_dir"),
                repo_dir=kwargs.get("repo_dir"),
                base_sha=kwargs.get("base_sha") or _handoff_get(handoff_map, "graded_base_sha", "base_sha"),
                head_sha=head_sha,
                invoke_seam=kwargs.get("invoke_seam"),
                seam_invoker=kwargs.get("seam_invoker"),
                context=kwargs.get("context"),
                twin_clients=kwargs.get("twin_clients") or kwargs.get("twins"),
                twin_servers=kwargs.get("twin_servers"),
                twin_base_urls=kwargs.get("twin_base_urls"),
                postgres_backend=kwargs.get("postgres_backend") or kwargs.get("db_backend"),
                view_snapshots=kwargs.get("view_snapshots") or kwargs.get("snapshots"),
                dataset_roots=kwargs.get("dataset_roots"),
                regressions=regressions_list,
                ephemeral_seed=kwargs.get("ephemeral_seed") or _handoff_get(handoff_map, "ephemeral_seed"),
                contract_sha256=contract_sha,
                work_dir=work_dir or kwargs.get("work_dir"),
                private_out_dir=kwargs.get("private_out_dir") or kwargs.get("private_dir"),
                out_dir=kwargs.get("out_dir"),
                env=env,
                orchestrator=kwargs.get("orchestrator") or kwargs.get("docker_orchestrator"),
                executor=kwargs.get("executor") or kwargs.get("docker_executor"),
                head_rows=kwargs.get("head_rows"), rc_rows=kwargs.get("rc_rows"),
                head_junit=kwargs.get("head_junit"), rc_junit=kwargs.get("rc_junit"),
                head_passed=kwargs.get("head_passed"), added_tests=kwargs.get("added_tests"),
                mutation_runner=kwargs.get("mutation_runner"),
                unit_test_runner=kwargs.get("unit_test_runner") or kwargs.get("run_unit_tests"),
                trusted_images=kwargs.get("trusted_images") or step2a.get("trusted_images"),
                max_grade_seconds=kwargs.get("max_grade_seconds"),
                local=kwargs.get("local"), mode=kwargs.get("mode"),
                service_image_ids=step1.get("service_image_ids") or step1.get("built_images"),
                handoff=handoff_map if isinstance(handoff_map, Mapping) else None,
                base_url=kwargs.get("base_url"),
            )
            raw_for_step3 = step2b.get("raw_result_bundle")
        except SecretIsolationError:
            step2b = {"passed": False, "status": "SECRET_ISOLATION_VIOLATION", "code": "SECRET_ISOLATION_VIOLATION",
                      "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
                      "reason": "INFRA_OUTAGE", "outcome": "refunded", "step": "grade", "verdict": "FAIL"}
        except Exception as exc:
            step2b = {"passed": False, "status": "HARNESS_OR_STARTUP_FAILURE", "code": type(exc).__name__,
                      "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
                      "reason": "INFRA_OUTAGE", "outcome": "refunded", "step": "grade", "verdict": "FAIL"}

    if raw_for_step3 is None:
        if not step1.get("passed"):
            fc = str(step1.get("failure_class") or "SUT_BUILD_FAILED")
            raw_for_step3 = _synthetic_raw(contract_dict, failure_class=fc, code=str(step1.get("code") or fc),
                                           category="sut_build", invariant="container_build",
                                           head_sha=str(head_sha) if head_sha else None, contract_sha=str(contract_sha) if contract_sha else None)
        elif not step2a.get("passed"):
            raw_for_step3 = _synthetic_raw(contract_dict, failure_class=str(step2a.get("failure_class") or "HARNESS_OR_STARTUP_FAILURE"),
                                           code=str(step2a.get("code") or "ORACLE_VERSION_MISMATCH"),
                                           category="oracle_prepare", invariant="pinned_oracle_versions",
                                           head_sha=str(head_sha) if head_sha else None, contract_sha=str(contract_sha) if contract_sha else None)
        else:
            raw_for_step3 = _synthetic_raw(contract_dict, failure_class=str(step2b.get("failure_class") or "HARNESS_OR_STARTUP_FAILURE"),
                                           code=str(step2b.get("code") or "GRADE_FAILED"),
                                           category="grade_failure", invariant="holdout_grade",
                                           head_sha=str(head_sha) if head_sha else None, contract_sha=str(contract_sha) if contract_sha else None)

    step1_for_step3 = None if step1.get("passed") else step1
    # ---- Step 3 (always) -------------------------------------------------------
    try:
        step3 = run_job_g_step3_verdict(
            contract_dict or None,
            config_dict or None,
            state=state_dict,
            state_path=state_path,
            raw_bundle=raw_for_step3,
            step2b_result=step2b,
            step2a_result=step2a if not step2a.get("passed") else None,
            require_presign_verify=bool(kwargs.get("require_presign_verify")),
            handoff=handoff_map if isinstance(handoff_map, Mapping) else None,
            attempt_id=kwargs.get("attempt_id") or _handoff_get(handoff_map, "attempt_id"),
            run_id=kwargs.get("run_id") if kwargs.get("run_id") is not None else _handoff_get(handoff_map, "run_id"),
            fencing_token=kwargs.get("fencing_token") if kwargs.get("fencing_token") is not None else _handoff_get(handoff_map, "fencing_token"),
            graded_head_sha=str(head_sha) if head_sha else None,
            graded_base_sha=str(kwargs.get("graded_base_sha") or kwargs.get("base_sha") or _handoff_get(handoff_map, "graded_base_sha", "base_sha")) if (kwargs.get("graded_base_sha") or kwargs.get("base_sha") or _handoff_get(handoff_map, "graded_base_sha", "base_sha")) else None,
            head_tree_sha=kwargs.get("head_tree_sha") or _handoff_get(handoff_map, "head_tree_sha"),
            contract_sha256=str(contract_sha) if contract_sha else None,
            regressions_sha=kwargs.get("regressions_sha") or step2a.get("regressions_sha") or _handoff_get(handoff_map, "regressions_sha"),
            engine_lock_sha=kwargs.get("engine_lock_sha") or step2a.get("engine_lock_sha") or _handoff_get(handoff_map, "engine_lock_sha"),
            content_id=kwargs.get("content_id") or _handoff_get(handoff_map, "content_id"),
            pr_lookup=kwargs.get("pr_lookup"),
            main_sha_lookup=kwargs.get("main_sha_lookup"),
            pr=kwargs.get("pr"),
            current_main_sha=kwargs.get("current_main_sha"),
            out_dir=kwargs.get("out_dir") or work_dir,
            private_out_dir=kwargs.get("private_out_dir") or kwargs.get("private_dir"),
            work_dir=work_dir or kwargs.get("work_dir"),
            dependency_diff=kwargs.get("dependency_diff") or _handoff_get(handoff_map, "dependency_diff"),
            whitebox_hygiene=step2b.get("whitebox_hygiene") if isinstance(step2b, Mapping) else None,
            now=kwargs.get("now"),
            reason=kwargs.get("reason") or kwargs.get("settlement_reason"),
            infra_outage=bool(kwargs.get("infra_outage")),
            step1_result=step1_for_step3,
        )
    except Exception as exc:
        # Emergency unconditional release, mirroring the step3 finally block.
        released = False
        token = kwargs.get("fencing_token") if kwargs.get("fencing_token") is not None else _handoff_get(handoff_map, "fencing_token")
        if state_dict is not None and token is not None:
            try:
                released = bool(release_lease(state_dict, token).get("released"))
            except Exception:
                released = False
            if state_path:
                _persist_if_path(state_path, state_dict)
        step3 = {"passed": False, "verdict": "FAIL", "status": "STEP3_ERROR", "code": "STEP3_ERROR",
                 "error_type": type(exc).__name__, "lease_released": released, "state": state_dict}

    return {
        "passed": bool(step3.get("passed")),
        "verdict": step3.get("verdict") or "FAIL",
        "status": step3.get("status"),
        "code": step3.get("code"),
        "failure_class": step3.get("failure_class"),
        "step1": step1, "build_result": step1, "step1_build": step1,
        "step2a": step2a, "prepare_result": step2a, "step2a_prepare_oracle": step2a,
        "step2b": step2b, "grade_result": step2b.get("grade") or step2b, "step2b_grade": step2b,
        "step3": step3, "verdict_result": step3, "step3_verdict": step3,
        "public_grade_payload": step3.get("public_grade_payload"),
        "oracle_grade": step3.get("oracle_grade") or step3.get("public_grade_payload"),
        "sanitized_payload": step3.get("sanitized_payload") or step3.get("public_grade_payload"),
        "external_id": step3.get("external_id"),
        "case_file": step3.get("case_file"),
        "case_file_markdown": step3.get("case_file_markdown"),
        "private_bundle": step3.get("private_bundle"), "bundle_manifest": step3.get("bundle_manifest"),
        "settlement": step3.get("settlement"), "ledger_settlement": step3.get("ledger_settlement"),
        "lease_released": bool(step3.get("lease_released")),
        "fencing_token": kwargs.get("fencing_token") if kwargs.get("fencing_token") is not None else _handoff_get(handoff_map, "fencing_token"),
        "attempt_id": kwargs.get("attempt_id") or _handoff_get(handoff_map, "attempt_id"),
        "state": state_dict if state_dict is not None else step3.get("state"),
        "warnings": step3.get("warnings") or [],
        "raw_result_bundle": raw_for_step3,
    }


__all__ = [
    "compute_regressions_sha",
    "load_regressions",
    "run_job_g_pipeline",
    "run_job_g_step1_build",
    "run_job_g_step2a_prepare_oracle",
    "run_job_g_step2b_grade",
    "run_job_g_step3_verdict",
]
