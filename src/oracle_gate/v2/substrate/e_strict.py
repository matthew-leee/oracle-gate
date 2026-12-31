"""Job 1A — Deterministic ``E_strict`` Verifier Orchestrator (SPEC-V2.md §2, REQ-04, REQ-06, REQ-09)."""

from __future__ import annotations

import pathlib
import re
import time
from typing import Any, Mapping, Sequence

from ...v2_schemas import RUNG_RANK, validate_v2_schema
from ...yaml_io import StrictLoadError, canonical_sha256, dump_json, load_json_text, sha256_bytes
from . import env_policy as _env_policy
from .env_policy import EStrictError, _finding, build_scrubbed_env, verify_scrubbed_runtime_env
from .preflight import assert_verify_script_outside_candidate, scan_startup_hooks
from .rungs import enforce_verified_at_rung, measure_runtime_rung, resolve_runner_profile
from .sandbox import (
    _compute_staged_tree_hash,
    _git_rev_parse,
    run_isolated_verify_script,
)

_E_STRICT_BOILERPLATE_RE = re.compile(
    r"^(?:set\s+-[-+a-zA-Z0-9\s]+|shopt\s+[^\n]+|export\s+[A-Za-z_][A-Za-z0-9_]*=[^\n]*|"
    r"[A-Za-z_][A-Za-z0-9_]*=[^\n]*|cd\s+[^\n]+|pwd|echo(?:\s+[^\n]*)?|printf\s+[^\n]+|true|:|exit\s+0|sleep\s+\d+(?:\.\d+)?)$"
)


def _check_verify_script_nontrivial(script_path: pathlib.Path, script_text: str) -> list[dict[str, str]]:
    """Reject empty, comment-only, or exit-0-only verify scripts before execution."""

    code_lines = [
        ln.strip()
        for ln in script_text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not code_lines:
        return [
            _finding(
                "conftest.py",
                script_path.name,
                "TRIVIAL_NOOP_VERIFIER: verify script is empty or comment-only",
            )
        ]
    substantive: list[str] = []
    for line in code_lines:
        no_cmt = re.sub(r"\s+#[^'\"]*$", "", line).strip()
        if not _E_STRICT_BOILERPLATE_RE.match(no_cmt):
            substantive.append(no_cmt)
    if not substantive:
        return [
            _finding(
                "conftest.py",
                script_path.name,
                "TRIVIAL_NOOP_VERIFIER: verify script contains only boilerplate/no-op/exit-0 commands",
            )
        ]
    return []


def _parse_verifier_ac_items(
    *,
    pipe_bytes: bytes,
    stdout_text: str,
    expected_ac_ids: Sequence[str],
    declared_rung: str,
    achieved_env_rung: str,
) -> list[dict[str, Any]]:
    """Parse structured per-AC items strictly from the trusted result channel.

    Stdout JSON can NEVER grant PASS (emits ``UNTRUSTED_STDOUT_PASS_CHANNEL``),
    though it may still fail/downgrade fail-closed.
    """

    pipe_text = pipe_bytes.decode("utf-8", "replace").strip()
    pipe_payload: Any = None
    if pipe_text:
        try:
            pipe_payload = load_json_text(pipe_text)
        except StrictLoadError:
            pipe_payload = {"_malformed_pipe": True}

    stdout_payload: Any = None
    stdout_stripped = stdout_text.strip()
    if stdout_stripped.startswith("{"):
        try:
            stdout_payload = load_json_text(stdout_stripped)
        except StrictLoadError:
            stdout_payload = None

    stdout_ac_items: list[dict[str, Any]] = []
    if isinstance(stdout_payload, dict) and isinstance(stdout_payload.get("ac_results"), list):
        stdout_ac_items = [item for item in stdout_payload["ac_results"] if isinstance(item, dict)]

    if pipe_text:
        if (
            isinstance(pipe_payload, dict)
            and isinstance(pipe_payload.get("ac_results"), list)
            and len(pipe_payload["ac_results"]) > 0
            and all(isinstance(item, dict) for item in pipe_payload["ac_results"])
        ):
            return list(pipe_payload["ac_results"])
        return [
            {
                "ac_id": ac_id,
                "status": "ERROR",
                "failure_class": "MALFORMED_VERIFY_OUTPUT",
            }
            for ac_id in (list(expected_ac_ids) or ["AC-1"])
        ]
    if stdout_ac_items:
        out: list[dict[str, Any]] = []
        for item in stdout_ac_items:
            st_raw = str(item.get("status") or "").upper()
            if st_raw in {"FAIL", "ERROR", "BLOCKED"}:
                out.append(dict(item))
            else:
                out.append(
                    {
                        "ac_id": str(item.get("ac_id") or "AC-1"),
                        "status": "FAIL",
                        "declared_rung": item.get("declared_rung") or declared_rung,
                        "verified_at": item.get("verified_at") or achieved_env_rung,
                        "assertions_passed": 0,
                        "assertions_failed": 1,
                        "failure_class": "UNTRUSTED_STDOUT_PASS_CHANNEL",
                    }
                )
        return out
    return []


def run_e_strict(
    *,
    task_id: str,
    candidate_dir: str | pathlib.Path,
    verify_script: str | pathlib.Path,
    declared_rung: str = "cpu_software_gl",
    runner_profile: str = "hosted_cpu",
    achieved_rung_override: str | None = None,
    head_sha: str | None = None,
    tree_hash: str | None = None,
    caller_env: Mapping[str, str] | None = None,
    extra_safe_env: Mapping[str, str] | None = None,
    extra_path_entries: Sequence[str] = (),
    site_packages_dirs: Sequence[str | pathlib.Path] = (),
    approved_pytest_plugins: Sequence[str] = (),
    expected_conftest_hashes: Mapping[str, str] | None = None,
    expected_ac_ids: Sequence[str] = (),
    timeout_seconds: int = 120,
    container_image: str | None = None,
    container_runtime: str = "docker",
    require_container: bool = False,
    require_structured_results: bool = False,
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Execute ``verify.sh`` under Job 1A ``E_strict`` isolation and emit schema-valid JSON."""

    started = time.monotonic()
    profile = resolve_runner_profile(runner_profile)
    measured_rung, _host_probe = measure_runtime_rung(runner_profile)
    if declared_rung not in RUNG_RANK:
        raise EStrictError("INVALID_RUNG", f"invalid declared_rung {declared_rung!r}")
    if require_container and not container_image:
        raise EStrictError(
            "CONTAINER_REQUIRED",
            "require_container=True refuses uncontainerized host subprocess execution; supply --container-image",
        )
    if _env_policy._is_windows_host() and not container_image:
        raise EStrictError(
            "WINDOWS_HOST_UNSUPPORTED",
            "E_strict host subprocess mode is not supported on native Windows; "
            "run inside WSL2 Ubuntu or supply --container-image",
        )

    rung_promotion_attempted = False
    if achieved_rung_override is not None:
        if achieved_rung_override not in RUNG_RANK:
            raise EStrictError("INVALID_RUNG", f"invalid achieved_rung {achieved_rung_override!r}")
        if RUNG_RANK[achieved_rung_override] > RUNG_RANK[measured_rung]:
            rung_promotion_attempted = True
            achieved_env_rung = measured_rung
        else:
            achieved_env_rung = achieved_rung_override
    else:
        achieved_env_rung = measured_rung

    cand_path = pathlib.Path(candidate_dir)
    if not cand_path.is_dir():
        raise EStrictError("CANDIDATE_MISSING", f"candidate directory {candidate_dir} not found")

    cand_real_check = cand_path.resolve()
    if out_path is not None:
        out_real = pathlib.Path(out_path).resolve()
        if out_real == cand_real_check or cand_real_check in out_real.parents:
            raise EStrictError(
                "RESULTS_PATH_INSIDE_CANDIDATE",
                f"results out_path {out_path} MUST reside strictly outside candidate directory",
            )

    resolved_head = head_sha or _git_rev_parse(cand_path, "HEAD") or ("0" * 40)

    script_boundary_error: str | None = None
    script_real: pathlib.Path | None = None
    try:
        script_real, cand_real = assert_verify_script_outside_candidate(
            pathlib.Path(verify_script), cand_path
        )
    except EStrictError as exc:
        script_boundary_error = f"{exc.code}: {exc.message}"
        cand_real = cand_path.resolve()

    hook_scan = scan_startup_hooks(
        cand_real,
        env=caller_env,
        verify_script_path=script_real,
        site_packages_dirs=site_packages_dirs,
        approved_pytest_plugins=approved_pytest_plugins,
        expected_conftest_hashes=expected_conftest_hashes,
    )

    scrubbed_env, extra_env_findings = build_scrubbed_env(
        source_env=None,
        extra_allowlist=extra_safe_env,
        extra_path_entries=extra_path_entries,
    )
    if extra_env_findings:
        hook_scan["findings"].extend(extra_env_findings)
        hook_scan["clean"] = False

    if script_boundary_error is not None:
        hook_scan["findings"].append(_finding("conftest.py", str(verify_script), script_boundary_error))
        hook_scan["clean"] = False

    trivial_verify_findings: list[dict[str, str]] = []
    if script_real is not None and script_boundary_error is None:
        try:
            v_pre_text = script_real.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            trivial_verify_findings = [
                _finding("conftest.py", script_real.name, f"unreadable verify script: {exc}")
            ]
        else:
            trivial_verify_findings = _check_verify_script_nontrivial(script_real, v_pre_text)
        if trivial_verify_findings:
            hook_scan["findings"].extend(trivial_verify_findings)
            hook_scan["clean"] = False

    base_runtime_env_issues = verify_scrubbed_runtime_env(scrubbed_env)
    if base_runtime_env_issues:
        hook_scan["findings"].extend(base_runtime_env_issues)
        hook_scan["clean"] = False

    env_poisoning_findings = [
        f
        for f in hook_scan["findings"]
        if f["path"].startswith(("env:", "extra_env:", "extra_path:", "runtime_env:"))
    ]
    env_scrubbed_ok = not env_poisoning_findings and not base_runtime_env_issues
    editable_blocked = (
        "editable_install" in hook_scan["checked"]
        and not any(f["check"] == "editable_install" for f in hook_scan["findings"])
    )

    ac_results: list[dict[str, Any]] = []
    overall_verified_at = achieved_env_rung

    if not hook_scan["clean"]:
        computed_preflight_tree = _compute_staged_tree_hash(cand_real)
        resolved_tree = tree_hash or computed_preflight_tree
        failure_class = (
            "VERIFY_SCRIPT_INSIDE_CANDIDATE"
            if script_boundary_error
            else (
                "TRIVIAL_NOOP_VERIFIER"
                if trivial_verify_findings
                else ("EDITABLE_INSTALL_BLOCKED" if not editable_blocked else "HOOK_SCAN_FAILED")
            )
        )
        evidence_hash = canonical_sha256(hook_scan)
        for ac_id in list(expected_ac_ids) or ["AC-1"]:
            ac_results.append(
                {
                    "ac_id": ac_id,
                    "status": "BLOCKED",
                    "declared_rung": declared_rung,
                    "verified_at": achieved_env_rung,
                    "assertions_passed": 0,
                    "assertions_failed": 1,
                    "failure_class": failure_class,
                    "evidence_sha256": evidence_hash,
                }
            )
        return _finalize_result(
            task_id=task_id,
            head_sha=resolved_head,
            tree_hash=resolved_tree,
            verified_at=overall_verified_at,
            hook_scan=hook_scan,
            env_scrubbed=env_scrubbed_ok,
            editable_install_blocked=editable_blocked,
            started=started,
            ac_results=ac_results,
            out_path=out_path,
        )

    assert script_real is not None
    run_out = run_isolated_verify_script(
        candidate_dir=cand_real,
        script_real=script_real,
        scrubbed_env=scrubbed_env,
        task_id=task_id,
        declared_rung=declared_rung,
        achieved_env_rung=achieved_env_rung,
        runner_profile_name=profile.name,
        expected_tree_hash=tree_hash,
        site_packages_dirs=site_packages_dirs,
        container_image=container_image,
        container_runtime=container_runtime,
        timeout_seconds=timeout_seconds,
        capture_fs_snapshots=False,
    )
    resolved_tree = run_out.staged_tree_hash

    if run_out.runtime_env_findings:
        hook_scan["findings"].extend(run_out.runtime_env_findings)
        hook_scan["clean"] = False
        evidence_hash = canonical_sha256(hook_scan)
        for ac_id in list(expected_ac_ids) or ["AC-1"]:
            ac_results.append(
                {
                    "ac_id": ac_id,
                    "status": "BLOCKED",
                    "declared_rung": declared_rung,
                    "verified_at": achieved_env_rung,
                    "assertions_passed": 0,
                    "assertions_failed": 1,
                    "failure_class": "ENV_SCRUB_FAILED",
                    "evidence_sha256": evidence_hash,
                }
            )
        return _finalize_result(
            task_id=task_id,
            head_sha=resolved_head,
            tree_hash=resolved_tree,
            verified_at=overall_verified_at,
            hook_scan=hook_scan,
            env_scrubbed=False,
            editable_install_blocked=editable_blocked,
            started=started,
            ac_results=ac_results,
            out_path=out_path,
        )

    if run_out.verify_script_mutated:
        hook_scan["findings"].append(
            _finding("conftest.py", str(script_real), "verify.sh was mutated during execution")
        )
        hook_scan["clean"] = False

    if run_out.post_run_findings:
        hook_scan["findings"].extend(run_out.post_run_findings)
        hook_scan["clean"] = False
        if not run_out.editable_blocked_clean:
            editable_blocked = False

    proc = run_out.proc
    timed_out = run_out.timed_out
    default_evidence_sha = canonical_sha256(
        {
            "returncode": proc.returncode,
            "stdout_sha256": sha256_bytes(proc.stdout.encode("utf-8")),
            "stderr_sha256": sha256_bytes(proc.stderr.encode("utf-8")),
            "timed_out": timed_out,
        }
    )

    raw_ac_items = _parse_verifier_ac_items(
        pipe_bytes=run_out.pipe_bytes,
        stdout_text=proc.stdout,
        expected_ac_ids=expected_ac_ids,
        declared_rung=declared_rung,
        achieved_env_rung=achieved_env_rung,
    )

    if timed_out:
        for ac_id in list(expected_ac_ids) or ["AC-1"]:
            ac_results.append(
                {
                    "ac_id": ac_id,
                    "status": "ERROR",
                    "declared_rung": declared_rung,
                    "verified_at": achieved_env_rung,
                    "assertions_passed": 0,
                    "assertions_failed": 1,
                    "failure_class": "VERIFY_TIMEOUT",
                    "evidence_sha256": default_evidence_sha,
                }
            )
    elif rung_promotion_attempted:
        for ac_id in list(expected_ac_ids) or ["AC-1"]:
            ac_results.append(
                {
                    "ac_id": ac_id,
                    "status": "FAIL",
                    "declared_rung": declared_rung,
                    "verified_at": measured_rung,
                    "assertions_passed": 0,
                    "assertions_failed": 1,
                    "failure_class": "SILENT_RUNG_PROMOTION",
                    "evidence_sha256": default_evidence_sha,
                }
            )
    elif raw_ac_items:
        for item in raw_ac_items:
            ac_id = str(item.get("ac_id") or "AC-1")
            ac_declared = str(item.get("declared_rung") or declared_rung)
            ac_claimed = str(item.get("verified_at") or achieved_env_rung)
            raw_status = str(item.get("status") or ("PASS" if proc.returncode == 0 else "FAIL"))
            if raw_status not in {"PASS", "FAIL", "ERROR", "BLOCKED"}:
                raw_status = "ERROR"
            try:
                honest_rung, rung_fc, status_override = enforce_verified_at_rung(
                    declared_rung=ac_declared,
                    claimed_verified_at=ac_claimed,
                    achieved_environment_rung=achieved_env_rung,
                )
            except EStrictError as exc:
                honest_rung = achieved_env_rung
                rung_fc = exc.code
                status_override = "ERROR"

            status = status_override or raw_status
            failure_class = rung_fc or item.get("failure_class")
            if proc.returncode != 0 and status == "PASS":
                status = "FAIL"
                failure_class = failure_class or "NONZERO_VERIFY_EXIT"
            if not hook_scan["clean"]:
                status = "BLOCKED"
                failure_class = "VERIFY_SCRIPT_TAMPERED"

            passed_cnt = int(item.get("assertions_passed", 1 if status == "PASS" else 0))
            failed_cnt = int(item.get("assertions_failed", 0 if status == "PASS" else 1))
            if status != "PASS" and failed_cnt == 0:
                failed_cnt = 1
            ev_sha = str(item.get("evidence_sha256") or default_evidence_sha)
            if not re.fullmatch(r"[0-9a-f]{64}", ev_sha):
                ev_sha = default_evidence_sha
            ac_results.append(
                {
                    "ac_id": ac_id,
                    "status": status,
                    "declared_rung": ac_declared if ac_declared in RUNG_RANK else declared_rung,
                    "verified_at": honest_rung,
                    "assertions_passed": max(0, passed_cnt),
                    "assertions_failed": max(0, failed_cnt),
                    "failure_class": str(failure_class) if failure_class else None,
                    "evidence_sha256": ev_sha,
                }
            )
    else:
        honest_rung, rung_fc, status_override = enforce_verified_at_rung(
            declared_rung=declared_rung,
            claimed_verified_at=achieved_env_rung,
            achieved_environment_rung=achieved_env_rung,
        )
        for ac_id in list(expected_ac_ids) or ["AC-1"]:
            if not hook_scan["clean"]:
                status = "BLOCKED"
                fc = "EDITABLE_INSTALL_BLOCKED" if not editable_blocked else "VERIFY_SCRIPT_TAMPERED"
            elif status_override:
                status = status_override
                fc = rung_fc
            elif proc.returncode == 0:
                if require_structured_results:
                    status = "FAIL"
                    fc = "UNSTRUCTURED_PASS_REJECTED"
                else:
                    status = "PASS"
                    fc = None
            elif proc.returncode == 124:
                status = "ERROR"
                fc = "VERIFY_TIMEOUT"
            elif proc.returncode in {126, 127} or proc.returncode >= 128 or proc.returncode < 0:
                status = "ERROR"
                fc = "RUNNER_EXEC_CRASH"
            else:
                status = "FAIL"
                fc = "BEHAVIORAL_ASSERTION_FAILURE"
            ac_results.append(
                {
                    "ac_id": ac_id,
                    "status": status,
                    "declared_rung": declared_rung,
                    "verified_at": honest_rung,
                    "assertions_passed": 0,
                    "assertions_failed": 0 if status == "PASS" else 1,
                    "failure_class": fc,
                    "evidence_sha256": default_evidence_sha,
                }
            )

    reported_ids = {item["ac_id"] for item in ac_results}
    for missing_ac in expected_ac_ids:
        if missing_ac not in reported_ids:
            ac_results.append(
                {
                    "ac_id": missing_ac,
                    "status": "FAIL",
                    "declared_rung": declared_rung,
                    "verified_at": achieved_env_rung,
                    "assertions_passed": 0,
                    "assertions_failed": 1,
                    "failure_class": "MISSING_AC_RESULT",
                    "evidence_sha256": default_evidence_sha,
                }
            )

    if any(item["verified_at"] == "human_required" for item in ac_results):
        overall_verified_at = "human_required"
    elif ac_results:
        overall_verified_at = min(
            (item["verified_at"] for item in ac_results),
            key=lambda r: RUNG_RANK[r],
        )

    return _finalize_result(
        task_id=task_id,
        head_sha=resolved_head,
        tree_hash=resolved_tree,
        verified_at=overall_verified_at,
        hook_scan=hook_scan,
        env_scrubbed=env_scrubbed_ok,
        editable_install_blocked=editable_blocked,
        started=started,
        ac_results=ac_results,
        out_path=out_path,
    )


def _finalize_result(
    *,
    task_id: str,
    head_sha: str,
    tree_hash: str,
    verified_at: str,
    hook_scan: dict[str, Any],
    env_scrubbed: bool,
    editable_install_blocked: bool,
    started: float,
    ac_results: list[dict[str, Any]],
    out_path: str | pathlib.Path | None,
) -> dict[str, Any]:
    duration_ms = max(0, int((time.monotonic() - started) * 1000))
    payload: dict[str, Any] = {
        "schema_version": "2.0",
        "task_id": task_id,
        "head_sha": head_sha,
        "tree_hash": tree_hash,
        "runner_mode": "E_strict",
        "verified_at": verified_at,
        "hook_scan": hook_scan,
        "env_scrubbed": env_scrubbed,
        "editable_install_blocked": editable_install_blocked,
        "duration_ms": duration_ms,
        "ac_results": ac_results,
    }
    schema_res = validate_v2_schema("verify-result", payload)
    if not schema_res["valid"]:
        raise EStrictError(
            "VERIFY_RESULT_SCHEMA_INVALID",
            "; ".join(err["message"] for err in schema_res["errors"]),
        )
    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(payload), encoding="utf-8", newline="\n")
    return payload


def e_strict_passed(result: Mapping[str, Any]) -> bool:
    """Return True iff E_strict hook scan is clean and every AC status is PASS."""

    if not result.get("env_scrubbed") or not result.get("editable_install_blocked"):
        return False
    hook_scan = result.get("hook_scan")
    if not isinstance(hook_scan, Mapping) or hook_scan.get("clean") is not True:
        return False
    ac_results = result.get("ac_results")
    if not isinstance(ac_results, list) or not ac_results:
        return False
    return all(isinstance(item, Mapping) and item.get("status") == "PASS" for item in ac_results)
