"""Trusted ``Job R`` (``resolve-and-stage``) inspector.

Implements SPEC.md §1.4.1(1-7) end to end on top of the offline gates:

1. per-PR queue + CAS lease with an ``if: always()`` no-handoff cleanup,
2. lazy contract consumption, single bound PR, authorship and completeness,
3. direct ``refs/heads/main`` resolution, base-anchored config / ``REVIEW.md``,
   capability gate and stale-base detection,
4. recursive locked-path floor, contract scope and Fast-Lane short-circuit,
5. five-key no-op cache, ``git patch-id --verbatim`` content identity and
   atomic remediation / free-rebase / charged reservation,
6. authoritative Tree-sitter static gate, zero-test lock and dependency diff,
7. sterile, tree-reconciled ``sut-source.tar.zst`` (+ ``rc-source.tar.zst``).

Only trusted metadata and Git objects are inspected; zero untrusted code runs.
"""

from __future__ import annotations

import pathlib
from datetime import datetime
from typing import Any, Callable, Sequence

from .archive_stage import (
    ArchiveStageError,
    export_rc_overlay_archive,
    export_sterile_archive,
    resolve_pr_head_ref,
    resolve_refs_heads_main,
    resolve_tree_sha,
)
from .capabilities import check_unsupported_capabilities
from .contract_validator import validate_contract
from .dep_diff import compute_dependency_diff
from .ledger import (
    REFUNDABLE_REASONS,
    acquire_lease,
    check_noop_cache,
    compute_content_id,
    extend_lease_ttl,
    format_external_id,
    merge_budgets,
    release_lease_if_no_handoff,
    reserve_grading_attempt,
    settle_ledger_attempt,
)
from .locked_paths import (
    GitCommandError,
    LockedPathError,
    check_locked_changes,
    contract_scope_violations,
    diff_tree,
    fast_lane_violations,
    git_show,
    is_ancestor,
)
from .results import violation
from .schemas import validate_schema
from .static_gate_offline import (
    _load_config_from_base,
    _missing_unit_tests_violations,
)
from .treesitter_gate import DEFAULT_TEST_GLOBS, evaluate_treesitter_static_gate
from .yaml_io import (
    StrictLoadError,
    decode_text,
    dump_json,
    dump_yaml,
    load_structured_file,
    load_yaml_text,
    sha256_bytes,
)

FAST_LANE_STATUS = "FAST_LANE_PASS"
NOOP_CACHE_STATUS = "NOOP_CACHE_HIT"
HANDOFF_STATUS = "HANDOFF_TO_JOB_G"


def _base_manifest() -> dict[str, Any]:
    return {
        "passed": False,
        "status": "NOT_RUN",
        "skip_job_g": False,
        "fast_lane_short_circuit": False,
        "noop_cache_hit": False,
        "lease_released": False,
        "fencing_token": None,
        "attempt_id": None,
        "graded_base_sha": None,
        "head_sha": None,
        "head_tree_sha": None,
        "content_id": None,
        "contract_sha256": None,
        "regressions_sha": "",
        "engine_lock_sha": "",
        "oracle_repo_sha": "",
        "ephemeral_seed": None,
        "is_free_regrade": False,
        "is_remediation_round": False,
        "sut_archive": None,
        "rc_archive": None,
        "dependency_diff": {},
        "conftest_diff": {},
        "base_review_md": "",
        "external_id": None,
        "violations": [],
        "public_grade_payload": None,
        "state": None,
    }


def _persist_state(path: str | pathlib.Path, state: dict[str, Any]) -> None:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        text = dump_json(state)
    else:
        text = dump_yaml(state)
    target.write_text(text, encoding="utf-8", newline="\n")


def _max_retries(config: dict[str, Any] | None, lane: str) -> int:
    budgets = merge_budgets(config)
    by_lane = budgets.get("by_lane")
    values: dict[str, Any] = {}
    if isinstance(by_lane, dict):
        candidate = by_lane.get(lane)
        if isinstance(candidate, dict):
            values = candidate
        elif isinstance(by_lane.get("standard"), dict):
            values = by_lane["standard"]
    value = values.get("max_grading_retries_per_task", 3)
    if not isinstance(value, int) or isinstance(value, bool):
        value = 3
    return max(1, min(5, value))


def _failure_class(code: str) -> str:
    if code == "ARCHIVE_TREE_MISMATCH":
        return "ARCHIVE_TREE_MISMATCH"
    if code in {
        "SUT_BUILD_FAILED",
        "SUT_BUILD_TIMEOUT",
        "CASE_TIMEOUT",
        "SUT_CRASH_SIGNAL",
        "SUT_STARTUP_TIMEOUT",
        "SUT_READINESS_FAILED",
    }:
        return code
    return "BEHAVIORAL_ASSERTION_FAILURE"


def _public_grade_payload(
    contract: dict[str, Any],
    *,
    head_sha: str,
    verdict: str,
    state: dict[str, Any],
    config: dict[str, Any] | None = None,
    failure_code: str | None = None,
) -> dict[str, Any]:
    lane = str(contract.get("lane") or "standard")
    maximum = _max_retries(config, lane)
    used = state.get("retries_used")
    used = used if isinstance(used, int) and not isinstance(used, bool) else 0
    failures: list[dict[str, Any]] = []
    if verdict == "FAIL" and failure_code:
        failures.append(
            {
                "ac_id": "TASK",
                "category": "job_r_gate",
                "invariant": "trusted_pre_grade_gate",
                "seam": "static",
                "failure_class": _failure_class(failure_code),
                "source": "concrete_or_property",
            }
        )
    return {
        "schema_version": "1.0",
        "task_id": str(contract.get("task_id") or "TASK"),
        "lane": lane,
        "change_type": str(contract.get("change_type") or "feature"),
        "verdict": verdict,
        "graded_head_sha": head_sha,
        "retry_budget": {
            "used": used,
            "max": maximum,
            "remaining": max(0, maximum - used),
            "refunded": False,
        },
        "summary": {
            "total_cases": 0,
            "passed": 0,
            "failed": len(failures),
            "errored": 0,
        },
        "failures": failures,
    }


def _reject(
    manifest: dict[str, Any],
    *,
    code: str,
    message: str,
    contract: dict[str, Any],
    state: dict[str, Any],
    head_sha: str,
    contract_sha256: str | None,
    config: dict[str, Any] | None,
    fencing_token: str | int,
    run_id: str | int,
    reservation: dict[str, Any] | None,
    now: datetime | None,
) -> dict[str, Any]:
    manifest["passed"] = False
    manifest["status"] = code
    manifest["violations"].append(violation(code, message))
    manifest["public_grade_payload"] = _public_grade_payload(
        contract,
        head_sha=head_sha,
        verdict="FAIL",
        state=state,
        config=config,
        failure_code=code,
    )
    manifest["external_id"] = format_external_id(
        task_id=str(contract.get("task_id") or ""),
        contract_sha256=contract_sha256 or "",
        head_sha=head_sha,
        lane=str(contract.get("lane") or "standard"),
    )
    if reservation is not None and reservation.get("reserved"):
        if code == "GIT_ERROR":
            settle_outcome = "refunded"
            settle_reason = "INFRA_OUTAGE"
        elif code in REFUNDABLE_REASONS:
            settle_outcome = "refunded"
            settle_reason = code
        else:
            settle_outcome = "charged"
            settle_reason = code
        settle_ledger_attempt(
            state,
            attempt_id=str(reservation["attempt_id"]),
            run_id=run_id,
            fencing_token=fencing_token,
            outcome=settle_outcome,
            reason=settle_reason,
            graded_base_sha=manifest.get("graded_base_sha"),
            head_tree_sha=manifest.get("head_tree_sha"),
            contract_sha256=contract_sha256,
            content_id=manifest.get("content_id"),
            now=now,
        )
    manifest["state"] = state
    return manifest


def _load_contract(
    contract_path: str | pathlib.Path,
) -> tuple[dict[str, Any] | None, bytes, str | None]:
    try:
        raw = pathlib.Path(contract_path).read_bytes()
    except OSError:
        return None, b"", "CONTRACT_NOT_FOUND"
    try:
        parsed = load_yaml_text(decode_text(raw, path=str(contract_path)))
    except StrictLoadError:
        return None, raw, "INVALID_DOCUMENT"
    if not isinstance(parsed, dict):
        return None, raw, "INVALID_DOCUMENT"
    return parsed, raw, None


def run_job_r(
    repo_dir: str | pathlib.Path,
    contract_path: str | pathlib.Path,
    state_path: str | pathlib.Path,
    pr_number: int,
    head_sha: str,
    run_id: str | int,
    work_dir: str | pathlib.Path,
    *,
    pr_meta: dict[str, Any] | None = None,
    issue_meta: dict[str, Any] | None = None,
    owner_login: str | None = None,
    judge_app_login: str | None = None,
    base_sha: str | None = None,
    verify_pr_ref: bool = False,
    regressions_sha: str = "",
    engine_lock_sha: str = "",
    oracle_repo_sha: str = "",
    opaque_hashes: bool = False,
    check_run_lookup: Callable[[str], dict[str, Any] | None] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run the trusted inspector and return a handoff / short-circuit manifest."""

    repo_dir = pathlib.Path(repo_dir)
    state_path = pathlib.Path(state_path)
    work_dir = pathlib.Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        loaded = load_structured_file(state_path)
    except (OSError, StrictLoadError):
        loaded = None
    if not isinstance(loaded, dict):
        manifest = _base_manifest()
        manifest["status"] = "INVALID_STATE"
        manifest["violations"].append(
            violation("INVALID_STATE", "state file could not be loaded as a mapping")
        )
        return manifest

    state: dict[str, Any] = loaded
    lease = acquire_lease(
        state,
        run_id=run_id,
        head_sha=head_sha,
        now=now,
        check_run_lookup=check_run_lookup,
    )
    state = lease["state"]
    fencing_token = lease["fencing_token"]

    if not lease["acquired"]:
        manifest = _base_manifest()
        manifest["status"] = "LEASE_HELD"
        manifest["fencing_token"] = None
        manifest["violations"].append(
            violation(
                "LEASE_HELD",
                "another run holds an unexpired CAS lease for this task",
            )
        )
        manifest["state"] = state
        return manifest

    manifest = _base_manifest()
    manifest["fencing_token"] = fencing_token
    manifest["head_sha"] = head_sha
    manifest["regressions_sha"] = regressions_sha
    manifest["engine_lock_sha"] = engine_lock_sha
    manifest["oracle_repo_sha"] = oracle_repo_sha
    outcome: dict[str, Any] = {
        "handoff": False,
        "job_status": "failure",
        "skip_job_g": False,
    }

    try:
        manifest = _run_steps(
            manifest,
            outcome=outcome,
            repo_dir=repo_dir,
            contract_path=contract_path,
            state=state,
            state_path=state_path,
            work_dir=work_dir,
            pr_number=pr_number,
            head_sha=head_sha,
            run_id=run_id,
            fencing_token=fencing_token,
            pr_meta=pr_meta,
            issue_meta=issue_meta,
            owner_login=owner_login,
            judge_app_login=judge_app_login,
            base_sha=base_sha,
            verify_pr_ref=verify_pr_ref,
            regressions_sha=regressions_sha,
            engine_lock_sha=engine_lock_sha,
            oracle_repo_sha=oracle_repo_sha,
            opaque_hashes=opaque_hashes,
            now=now,
        )
    except Exception as exc:  # fail closed; never leak an exception payload
        manifest["passed"] = False
        manifest["status"] = "JOB_R_ERROR"
        manifest["violations"].append(
            violation("JOB_R_ERROR", f"trusted inspector error: {type(exc).__name__}")
        )
        reservation = outcome.get("reservation")
        if isinstance(reservation, dict) and reservation.get("reserved"):
            try:
                settle_ledger_attempt(
                    state,
                    attempt_id=str(reservation["attempt_id"]),
                    run_id=run_id,
                    fencing_token=fencing_token,
                    outcome="refunded",
                    reason="INFRA_OUTAGE",
                    now=now,
                )
            except Exception:
                pass
        manifest["state"] = state
    finally:
        if not outcome["handoff"]:
            release = release_lease_if_no_handoff(
                state,
                fencing_token,
                job_status=outcome["job_status"],
                skip_job_g=outcome["skip_job_g"],
            )
            manifest["lease_released"] = bool(release.get("released"))
            manifest["state"] = state
            if release.get("reason") != "FENCING_TOKEN_MISMATCH":
                _persist_state(state_path, state)

    manifest["state"] = state
    return manifest


def _run_steps(
    manifest: dict[str, Any],
    *,
    outcome: dict[str, Any],
    repo_dir: pathlib.Path,
    contract_path: str | pathlib.Path,
    state: dict[str, Any],
    state_path: pathlib.Path,
    work_dir: pathlib.Path,
    pr_number: int,
    head_sha: str,
    run_id: str | int,
    fencing_token: str | int,
    pr_meta: dict[str, Any] | None,
    issue_meta: dict[str, Any] | None,
    owner_login: str | None,
    judge_app_login: str | None,
    base_sha: str | None,
    verify_pr_ref: bool,
    regressions_sha: str,
    engine_lock_sha: str,
    oracle_repo_sha: str,
    opaque_hashes: bool,
    now: datetime | None,
) -> dict[str, Any]:
    reservation: dict[str, Any] | None = None
    config: dict[str, Any] | None = None

    def reject(code: str, message: str, contract: dict[str, Any] | None = None) -> dict[str, Any]:
        contract = contract or {"task_id": state.get("task_id"), "lane": "standard"}
        return _reject(
            manifest,
            code=code,
            message=message,
            contract=contract,
            state=state,
            head_sha=head_sha,
            contract_sha256=manifest.get("contract_sha256"),
            config=config,
            fencing_token=fencing_token,
            run_id=run_id,
            reservation=reservation,
            now=now,
        )

    # ---- Step 2: contract integrity, lifecycle and PR binding -------------
    contract, contract_bytes, contract_error = _load_contract(contract_path)
    if contract_error is not None or contract is None:
        return reject(contract_error or "INVALID_DOCUMENT", "contract could not be loaded")
    contract_sha256 = sha256_bytes(contract_bytes)
    manifest["contract_sha256"] = contract_sha256

    state_schema = validate_schema("state", state)
    if not state_schema["valid"]:
        return reject("STATE_SCHEMA_INVALID", "state document is not schema-valid", contract)

    lifecycle = state.get("status")
    if lifecycle == "pending_phase_b":
        return reject(
            "CONTRACT_INCOMPLETE",
            "state.status is 'pending_phase_b'; Phase B is incomplete",
            contract,
        )
    if lifecycle != "active":
        return reject(
            "CONTRACT_NOT_ACTIVE",
            f"state.status {lifecycle!r} is not gradeable (expected 'active')",
            contract,
        )

    validation = validate_contract(
        contract,
        config=None,
        state=state,
        contract_bytes=contract_bytes,
        opaque_hashes=opaque_hashes,
        require_active=True,
    )
    if validation["violations"]:
        first = validation["violations"][0]
        return reject(
            str(first.get("code") or "CONTRACT_INVALID"),
            str(first.get("message") or "contract validation failed"),
            contract,
        )

    if isinstance(pr_meta, dict):
        if pr_meta.get("merged") is True:
            return reject(
                "CONTRACT_NOT_ACTIVE", "bound PR is already merged", contract
            )
        if pr_meta.get("state") not in (None, "open"):
            return reject(
                "CONTRACT_NOT_ACTIVE", "bound PR is closed", contract
            )
        author = pr_meta.get("user")
        if isinstance(author, dict) and isinstance(author.get("login"), str):
            state["bound_pr_author"] = author["login"]
        elif isinstance(pr_meta.get("author"), str):
            state["bound_pr_author"] = pr_meta["author"]

    bound_pr = state.get("bound_pr_number")
    if bound_pr is not None:
        try:
            mismatched_pr = int(bound_pr) != int(pr_number)
        except (TypeError, ValueError):
            mismatched_pr = True
        if mismatched_pr:
            return reject(
                "CONTRACT_BINDING_MISMATCH",
                "state.bound_pr_number does not match this pull request",
                contract,
            )

    if isinstance(issue_meta, dict):
        allowed = {
            login
            for login in (owner_login, judge_app_login)
            if isinstance(login, str) and login
        }
        issue_user = issue_meta.get("user")
        login = (
            issue_user.get("login")
            if isinstance(issue_user, dict)
            else issue_meta.get("author")
        )
        if allowed and login not in allowed:
            return reject(
                "UNTRUSTED_TASK_ISSUE_AUTHOR",
                "target issue author is neither the Owner nor the Judge App",
                contract,
            )
        issue_number = issue_meta.get("number")
        expected_issue = state.get("target_issue_number")
        if issue_number is not None and expected_issue is not None:
            try:
                if int(issue_number) != int(expected_issue):
                    return reject(
                        "CONTRACT_BINDING_MISMATCH",
                        "target issue number does not match state.target_issue_number",
                        contract,
                    )
            except (TypeError, ValueError):
                return reject(
                    "CONTRACT_BINDING_MISMATCH",
                    "target issue number is not an integer",
                    contract,
                )

    # ---- Step 3: direct main resolution, base config, ancestry ------------
    try:
        graded_base_sha = base_sha or resolve_refs_heads_main(repo_dir)
        if verify_pr_ref:
            pr_head = resolve_pr_head_ref(repo_dir, pr_number)
            if pr_head != head_sha:
                return reject(
                    "PR_HEAD_MISMATCH",
                    "refs/pull/<pr_number>/head does not equal head_sha",
                    contract,
                )
    except GitCommandError as exc:
        return reject("GIT_ERROR", str(exc.stderr)[:400], contract)
    manifest["graded_base_sha"] = graded_base_sha

    base_config, valid_config, config_violations = _load_config_from_base(
        repo_dir, graded_base_sha
    )
    if base_config is None:
        code = config_violations[0]["code"] if config_violations else "MISSING_BASE_CONFIG"
        return reject(str(code), "oracle.config.yaml is missing or unreadable at base", contract)
    if config_violations or valid_config is None:
        return reject("CONFIG_SCHEMA_INVALID", "oracle.config.yaml is not schema-valid", contract)
    config = base_config
    manifest["base_config"] = base_config
    extend_lease_ttl(state, fencing_token, base_config, now=now)

    review_bytes = git_show(repo_dir, graded_base_sha, "REVIEW.md")
    manifest["base_review_md"] = (
        review_bytes.decode("utf-8", "replace") if review_bytes is not None else ""
    )

    capability_violations = check_unsupported_capabilities(config)
    if capability_violations:
        first = capability_violations[0]
        return reject(
            str(first.get("code") or "UNSUPPORTED_CAPABILITY"),
            str(first.get("message") or "unsupported capability"),
            contract,
        )

    try:
        ancestor = is_ancestor(repo_dir, graded_base_sha, head_sha)
    except GitCommandError as exc:
        return reject("GIT_ERROR", str(exc.stderr)[:400], contract)
    if not ancestor:
        # SPEC.md §1.4.1(3): stale base is refunded without charging a retry.
        return reject(
            "STALE_BASE_REBASE_REQUIRED",
            "graded base SHA is not an ancestor of the graded head SHA",
            contract,
        )

    # Bind the PR only after every pre-binding rejection gate has passed.
    state["bound_pr_number"] = int(pr_number)

    # ---- Step 4: locked floor, scope and Fast-Lane ------------------------
    try:
        diff_entries = diff_tree(repo_dir, graded_base_sha, head_sha)
        locked_violations = check_locked_changes(
            repo_dir, graded_base_sha, head_sha, config, contract
        )
        scope_violations = contract_scope_violations(
            repo_dir, graded_base_sha, head_sha, contract
        )
    except (GitCommandError, LockedPathError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        return reject("GIT_ERROR", str(detail)[:400], contract)

    lane = str(contract.get("lane") or "standard")
    change_type = str(contract.get("change_type") or "feature")

    fast_violations: list[dict[str, Any]] = []
    if lane == "fast":
        try:
            fast_violations = fast_lane_violations(
                repo_dir, graded_base_sha, head_sha, config, contract
            )
        except (GitCommandError, LockedPathError) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            return reject("GIT_ERROR", str(detail)[:400], contract)

    gate_violations = [*locked_violations, *scope_violations, *fast_violations]
    if gate_violations:
        first = gate_violations[0]
        return reject(
            str(first.get("code") or "LOCKED_PATH_VIOLATION"),
            str(first.get("message") or "changed path violates policy"),
            contract,
        )

    try:
        head_tree_sha = resolve_tree_sha(repo_dir, head_sha)
    except GitCommandError as exc:
        return reject("GIT_ERROR", str(exc.stderr)[:400], contract)
    manifest["head_tree_sha"] = head_tree_sha

    if lane == "fast" and change_type == "docs_only":
        outcome["handoff"] = False
        outcome["job_status"] = "success"
        outcome["skip_job_g"] = True
        manifest.update(
            passed=True,
            status=FAST_LANE_STATUS,
            skip_job_g=True,
            fast_lane_short_circuit=True,
            external_id=format_external_id(head_sha=head_sha, lane="fast"),
            public_grade_payload=_public_grade_payload(
                contract,
                head_sha=head_sha,
                verdict="PASS",
                state=state,
                config=config,
            ),
        )
        manifest["state"] = state
        return manifest

    # ---- Step 5: no-op cache, content identity and reservation -----------
    cache = check_noop_cache(
        state,
        graded_base_sha=graded_base_sha,
        head_tree_sha=head_tree_sha,
        contract_sha256=contract_sha256,
        regressions_sha=regressions_sha,
        engine_lock_sha=engine_lock_sha,
    )
    if cache["hit"]:
        verdict = str(cache["verdict"])
        outcome["handoff"] = False
        outcome["job_status"] = "success"
        outcome["skip_job_g"] = True
        manifest.update(
            passed=verdict == "PASS",
            status=NOOP_CACHE_STATUS,
            skip_job_g=True,
            noop_cache_hit=True,
            external_id=cache.get("cached_external_id")
            or format_external_id(
                task_id=str(contract.get("task_id") or ""),
                contract_sha256=contract_sha256,
                head_sha=head_sha,
                lane=lane,
            ),
            public_grade_payload=_public_grade_payload(
                contract,
                head_sha=head_sha,
                verdict=verdict,
                state=state,
                config=config,
            ),
        )
        manifest["state"] = state
        return manifest

    try:
        content_id = compute_content_id(repo_dir, graded_base_sha, head_sha)
    except GitCommandError as exc:
        return reject("GIT_ERROR", str(exc.stderr)[:400], contract)
    manifest["content_id"] = content_id

    reservation = reserve_grading_attempt(
        state,
        contract=contract,
        config=config,
        run_id=run_id,
        fencing_token=fencing_token,
        graded_base_sha=graded_base_sha,
        head_sha=head_sha,
        content_id=content_id,
        now=now,
    )
    if not reservation.get("reserved"):
        return reject(
            "RETRY_BUDGET_EXHAUSTED",
            "grading retry budget is exhausted for this task",
            contract,
        )
    outcome["reservation"] = reservation
    manifest.update(
        attempt_id=reservation["attempt_id"],
        ephemeral_seed=reservation["ephemeral_seed"],
        is_free_regrade=bool(reservation.get("is_free_regrade")),
        is_remediation_round=bool(reservation.get("is_remediation_round")),
    )

    # ---- Step 6: authoritative Tree-sitter gate, zero-test lock, dep diff -
    gate_violations = []
    try:
        ts_result = evaluate_treesitter_static_gate(
            repo_dir, graded_base_sha, head_sha, config, contract
        )
        gate_violations.extend(ts_result["violations"])
        gate_violations.extend(
            _missing_unit_tests_violations(config, contract, diff_entries)
        )
    except (GitCommandError, LockedPathError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        return reject("GIT_ERROR", str(detail)[:400], contract)

    if gate_violations:
        first = gate_violations[0]
        return reject(
            str(first.get("code") or "STATIC_POLICY_VIOLATION"),
            str(first.get("message") or "static policy gate failed"),
            contract,
        )

    try:
        dependency_diff = compute_dependency_diff(
            repo_dir, graded_base_sha, head_sha
        )
    except GitCommandError as exc:
        return reject("GIT_ERROR", str(exc.stderr)[:400], contract)
    manifest["dependency_diff"] = dependency_diff
    manifest["conftest_diff"] = dependency_diff.get("conftest_diff", {})

    # ---- Step 7: reconciled sterile archive export -----------------------
    sut_out = work_dir / "sut-source.tar.zst"
    try:
        sut_archive = export_sterile_archive(repo_dir, head_sha, sut_out)
    except ArchiveStageError as exc:
        return reject(exc.code, str(exc)[:400], contract)
    except GitCommandError as exc:
        return reject("GIT_ERROR", str(exc.stderr)[:400], contract)
    manifest["sut_archive"] = sut_archive

    unit_tests = config.get("unit_tests")
    rc_enabled = (
        isinstance(unit_tests, dict)
        and unit_tests.get("reverse_classical_enabled") is True
    )
    if rc_enabled and change_type in {"feature", "bugfix"}:
        static_policy = config.get("static_policy")
        test_globs: Sequence[str] = DEFAULT_TEST_GLOBS
        if isinstance(static_policy, dict):
            configured = static_policy.get("test_globs")
            if isinstance(configured, list):
                test_globs = [
                    glob for glob in configured if isinstance(glob, str)
                ] or list(DEFAULT_TEST_GLOBS)
        rc_out = work_dir / "rc-source.tar.zst"
        try:
            manifest["rc_archive"] = export_rc_overlay_archive(
                repo_dir, graded_base_sha, head_sha, test_globs, rc_out
            )
        except ArchiveStageError as exc:
            return reject(exc.code, str(exc)[:400], contract)
        except GitCommandError as exc:
            return reject("GIT_ERROR", str(exc.stderr)[:400], contract)

    # ---- Step 8: successful handoff to Job G -----------------------------
    outcome["handoff"] = True
    outcome["job_status"] = "success"
    outcome["skip_job_g"] = False
    manifest.update(
        passed=True,
        status=HANDOFF_STATUS,
        skip_job_g=False,
        external_id=format_external_id(
            task_id=str(contract.get("task_id") or ""),
            contract_sha256=contract_sha256,
            head_sha=head_sha,
            lane=lane,
        ),
        public_grade_payload=_public_grade_payload(
            contract,
            head_sha=head_sha,
            verdict="PASS",
            state=state,
            config=config,
        ),
    )
    manifest["state"] = state
    _persist_state(state_path, state)
    return manifest


__all__ = ["FAST_LANE_STATUS", "HANDOFF_STATUS", "NOOP_CACHE_STATUS", "run_job_r"]
