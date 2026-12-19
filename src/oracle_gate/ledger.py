"""State-branch CAS lease, no-op cache, content identity and retry ledger.

Implements the mutable-runtime half of SPEC.md §1.4.1(1, 5), §4.1.1 and §5.1:
the per-PR concurrency group, the compare-and-swap lease with fencing tokens,
the five-key no-op push cache, the ``git patch-id --verbatim`` content
identity, ephemeral-seed reuse on content-identical rebases, and the atomic
remediation / retry reservation ledger.

Every entry point that mutates ``state`` keeps the document schema-valid for
``state.schema.json`` (``additionalProperties`` is open, so derived counters
such as ``fencing_token_counter`` are permitted).
"""

from __future__ import annotations

import copy
import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Literal

from .constants import DEFAULT_BUDGETS
from .locked_paths import run_git
from .schemas import validate_schema

# SPEC.md §5.1(2): refunds apply ONLY to positive non-SUT-attributable
# platform failures, stale-base / superseded pushes, eligible content-identical
# rebases, AUDIT_UNAVAILABLE and Owner contract amendments.  SUT build,
# startup, crash, timeout and OOM failures charge by default.
REFUNDABLE_REASONS: frozenset[str] = frozenset(
    {
        "INFRA_OUTAGE",
        "STALE_BASE_REBASE_REQUIRED",
        "SUPERSEDED_BY_NEW_PUSH",
        "CONTRACT_AMENDMENT",
        "AUDIT_UNAVAILABLE",
    }
)

VERDICTS: frozenset[str] = frozenset({"PASS", "FAIL"})
LEDGER_KINDS: frozenset[str] = frozenset({"charged", "free_rebase", "remediation"})


class FencingTokenError(RuntimeError):
    """The caller does not own the current CAS lease."""


class LedgerError(RuntimeError):
    """A ledger mutation was requested with an inconsistent state document."""


# ---------------------------------------------------------------------------
# Budgets and per-PR queue
# ---------------------------------------------------------------------------


def merge_budgets(config: dict[str, Any] | None) -> dict[str, Any]:
    """Merge ``config["budgets"]`` over ``DEFAULT_BUDGETS`` (deep, per-lane)."""

    budgets = copy.deepcopy(DEFAULT_BUDGETS)
    if not isinstance(config, dict):
        return budgets
    supplied = config.get("budgets")
    if not isinstance(supplied, dict):
        return budgets
    for key, value in supplied.items():
        if key == "by_lane" and isinstance(value, dict):
            for lane, lane_values in value.items():
                if isinstance(lane_values, dict):
                    budgets.setdefault("by_lane", {}).setdefault(lane, {}).update(
                        lane_values
                    )
        else:
            budgets[key] = value
    return budgets


def _budget_int(budgets: dict[str, Any], key: str, default: int) -> int:
    value = budgets.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return default


def per_pr_concurrency_group(target_repo: str, pr_number: int) -> dict[str, Any]:
    """SPEC.md §1.4.1(1) -- per-PR queue, never a repo-wide group."""

    return {
        "group": f"grade-{target_repo}-pr-{pr_number}",
        "cancel-in-progress": False,
    }


def compute_lease_ttl_seconds(config: dict[str, Any] | None = None) -> int:
    """Lease TTL strictly greater than build + grade (default +180s)."""

    budgets = merge_budgets(config)
    build = _budget_int(budgets, "max_sut_build_seconds", 600)
    grade = _budget_int(budgets, "max_grade_seconds", 300)
    build = max(0, build)
    grade = max(0, grade)
    return build + grade + 180


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------


def _utc_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return default


# ---------------------------------------------------------------------------
# CAS lease and fencing tokens
# ---------------------------------------------------------------------------


def _lease_is_expired(lease: dict[str, Any], now: datetime) -> bool:
    expires = _parse_timestamp(lease.get("lease_expires_at"))
    if expires is None:
        # A lease with an unreadable expiry is treated as expired so a stuck
        # task can always be reclaimed by the Owner.
        return True
    return now >= expires


def _lookup_posted_verdict(lookup: Any) -> str | None:
    """Return the completed check-run verdict (``PASS``/``FAIL``) if posted."""

    if not isinstance(lookup, dict):
        return None
    status = lookup.get("status")
    if status not in (None, "completed"):
        return None
    verdict = lookup.get("verdict")
    if verdict in VERDICTS:
        return str(verdict)
    conclusion = lookup.get("conclusion")
    if conclusion == "success":
        return "PASS"
    if conclusion in {"failure", "timed_out", "action_required"}:
        return "FAIL"
    return None


def _events(state: dict[str, Any]) -> list[dict[str, Any]]:
    events = state.get("ledger_events")
    if not isinstance(events, list):
        events = []
        state["ledger_events"] = events
    return events


def _seed_map(state: dict[str, Any]) -> dict[str, Any]:
    seeds = state.get("ephemeral_seeds")
    if not isinstance(seeds, dict):
        seeds = {}
        state["ephemeral_seeds"] = seeds
    return seeds


def _find_event(
    state: dict[str, Any], attempt_id: str, run_id: str | int
) -> dict[str, Any] | None:
    for event in reversed(_events(state)):
        if not isinstance(event, dict):
            continue
        if str(event.get("attempt_id")) != str(attempt_id):
            continue
        if str(event.get("run_id")) != str(run_id):
            continue
        return event
    return None


def _reserved_event_for_head(
    state: dict[str, Any], head_sha: str
) -> dict[str, Any] | None:
    for event in reversed(_events(state)):
        if not isinstance(event, dict):
            continue
        if event.get("status") != "reserved":
            continue
        if str(event.get("head_sha")) != str(head_sha):
            continue
        return event
    return None


def _next_fencing_token(state: dict[str, Any], lease: dict[str, Any] | None) -> int:
    previous = 0
    if isinstance(lease, dict):
        previous = _as_int(lease.get("fencing_token"), 0)
    counter = _as_int(state.get("fencing_token_counter"), 0)
    token = max(previous, counter) + 1
    state["fencing_token_counter"] = token
    return token


def _apply_settlement(
    state: dict[str, Any],
    event: dict[str, Any],
    *,
    outcome: Literal["charged", "refunded"],
    reason: str,
    verdict: str | None,
    graded_base_sha: str | None,
    head_tree_sha: str | None,
    contract_sha256: str | None,
    regressions_sha: str | None,
    engine_lock_sha: str | None,
    content_id: str | None,
    now: datetime,
) -> dict[str, Any]:
    existing = event.get("status")
    if existing in {"charged", "refunded"}:
        return {
            "settled": True,
            "idempotent": True,
            "outcome": existing,
            "reason": event.get("reason"),
            "attempt_id": event.get("attempt_id"),
            "kind": event.get("kind"),
        }

    effective = outcome
    # SPEC.md §5.1(2): a non-refundable reason ALWAYS charges, even when a
    # caller accidentally requested a refund.
    if effective == "refunded" and reason not in REFUNDABLE_REASONS:
        effective = "charged"

    kind = event.get("kind")
    if effective == "charged":
        if kind == "charged":
            state["retries_used"] = _as_int(state.get("retries_used")) + 1
        elif kind == "free_rebase":
            state["free_regrades_used"] = _as_int(state.get("free_regrades_used")) + 1
        # kind == "remediation" never consumes a grading retry.

    event["status"] = effective
    event["settlement_outcome"] = effective
    event["reason"] = reason
    event["settled_at"] = _iso(now)
    if verdict is not None:
        event["verdict"] = verdict

    if effective == "charged" and verdict in VERDICTS:
        state["last_verdict"] = verdict
        if graded_base_sha is not None:
            state["last_graded_base_sha"] = graded_base_sha
        if head_tree_sha is not None:
            state["last_graded_tree_sha"] = head_tree_sha
        if contract_sha256 is not None:
            state["last_graded_contract_sha256"] = contract_sha256
            state["contract_sha256"] = contract_sha256
        if content_id is not None:
            state["last_content_id"] = content_id
        if regressions_sha is not None:
            state["regressions_sha"] = regressions_sha
        if engine_lock_sha is not None:
            state["engine_lock_sha"] = engine_lock_sha

    return {
        "settled": True,
        "idempotent": False,
        "outcome": effective,
        "requested_outcome": outcome,
        "reason": reason,
        "attempt_id": event.get("attempt_id"),
        "kind": kind,
        "retries_used": _as_int(state.get("retries_used")),
        "free_regrades_used": _as_int(state.get("free_regrades_used")),
    }


def acquire_lease(
    state: dict[str, Any],
    *,
    run_id: str | int,
    head_sha: str,
    config: dict[str, Any] | None = None,
    now: datetime | None = None,
    check_run_lookup: Callable[[str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Compare-and-swap acquire of the task lease with a monotonic token."""

    if not isinstance(state, dict):
        raise LedgerError("state must be a mapping")
    current = _utc_now(now)
    lease = state.get("lease")
    reclaimed = False
    settlement: dict[str, Any] | None = None

    if isinstance(lease, dict) and lease:
        if not _lease_is_expired(lease, current):
            return {
                "acquired": False,
                "code": "LEASE_HELD",
                "fencing_token": None,
                "state": state,
                "reclaimed": False,
                "lease": lease,
                "state_valid": validate_schema("state", state)["valid"],
            }
        # Expired: reclaim only after asking whether the dead run already
        # posted a verdict.  Unknown lookup results fail safe to a refund.
        old_head = str(lease.get("head_sha") or "")
        lookup = check_run_lookup(old_head) if check_run_lookup is not None else None
        posted_verdict = _lookup_posted_verdict(lookup)
        has_posted_verdict = posted_verdict is not None
        event = _reserved_event_for_head(state, old_head) if old_head else None
        if event is not None:
            settlement = _apply_settlement(
                state,
                event,
                outcome="charged" if has_posted_verdict else "refunded",
                reason="RECLAIMED_VERDICT_POSTED" if has_posted_verdict else "INFRA_OUTAGE",
                verdict=posted_verdict,
                graded_base_sha=None,
                head_tree_sha=None,
                contract_sha256=None,
                regressions_sha=None,
                engine_lock_sha=None,
                content_id=None,
                now=current,
            )
            settlement["dead_lease_reclaimed"] = True
        reclaimed = True

    token = _next_fencing_token(state, lease if isinstance(lease, dict) else None)
    ttl = compute_lease_ttl_seconds(config)
    state["lease"] = {
        "lease_run_id": run_id,
        "head_sha": str(head_sha),
        "acquired_at": _iso(current),
        "lease_expires_at": _iso(current + timedelta(seconds=ttl)),
        "fencing_token": token,
    }
    return {
        "acquired": True,
        "fencing_token": token,
        "state": state,
        "reclaimed": reclaimed,
        "reclaim_settlement": settlement,
        "lease": state["lease"],
        "state_valid": validate_schema("state", state)["valid"],
    }


def extend_lease_ttl(
    state: dict[str, Any],
    fencing_token: str | int,
    config: dict[str, Any] | None = None,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Recompute the active lease expiry from ``compute_lease_ttl_seconds(config)``.

    Verifies the caller still owns the CAS lease via ``fencing_token`` before
    updating ``lease_expires_at`` to ``now + compute_lease_ttl_seconds(config)``.
    """

    if not isinstance(state, dict):
        raise LedgerError("state must be a mapping")
    require_fencing_token(state, fencing_token)
    lease = state.get("lease")
    if not isinstance(lease, dict) or not lease:
        raise LedgerError("no active lease to extend")
    current = _utc_now(now)
    ttl = compute_lease_ttl_seconds(config)
    new_expiry = current + timedelta(seconds=ttl)
    lease["lease_expires_at"] = _iso(new_expiry)
    return {
        "extended": True,
        "fencing_token": fencing_token,
        "ttl_seconds": ttl,
        "lease_expires_at": lease["lease_expires_at"],
        "state": state,
        "state_valid": validate_schema("state", state)["valid"],
    }


def verify_fencing_token(state: dict[str, Any], fencing_token: str | int) -> bool:
    lease = state.get("lease")
    if not isinstance(lease, dict) or not lease:
        return False
    return str(lease.get("fencing_token")) == str(fencing_token)


def require_fencing_token(state: dict[str, Any], fencing_token: str | int) -> None:
    if not verify_fencing_token(state, fencing_token):
        raise FencingTokenError(
            "fencing token does not match the current CAS lease"
        )


def release_lease(state: dict[str, Any], fencing_token: str | int) -> dict[str, Any]:
    """Unconditional release used by ``Job G``'s ``if: always()`` step."""

    lease = state.get("lease")
    if not isinstance(lease, dict) or not lease:
        return {"released": False, "reason": "NO_LEASE", "state": state}
    if str(lease.get("fencing_token")) != str(fencing_token):
        return {
            "released": False,
            "reason": "FENCING_TOKEN_MISMATCH",
            "state": state,
        }
    state["lease"] = None
    return {
        "released": True,
        "fencing_token": fencing_token,
        "state": state,
        "state_valid": validate_schema("state", state)["valid"],
    }


def release_lease_if_no_handoff(
    state: dict[str, Any],
    fencing_token: str | int,
    *,
    job_status: str,
    skip_job_g: bool,
) -> dict[str, Any]:
    """``Job R`` ``if: always()`` cleanup.

    The lease is released strictly when NO handoff to ``Job G`` occurred.  On a
    normal handoff it is retained so ``Job G`` can release it with its own
    unconditional cleanup step.
    """

    if job_status == "success" and skip_job_g is not True:
        return {
            "released": False,
            "retained_for_job_g": True,
            "state": state,
        }
    result = release_lease(state, fencing_token)
    result.setdefault("retained_for_job_g", False)
    return result


# ---------------------------------------------------------------------------
# Five-key no-op push cache
# ---------------------------------------------------------------------------


def check_noop_cache(
    state: dict[str, Any],
    *,
    graded_base_sha: str,
    head_tree_sha: str,
    contract_sha256: str,
    regressions_sha: str,
    engine_lock_sha: str,
) -> dict[str, Any]:
    """Require ALL FIVE ledger keys to match before re-posting a verdict."""

    mismatched: list[str] = []
    if state.get("last_graded_base_sha") != graded_base_sha:
        mismatched.append("graded_base_sha")
    if state.get("last_graded_tree_sha") != head_tree_sha:
        mismatched.append("head_tree_sha")
    if (
        (state.get("last_graded_contract_sha256") or state.get("contract_sha256"))
        != contract_sha256
        or state.get("contract_sha256") != contract_sha256
    ):
        mismatched.append("contract_sha256")
    if state.get("regressions_sha") != regressions_sha:
        mismatched.append("regressions_sha")
    if state.get("engine_lock_sha") != engine_lock_sha:
        mismatched.append("engine_lock_sha")

    verdict = state.get("last_verdict")
    if mismatched or verdict not in VERDICTS:
        if verdict not in VERDICTS and "last_verdict" not in mismatched:
            mismatched.append("last_verdict")
        return {"hit": False, "mismatched_keys": mismatched}
    return {
        "hit": True,
        "verdict": verdict,
        "cached_external_id": state.get("last_external_id"),
    }


# ---------------------------------------------------------------------------
# Content identity (git patch-id --verbatim)
# ---------------------------------------------------------------------------


def _decode(value: bytes) -> str:
    return value.decode("utf-8", "surrogateescape")


def _patch_id(repo_dir: str, base_sha: str, head_sha: str) -> str:
    diff = run_git(
        repo_dir,
        ["diff", "--binary", "--full-index", "--no-renames", base_sha, head_sha, "--"],
    ).stdout
    if not diff.strip():
        return ""
    completed = run_git(
        repo_dir, ["patch-id", "--verbatim"], input_bytes=diff
    )
    for line in _decode(completed.stdout).splitlines():
        token = line.strip().split(" ")[0]
        if token:
            return token
    return ""


def _change_manifest(repo_dir: str, base_sha: str, head_sha: str) -> str:
    """Head-side mode/status/blob manifest for changed paths.

    Only head-side blob OIDs are used so a clean rebase onto a new ``base_sha``
    keeps the exact same manifest while any whitespace, mode-only or binary
    edit still changes it.
    """

    raw = run_git(
        repo_dir,
        [
            "diff-tree",
            "-r",
            "--no-renames",
            "--raw",
            "-z",
            base_sha,
            head_sha,
            "--",
        ],
    ).stdout
    tokens = raw.split(b"\x00")
    lines: list[str] = []
    index = 0
    while index < len(tokens):
        record = tokens[index]
        if not record:
            index += 1
            continue
        text = _decode(record)
        if not text.startswith(":"):
            index += 1
            continue
        meta = text[1:].split(" ")
        if len(meta) < 5 or index + 1 >= len(tokens):
            raise LedgerError("malformed diff-tree --raw -z output")
        _old_mode, new_mode, _old_oid, new_oid, status = meta[:5]
        path = _decode(tokens[index + 1])
        lines.append(f"{status[0]}|{new_mode}|{new_oid}|{path}")
        index += 2
    lines.sort()
    return "\n".join(lines)


def compute_content_id(
    repo_dir: str | Any, base_sha: str, head_sha: str
) -> str:
    """Content-exact fingerprint: ``git patch-id --verbatim`` + change manifest.

    ``--stable`` is never used: whitespace edits must always change the id.
    The head-side manifest makes empty commits deterministic and keeps a clean
    rebase onto a new ``base_sha`` content-identical.
    """

    repo = str(repo_dir)
    patch = _patch_id(repo, base_sha, head_sha)
    manifest = _change_manifest(repo, base_sha, head_sha)
    manifest_digest = hashlib.sha256(manifest.encode("utf-8", "surrogateescape")).hexdigest()
    payload = f"patch-id:{patch}\nmanifest:{manifest_digest}\n".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# Ephemeral seeds and atomic reservation
# ---------------------------------------------------------------------------


def ephemeral_seed_key(task_id: str, contract_sha256: str, content_id: str) -> str:
    return f"{task_id}:{contract_sha256}:{content_id}"


def _lane_retry_budget(budgets: dict[str, Any], lane: str) -> int:
    by_lane = budgets.get("by_lane")
    lane_values: dict[str, Any] = {}
    if isinstance(by_lane, dict):
        candidate = by_lane.get(lane)
        if isinstance(candidate, dict):
            lane_values = candidate
        elif isinstance(by_lane.get("standard"), dict):
            lane_values = by_lane["standard"]
    value = lane_values.get("max_grading_retries_per_task", 3)
    if not isinstance(value, int) or isinstance(value, bool):
        value = 3
    # SPEC.md §0.4: lane retry budget is clamped to [1..5].
    return max(1, min(5, value))


def _prior_failure_on_base(state: dict[str, Any], graded_base_sha: str) -> bool:
    for event in _events(state):
        if not isinstance(event, dict):
            continue
        if str(event.get("base_sha")) != str(graded_base_sha):
            continue
        if event.get("status") != "charged":
            continue
        if event.get("verdict") != "PASS":
            # Unknown verdict on a charged attempt fails closed as a failure.
            return True
    return False


def _new_event(
    *,
    attempt_id: str,
    run_id: str | int,
    head_sha: str,
    graded_base_sha: str,
    content_id: str,
    kind: str,
    seed: str,
    now: datetime,
) -> dict[str, Any]:
    return {
        "attempt_id": attempt_id,
        "run_id": run_id,
        "head_sha": head_sha,
        "base_sha": graded_base_sha,
        "content_id": content_id,
        "kind": kind,
        "status": "reserved",
        "ephemeral_seed": seed,
        "reserved_at": _iso(now),
    }


def _reservation_result(
    state: dict[str, Any],
    *,
    kind: str,
    attempt_id: str,
    seed: str,
    seed_key: str,
    idempotent: bool,
    max_retries: int,
) -> dict[str, Any]:
    return {
        "reserved": True,
        "code": None,
        "kind": kind,
        "attempt_id": attempt_id,
        "ephemeral_seed": seed,
        "seed_key": seed_key,
        "idempotent": idempotent,
        "is_free_regrade": kind == "free_rebase",
        "is_remediation_round": kind == "remediation",
        "retries_used": _as_int(state.get("retries_used")),
        "max_retries": max_retries,
        "state": state,
        "state_valid": validate_schema("state", state)["valid"],
    }


def reserve_grading_attempt(
    state: dict[str, Any],
    *,
    contract: dict[str, Any],
    config: dict[str, Any] | None,
    run_id: str | int,
    fencing_token: str | int,
    graded_base_sha: str,
    head_sha: str,
    content_id: str,
    attempt_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Atomically reserve a remediation, free rebase or charged attempt."""

    require_fencing_token(state, fencing_token)
    current = _utc_now(now)

    task_id = str(contract.get("task_id") or state.get("task_id") or "")
    contract_sha256 = str(
        state.get("contract_sha256") or contract.get("public_packet_sha256") or ""
    )
    attempt = attempt_id or f"{task_id}:{head_sha}:{run_id}"

    budgets = merge_budgets(config)
    lane = str(contract.get("lane") or "standard")
    max_retries = _lane_retry_budget(budgets, lane)
    max_free = max(0, _budget_int(budgets, "max_free_regrades_per_task", 3))
    max_remediation = max(
        0, _budget_int(budgets, "max_audit_remediation_rounds", 1)
    )

    existing = _find_event(state, attempt, run_id)
    if existing is not None:
        kind = str(existing.get("kind") or "charged")
        seed = str(existing.get("ephemeral_seed") or "")
        seed_key = ephemeral_seed_key(task_id, contract_sha256, content_id)
        return _reservation_result(
            state,
            kind=kind,
            attempt_id=attempt,
            seed=seed,
            seed_key=seed_key,
            idempotent=True,
            max_retries=max_retries,
        )

    seeds = _seed_map(state)
    seed_key = ephemeral_seed_key(task_id, contract_sha256, content_id)
    events = _events(state)

    # Case 1 -- atomic remediation reservation (SPEC.md §1.4.1(5)).
    remediation_used = _as_int(state.get("audit_remediation_attempts_used"))
    if (
        state.get("last_verdict") == "PASS"
        and state.get("last_audit_status") == "FINDINGS_OPEN"
        and bool(state.get("audited_head_sha"))
        and remediation_used < max_remediation
    ):
        state["audit_remediation_attempts_used"] = remediation_used + 1
        seed = str(seeds.get(seed_key) or secrets.token_hex(16))
        seeds[seed_key] = seed
        events.append(
            _new_event(
                attempt_id=attempt,
                run_id=run_id,
                head_sha=head_sha,
                graded_base_sha=graded_base_sha,
                content_id=content_id,
                kind="remediation",
                seed=seed,
                now=current,
            )
        )
        return _reservation_result(
            state,
            kind="remediation",
            attempt_id=attempt,
            seed=seed,
            seed_key=seed_key,
            idempotent=False,
            max_retries=max_retries,
        )

    # Case 2 -- eligible content-identical free rebase regrade.
    last_base = state.get("last_graded_base_sha")
    free_used = _as_int(state.get("free_regrades_used"))
    if (
        isinstance(last_base, str)
        and last_base
        and graded_base_sha != last_base
        and content_id == state.get("last_content_id")
        and seed_key in seeds
        and not _prior_failure_on_base(state, graded_base_sha)
        and free_used < max_free
    ):
        # NEVER draw a fresh CSPRNG seed on a free rebase (SPEC.md §4.1.1(2)).
        seed = str(seeds[seed_key])
        events.append(
            _new_event(
                attempt_id=attempt,
                run_id=run_id,
                head_sha=head_sha,
                graded_base_sha=graded_base_sha,
                content_id=content_id,
                kind="free_rebase",
                seed=seed,
                now=current,
            )
        )
        return _reservation_result(
            state,
            kind="free_rebase",
            attempt_id=attempt,
            seed=seed,
            seed_key=seed_key,
            idempotent=False,
            max_retries=max_retries,
        )

    # Case 3 -- standard charged attempt with retry-budget enforcement.
    retries_used = _as_int(state.get("retries_used"))
    if retries_used >= max_retries:
        return {
            "reserved": False,
            "code": "RETRY_BUDGET_EXHAUSTED",
            "kind": None,
            "attempt_id": attempt,
            "ephemeral_seed": None,
            "seed_key": seed_key,
            "idempotent": False,
            "is_free_regrade": False,
            "is_remediation_round": False,
            "retries_used": retries_used,
            "max_retries": max_retries,
            "state": state,
            "state_valid": validate_schema("state", state)["valid"],
        }

    seed = str(seeds.get(seed_key) or secrets.token_hex(16))
    seeds[seed_key] = seed
    events.append(
        _new_event(
            attempt_id=attempt,
            run_id=run_id,
            head_sha=head_sha,
            graded_base_sha=graded_base_sha,
            content_id=content_id,
            kind="charged",
            seed=seed,
            now=current,
        )
    )
    return _reservation_result(
        state,
        kind="charged",
        attempt_id=attempt,
        seed=seed,
        seed_key=seed_key,
        idempotent=False,
        max_retries=max_retries,
    )


def settle_ledger_attempt(
    state: dict[str, Any],
    *,
    attempt_id: str,
    run_id: str | int,
    fencing_token: str | int,
    outcome: Literal["charged", "refunded"],
    reason: str,
    verdict: str | None = None,
    graded_base_sha: str | None = None,
    head_tree_sha: str | None = None,
    contract_sha256: str | None = None,
    regressions_sha: str | None = None,
    engine_lock_sha: str | None = None,
    content_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Idempotent ``reserved -> charged | refunded`` settlement."""

    require_fencing_token(state, fencing_token)
    current = _utc_now(now)
    event = _find_event(state, attempt_id, run_id)
    if event is None:
        return {
            "settled": False,
            "code": "ATTEMPT_NOT_FOUND",
            "attempt_id": attempt_id,
            "state": state,
            "state_valid": validate_schema("state", state)["valid"],
        }
    result = _apply_settlement(
        state,
        event,
        outcome=outcome,
        reason=reason,
        verdict=verdict,
        graded_base_sha=graded_base_sha,
        head_tree_sha=head_tree_sha,
        contract_sha256=contract_sha256,
        regressions_sha=regressions_sha,
        engine_lock_sha=engine_lock_sha,
        content_id=content_id,
        now=current,
    )
    result["state"] = state
    result["state_valid"] = validate_schema("state", state)["valid"]
    return result


# ---------------------------------------------------------------------------
# Public Check-Run external_id
# ---------------------------------------------------------------------------


def format_external_id(
    *,
    task_id: str | None = None,
    contract_sha256: str | None = None,
    head_sha: str,
    lane: str = "standard",
    regressions_sha: str | None = None,
    dep_update: bool = False,
) -> str:
    """Exact SPEC.md §1.3.3(3) external-id formats."""

    if lane == "fast":
        return f"fast-lane:{head_sha}"
    if dep_update:
        return f"dep-update:{regressions_sha or ''}:{head_sha}"
    if not task_id or not contract_sha256:
        raise LedgerError(
            "standard external_id requires task_id and contract_sha256"
        )
    return f"{task_id}:{contract_sha256}:{head_sha}"
