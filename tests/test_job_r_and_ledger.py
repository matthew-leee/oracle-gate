"""CAS lease, ledger, archive staging, dependency diff and ``Job R`` tests."""

from __future__ import annotations

import io
import json
import pathlib
import tarfile
from datetime import datetime, timedelta, timezone

import pytest
import zstandard

from oracle_gate import ledger
import oracle_gate.job_r as job_r_module
from oracle_gate.archive_stage import (
    ArchiveStageError,
    bare_fetch_refs,
    export_rc_overlay_archive,
    export_sterile_archive,
    extract_verified_archive,
    resolve_pr_head_ref,
    resolve_refs_heads_main,
    resolve_tree_sha,
)
from oracle_gate.dep_diff import compute_dependency_diff
from oracle_gate.job_r import run_job_r
from oracle_gate.locked_paths import GitCommandError
from oracle_gate.schemas import validate_schema
from oracle_gate.yaml_io import dump_yaml, load_structured_file
from support import (
    GitRepo,
    base_config,
    build_contract,
    contract_state,
    static_gate_repo,
    write_contract_files,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
SHA_A = "a" * 40
SHA_B = "b" * 40
SHA_C = "c" * 40
SHA_D = "d" * 40
CONTENT_ID = "e" * 64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def new_contract_state(**overrides):
    contract = build_contract()
    state = contract_state(contract)
    state.update(overrides)
    return contract, state


def acquire(state, *, head_sha=SHA_A, run_id=1, now=T0, **kwargs):
    return ledger.acquire_lease(
        state, run_id=run_id, head_sha=head_sha, now=now, **kwargs
    )


def reserve(state, contract, *, token, base_sha=SHA_B, head_sha=SHA_A, content_id=CONTENT_ID, run_id=1, config=None):
    return ledger.reserve_grading_attempt(
        state,
        contract=contract,
        config=config,
        run_id=run_id,
        fencing_token=token,
        graded_base_sha=base_sha,
        head_sha=head_sha,
        content_id=content_id,
        now=T0,
    )


def settle(state, reservation, *, token, outcome="charged", reason="GRADE_COMPLETED", run_id=1, verdict=None, **kwargs):
    return ledger.settle_ledger_attempt(
        state,
        attempt_id=reservation["attempt_id"],
        run_id=run_id,
        fencing_token=token,
        outcome=outcome,
        reason=reason,
        verdict=verdict,
        now=T0,
        **kwargs,
    )


def make_repo(tmp_path, files: dict[str, str | bytes] | None = None):
    repo = GitRepo(tmp_path / "repo")
    for path, content in (files or {}).items():
        repo.write(path, content)
    base = repo.commit("base")
    return repo, base


def standard_head_repo(tmp_path, *, config: dict | None = None):
    repo, base = static_gate_repo(tmp_path / "repo", config=config)
    repo.write("src/core.py", "VALUE = 2\n")
    repo.write(
        "tests/test_core.py",
        "from src.core import VALUE\n\ndef test_value():\n    assert VALUE == 2\n",
    )
    repo.write(
        "tests/test_more.py",
        "from src.core import VALUE\n\ndef test_more():\n    assert VALUE == 2\n",
    )
    head = repo.commit("head")
    return repo, base, head


def write_meta(tmp_path, contract, mutate=None):
    contract_path, state_path, state = write_contract_files(tmp_path / "meta", contract)
    if mutate is not None:
        mutate(state)
        state_path.write_text(dump_yaml(state), encoding="utf-8", newline="\n")
    return contract_path, state_path, state


def archive_members(path: str | pathlib.Path):
    payload = zstandard.ZstdDecompressor().decompress(pathlib.Path(path).read_bytes())
    members: dict[str, tuple[tarfile.TarInfo, bytes]] = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as tar:
        for member in tar.getmembers():
            handle = tar.extractfile(member) if member.isfile() else None
            members[member.name] = (member, handle.read() if handle else b"")
    return members


# ---------------------------------------------------------------------------
# Per-PR queue and lease TTL
# ---------------------------------------------------------------------------


def test_per_pr_concurrency_group_is_per_pr():
    group = ledger.per_pr_concurrency_group("owner/example-service", 12)
    assert group == {
        "group": "grade-owner/example-service-pr-12",
        "cancel-in-progress": False,
    }
    assert ledger.per_pr_concurrency_group("owner/example-service", 13)["group"] != group[
        "group"
    ]


def test_lease_ttl_is_strictly_greater_than_build_plus_grade():
    assert ledger.compute_lease_ttl_seconds(None) == 600 + 300 + 180
    config = {"budgets": {"max_sut_build_seconds": 100, "max_grade_seconds": 50}}
    assert ledger.compute_lease_ttl_seconds(config) == 100 + 50 + 180
    assert ledger.compute_lease_ttl_seconds(config) > 100 + 50


# ---------------------------------------------------------------------------
# CAS lease and fencing
# ---------------------------------------------------------------------------


def test_acquire_lease_issues_monotonic_fencing_tokens():
    _contract, state = new_contract_state()
    first = acquire(state)
    assert first["acquired"] is True
    assert first["fencing_token"] == 1
    assert first["reclaimed"] is False

    held = acquire(state, run_id=2)
    assert held["acquired"] is False
    assert held["code"] == "LEASE_HELD"
    assert held["fencing_token"] is None

    released = ledger.release_lease(state, first["fencing_token"])
    assert released["released"] is True
    assert state["lease"] is None

    second = acquire(state, run_id=3)
    assert second["acquired"] is True
    assert second["fencing_token"] == 2


def test_expired_lease_without_verdict_is_refunded():
    contract, state = new_contract_state()
    first = acquire(state)
    reserve(state, contract, token=first["fencing_token"])

    ttl = ledger.compute_lease_ttl_seconds(None)
    later = T0 + timedelta(seconds=ttl + 5)
    reclaimed = acquire(state, run_id=2, now=later)

    assert reclaimed["acquired"] is True
    assert reclaimed["reclaimed"] is True
    assert reclaimed["fencing_token"] == 2
    settlement = reclaimed["reclaim_settlement"]
    assert settlement["outcome"] == "refunded"
    assert settlement["reason"] == "INFRA_OUTAGE"
    assert settlement["dead_lease_reclaimed"] is True
    assert state["retries_used"] == 0
    assert state["ledger_events"][0]["status"] == "refunded"


def test_expired_lease_with_posted_verdict_is_charged():
    contract, state = new_contract_state()
    first = acquire(state)
    reserve(state, contract, token=first["fencing_token"])

    ttl = ledger.compute_lease_ttl_seconds(None)
    later = T0 + timedelta(seconds=ttl + 5)
    reclaimed = acquire(
        state,
        run_id=2,
        now=later,
        check_run_lookup=lambda sha: {"status": "completed", "conclusion": "success"},
    )

    assert reclaimed["reclaim_settlement"]["outcome"] == "charged"
    assert state["retries_used"] == 1
    assert state["ledger_events"][0]["status"] == "charged"


def test_release_lease_rejects_a_mismatched_fencing_token():
    _contract, state = new_contract_state()
    acquire(state)
    result = ledger.release_lease(state, 999)
    assert result["released"] is False
    assert result["reason"] == "FENCING_TOKEN_MISMATCH"
    assert state["lease"]["fencing_token"] == 1


def test_fencing_token_verification_helpers():
    _contract, state = new_contract_state()
    acquire(state)
    assert ledger.verify_fencing_token(state, 1) is True
    assert ledger.verify_fencing_token(state, "1") is True
    assert ledger.verify_fencing_token(state, 2) is False
    ledger.require_fencing_token(state, 1)
    with pytest.raises(ledger.FencingTokenError):
        ledger.require_fencing_token(state, 2)


def test_release_if_no_handoff_retains_only_on_success_handoff():
    _contract, state = new_contract_state()
    acquire(state)
    retained = ledger.release_lease_if_no_handoff(
        state, 1, job_status="success", skip_job_g=False
    )
    assert retained["released"] is False
    assert retained["retained_for_job_g"] is True
    assert state["lease"] is not None

    released = ledger.release_lease_if_no_handoff(
        state, 1, job_status="success", skip_job_g=True
    )
    assert released["released"] is True
    assert state["lease"] is None


def test_release_if_no_handoff_releases_on_failure():
    _contract, state = new_contract_state()
    acquire(state)
    released = ledger.release_lease_if_no_handoff(
        state, 1, job_status="failure", skip_job_g=False
    )
    assert released["released"] is True


# ---------------------------------------------------------------------------
# Five-key no-op cache
# ---------------------------------------------------------------------------


def test_noop_cache_requires_all_five_keys_and_a_verdict():
    _contract, state = new_contract_state(
        last_graded_base_sha=SHA_A,
        last_graded_tree_sha=SHA_B,
        last_graded_contract_sha256=SHA_C,
        contract_sha256=SHA_C,
        regressions_sha=SHA_D,
        engine_lock_sha=SHA_A,
        last_verdict="PASS",
    )
    keys = dict(
        graded_base_sha=SHA_A,
        head_tree_sha=SHA_B,
        contract_sha256=SHA_C,
        regressions_sha=SHA_D,
        engine_lock_sha=SHA_A,
    )
    hit = ledger.check_noop_cache(state, **keys)
    assert hit["hit"] is True
    assert hit["verdict"] == "PASS"

    miss = ledger.check_noop_cache(state, **{**keys, "engine_lock_sha": SHA_B})
    assert miss["hit"] is False
    assert "engine_lock_sha" in miss["mismatched_keys"]

    state["last_verdict"] = None
    no_verdict = ledger.check_noop_cache(state, **keys)
    assert no_verdict["hit"] is False
    assert "last_verdict" in no_verdict["mismatched_keys"]


def test_noop_cache_contract_key_requires_both_fields():
    _contract, state = new_contract_state(
        last_graded_base_sha=SHA_A,
        last_graded_tree_sha=SHA_B,
        contract_sha256=SHA_C,
        regressions_sha=SHA_D,
        engine_lock_sha=SHA_A,
        last_verdict="FAIL",
    )
    keys = dict(
        graded_base_sha=SHA_A,
        head_tree_sha=SHA_B,
        contract_sha256=SHA_C,
        regressions_sha=SHA_D,
        engine_lock_sha=SHA_A,
    )
    # The derived last-graded contract key is absent but contract_sha256
    # matches, which is the permitted fallback.
    assert ledger.check_noop_cache(state, **keys)["hit"] is True


# ---------------------------------------------------------------------------
# Content identity (git patch-id --verbatim)
# ---------------------------------------------------------------------------


def test_content_id_changes_for_whitespace_only_edits(tmp_path):
    repo, base = make_repo(tmp_path, {"src/a.py": "x = 0\n"})
    repo.write("src/a.py", "x=1\n")
    first = repo.commit("first")
    repo.write("src/a.py", "x = 1\n")
    second = repo.commit("second")

    first_id = ledger.compute_content_id(repo.path, base, first)
    second_id = ledger.compute_content_id(repo.path, base, second)
    assert first_id != second_id


def test_content_id_is_stable_across_a_clean_rebase(tmp_path):
    repo, base = make_repo(tmp_path, {"src/a.py": "a = 1\n", "README.md": "r\n"})
    repo.git("checkout", "-b", "feature")
    repo.write("src/a.py", "a = 2\n")
    original = repo.commit("feature")
    original_id = ledger.compute_content_id(repo.path, base, original)

    repo.git("checkout", "main")
    repo.write("README.md", "r2\n")
    new_base = repo.commit("advance main")
    repo.git("checkout", "feature")
    repo.git("rebase", "main")
    rebased = repo.head()

    assert rebased != original
    assert ledger.compute_content_id(repo.path, new_base, rebased) == original_id


def test_content_id_is_deterministic_for_empty_commits(tmp_path):
    repo, base = make_repo(tmp_path, {"src/a.py": "a = 1\n"})
    repo.git("commit", "--allow-empty", "-m", "empty one")
    first = repo.head()
    repo.git("commit", "--allow-empty", "-m", "empty two")
    second = repo.head()

    assert ledger.compute_content_id(repo.path, base, first) == ledger.compute_content_id(
        repo.path, base, second
    )
    repo.write("src/a.py", "a = 2\n")
    changed = repo.commit("real change")
    assert ledger.compute_content_id(repo.path, base, changed) != ledger.compute_content_id(
        repo.path, base, first
    )


def test_content_id_changes_for_mode_only_and_binary_edits(tmp_path):
    repo, base = make_repo(tmp_path, {"bin/run.sh": "#!/bin/sh\necho hi\n"})
    (repo.path / "bin/run.sh").chmod(0o755)
    executable = repo.commit("exec bit")
    assert ledger.compute_content_id(
        repo.path, base, executable
    ) != ledger.compute_content_id(repo.path, base, base)

    binary_repo, binary_base = make_repo(tmp_path / "binary", {"data.bin": b"\x00\x01"})
    binary_repo.write("data.bin", b"\x00\x02")
    binary_head = binary_repo.commit("binary")
    assert ledger.compute_content_id(
        binary_repo.path, binary_base, binary_head
    ) != ledger.compute_content_id(binary_repo.path, binary_base, binary_base)


# ---------------------------------------------------------------------------
# Reservation and settlement
# ---------------------------------------------------------------------------


def test_standard_reservation_records_seed_and_is_idempotent():
    contract, state = new_contract_state()
    token = acquire(state)["fencing_token"]

    first = reserve(state, contract, token=token)
    assert first["reserved"] is True
    assert first["kind"] == "charged"
    assert first["is_free_regrade"] is False
    assert first["is_remediation_round"] is False
    assert len(first["ephemeral_seed"]) == 32
    assert state["ephemeral_seeds"][first["seed_key"]] == first["ephemeral_seed"]

    again = reserve(state, contract, token=token)
    assert again["idempotent"] is True
    assert again["ephemeral_seed"] == first["ephemeral_seed"]
    assert len(state["ledger_events"]) == 1
    assert state["retries_used"] == 0


def test_retry_budget_exhausted_fails_closed():
    contract, state = new_contract_state(retries_used=1)
    token = acquire(state)["fencing_token"]
    config = base_config()
    config["budgets"]["by_lane"]["standard"]["max_grading_retries_per_task"] = 1

    result = reserve(state, contract, token=token, config=config)
    assert result["reserved"] is False
    assert result["code"] == "RETRY_BUDGET_EXHAUSTED"
    assert state["ledger_events"] == []


def test_free_rebase_reuses_the_ledger_recorded_seed():
    contract, state = new_contract_state()
    seed_key = ledger.ephemeral_seed_key(
        contract["task_id"], state["contract_sha256"], CONTENT_ID
    )
    state.update(
        last_graded_base_sha=SHA_C,
        last_content_id=CONTENT_ID,
        last_verdict="PASS",
        ephemeral_seeds={seed_key: "recorded-seed"},
    )
    token = acquire(state)["fencing_token"]

    result = reserve(state, contract, token=token, base_sha=SHA_D)
    assert result["kind"] == "free_rebase"
    assert result["is_free_regrade"] is True
    assert result["ephemeral_seed"] == "recorded-seed"

    settle(state, result, token=token, verdict="PASS")
    assert state["free_regrades_used"] == 1
    assert state["retries_used"] == 0


def test_prior_failure_on_new_base_blocks_free_rebase():
    contract, state = new_contract_state()
    seed_key = ledger.ephemeral_seed_key(
        contract["task_id"], state["contract_sha256"], CONTENT_ID
    )
    state.update(
        last_graded_base_sha=SHA_C,
        last_content_id=CONTENT_ID,
        last_verdict="PASS",
        ephemeral_seeds={seed_key: "recorded-seed"},
        ledger_events=[
            {
                "attempt_id": "prior",
                "run_id": 0,
                "base_sha": SHA_D,
                "status": "charged",
                "kind": "charged",
                "verdict": "FAIL",
            }
        ],
    )
    token = acquire(state)["fencing_token"]

    result = reserve(state, contract, token=token, base_sha=SHA_D)
    assert result["kind"] == "charged"
    assert result["is_free_regrade"] is False


def test_remediation_reservation_increments_counter_without_a_retry():
    contract, state = new_contract_state(
        last_verdict="PASS",
        last_audit_status="FINDINGS_OPEN",
        audited_head_sha=SHA_C,
        audit_remediation_attempts_used=0,
    )
    token = acquire(state)["fencing_token"]

    result = reserve(state, contract, token=token)
    assert result["kind"] == "remediation"
    assert result["is_remediation_round"] is True
    assert state["audit_remediation_attempts_used"] == 1
    assert state["retries_used"] == 0

    settle(state, result, token=token, verdict="FAIL")
    assert state["retries_used"] == 0
    assert state["audit_remediation_attempts_used"] == 1


def test_remediation_requires_an_audited_head_and_remaining_rounds():
    contract, state = new_contract_state(
        last_verdict="PASS",
        last_audit_status="FINDINGS_OPEN",
        audited_head_sha=None,
        audit_remediation_attempts_used=0,
    )
    token = acquire(state)["fencing_token"]
    assert reserve(state, contract, token=token)["kind"] == "charged"

    state["audited_head_sha"] = SHA_C
    state["audit_remediation_attempts_used"] = 1
    second = reserve(
        state, contract, token=token, head_sha=SHA_D, content_id="f" * 64
    )
    assert second["kind"] == "charged"


def test_settlement_is_idempotent():
    contract, state = new_contract_state()
    token = acquire(state)["fencing_token"]
    reservation = reserve(state, contract, token=token)

    first = settle(state, reservation, token=token, verdict="PASS")
    assert first["outcome"] == "charged"
    assert state["retries_used"] == 1

    second = settle(state, reservation, token=token, outcome="refunded", reason="INFRA_OUTAGE")
    assert second["idempotent"] is True
    assert second["outcome"] == "charged"
    assert state["retries_used"] == 1


def test_non_refundable_reason_always_charges():
    contract, state = new_contract_state()
    token = acquire(state)["fencing_token"]
    reservation = reserve(state, contract, token=token)

    result = settle(
        state,
        reservation,
        token=token,
        outcome="refunded",
        reason="SUT_BUILD_FAILED",
    )
    assert result["outcome"] == "charged"
    assert state["retries_used"] == 1


def test_refundable_reason_refunds_without_charging():
    contract, state = new_contract_state()
    token = acquire(state)["fencing_token"]
    reservation = reserve(state, contract, token=token)

    result = settle(
        state,
        reservation,
        token=token,
        outcome="refunded",
        reason="INFRA_OUTAGE",
    )
    assert result["outcome"] == "refunded"
    assert state["retries_used"] == 0


def test_settlement_updates_last_graded_keys_and_enables_cache():
    contract, state = new_contract_state()
    token = acquire(state)["fencing_token"]
    reservation = reserve(state, contract, token=token)

    settle(
        state,
        reservation,
        token=token,
        verdict="PASS",
        graded_base_sha=SHA_B,
        head_tree_sha=SHA_C,
        contract_sha256=SHA_D,
        regressions_sha=SHA_A,
        engine_lock_sha=SHA_B,
        content_id=CONTENT_ID,
    )
    assert state["last_verdict"] == "PASS"
    assert state["last_graded_base_sha"] == SHA_B
    assert state["last_graded_tree_sha"] == SHA_C
    assert state["last_content_id"] == CONTENT_ID
    assert state["regressions_sha"] == SHA_A
    assert state["engine_lock_sha"] == SHA_B

    hit = ledger.check_noop_cache(
        state,
        graded_base_sha=SHA_B,
        head_tree_sha=SHA_C,
        contract_sha256=SHA_D,
        regressions_sha=SHA_A,
        engine_lock_sha=SHA_B,
    )
    assert hit["hit"] is True


def test_settlement_requires_the_current_fencing_token():
    contract, state = new_contract_state()
    token = acquire(state)["fencing_token"]
    reservation = reserve(state, contract, token=token)
    with pytest.raises(ledger.FencingTokenError):
        settle(state, reservation, token=token + 1)


def test_state_stays_schema_valid_after_ledger_operations():
    contract, state = new_contract_state()
    token = acquire(state)["fencing_token"]
    reservation = reserve(state, contract, token=token)
    settle(state, reservation, token=token, verdict="PASS")
    assert validate_schema("state", state)["valid"] is True


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"head_sha": SHA_A, "lane": "fast"}, f"fast-lane:{SHA_A}"),
        (
            {"head_sha": SHA_A, "dep_update": True, "regressions_sha": SHA_B},
            f"dep-update:{SHA_B}:{SHA_A}",
        ),
        (
            {"head_sha": SHA_A, "task_id": "TASK-1", "contract_sha256": SHA_C},
            f"TASK-1:{SHA_C}:{SHA_A}",
        ),
    ],
)
def test_format_external_id(kwargs, expected):
    assert ledger.format_external_id(**kwargs) == expected


# ---------------------------------------------------------------------------
# Bare fetch and sterile archives
# ---------------------------------------------------------------------------


def test_bare_fetch_and_direct_ref_resolution(tmp_path):
    repo, base = make_repo(tmp_path / "origin", {"src/a.py": "a = 1\n"})
    repo.git("update-ref", "refs/pull/12/head", base)

    dest = bare_fetch_refs(
        repo.path, tmp_path / "bare", pr_number=12, allow_local_transport=True
    )
    assert resolve_refs_heads_main(dest) == base
    assert resolve_pr_head_ref(dest, 12) == base
    expected_tree = repo.git("rev-parse", f"{base}^{{tree}}").strip()
    assert resolve_tree_sha(dest, base) == expected_tree


def test_bare_fetch_blocks_local_transport_by_default(tmp_path):
    repo, _base = make_repo(tmp_path / "origin", {"src/a.py": "a = 1\n"})
    with pytest.raises(GitCommandError):
        bare_fetch_refs(repo.path, tmp_path / "bare")


def test_sterile_archive_preserves_modes_and_extracts(tmp_path):
    repo, base = make_repo(
        tmp_path, {"bin/run.sh": "#!/bin/sh\necho hi\n", "README.md": "hello\n"}
    )
    (repo.path / "bin/run.sh").chmod(0o755)
    head = repo.commit("exec")
    out = tmp_path / "sut-source.tar.zst"

    info = export_sterile_archive(repo.path, head, out)
    assert info["file_count"] == 2
    assert info["entries"] == sorted(["README.md", "bin/run.sh"])
    assert info["tree_sha"] == repo.git("rev-parse", f"{head}^{{tree}}").strip()

    members = archive_members(out)
    executable, _ = members["bin/run.sh"]
    plain, _ = members["README.md"]
    assert executable.mode == 0o755
    assert plain.mode == 0o644
    assert executable.uid == executable.gid == 0
    assert executable.mtime == 0

    destination = extract_verified_archive(out, info["sha256"], tmp_path / "extracted")
    assert (destination / "bin/run.sh").read_text(encoding="utf-8") == "#!/bin/sh\necho hi\n"


def test_archive_sha256_mismatch_fails_closed(tmp_path):
    repo, _base = make_repo(tmp_path, {"README.md": "hello\n"})
    head = repo.head()
    out = tmp_path / "sut-source.tar.zst"
    export_sterile_archive(repo.path, head, out)

    with pytest.raises(ArchiveStageError) as raised:
        extract_verified_archive(out, "0" * 64, tmp_path / "extracted")
    assert raised.value.code == "ARCHIVE_SHA256_MISMATCH"


def test_gitattributes_export_ignore_fails_archive_reconciliation(tmp_path):
    repo, _base = make_repo(
        tmp_path,
        {".gitattributes": "secret.txt export-ignore\n", "secret.txt": "hidden\n"},
    )
    head = repo.head()
    with pytest.raises(ArchiveStageError) as raised:
        export_sterile_archive(repo.path, head, tmp_path / "sut-source.tar.zst")
    assert raised.value.code == "ARCHIVE_TREE_MISMATCH"


def test_rc_overlay_keeps_base_non_test_files(tmp_path):
    repo, base = make_repo(
        tmp_path,
        {
            "src/a.py": "a = 1\n",
            "tests/test_a.py": "def test_a():\n    assert 1 == 1\n",
        },
    )
    repo.write("src/a.py", "a = 2\n")
    repo.write("tests/test_a.py", "def test_a():\n    assert 2 == 2\n")
    repo.write("tests/test_b.py", "def test_b():\n    assert 2 == 2\n")
    head = repo.commit("head")

    out = tmp_path / "rc-source.tar.zst"
    info = export_rc_overlay_archive(repo.path, base, head, ["tests/**"], out)
    assert info["overlaid_test_paths"] == ["tests/test_a.py", "tests/test_b.py"]

    members = archive_members(out)
    assert members["src/a.py"][1] == b"a = 1\n"
    assert members["tests/test_a.py"][1] == b"def test_a():\n    assert 2 == 2\n"
    assert "tests/test_b.py" in members


# ---------------------------------------------------------------------------
# Dependency diff
# ---------------------------------------------------------------------------


def test_dependency_diff_reports_manifests_and_conftest(tmp_path):
    repo, base = make_repo(
        tmp_path,
        {
            "package.json": json.dumps(
                {"dependencies": {"axios": "^1.0.0", "left-pad": "1.0.0"}}
            ),
            "pyproject.toml": "[project]\nname = 'x'\ndependencies = ['requests>=2.0']\n",
            "requirements.txt": "flask==2.0\n",
            "tests/conftest.py": "import pytest\n",
        },
    )
    repo.write(
        "package.json",
        json.dumps({"dependencies": {"axios": "^1.7.0", "express": "^4.0.0"}}),
    )
    repo.write(
        "pyproject.toml",
        "[project]\nname = 'x'\ndependencies = ['requests>=2.31']\n",
    )
    repo.write("requirements.txt", "flask==2.0\nhttpx==0.27\n")
    repo.write("tests/conftest.py", "import pytest\n\npytest_plugins = []\n")
    head = repo.commit("deps")

    diff = compute_dependency_diff(repo.path, base, head)
    assert "package.json:express@^4.0.0" in diff["added"]
    assert "package.json:left-pad@1.0.0" in diff["removed"]
    assert "package.json:axios@^1.0.0->^1.7.0" in diff["changed"]
    assert (
        "pyproject.toml:requests@requests>=2.0->requests>=2.31" in diff["changed"]
    )
    assert "requirements.txt:httpx@httpx==0.27" in diff["added"]
    assert diff["manifest_files"] == sorted(
        ["package.json", "pyproject.toml", "requirements.txt"]
    )
    assert diff["conftest_diff"] == {
        "conftest_modified": True,
        "conftest_paths": ["tests/conftest.py"],
    }
    assert diff["counts"] == {"added": 2, "removed": 1, "changed": 2}


def test_dependency_diff_without_manifest_changes(tmp_path):
    repo, base = make_repo(tmp_path, {"src/a.py": "a = 1\n"})
    repo.write("src/a.py", "a = 2\n")
    head = repo.commit("code")
    diff = compute_dependency_diff(repo.path, base, head)
    assert diff["manifest_files"] == []
    assert diff["added"] == diff["removed"] == diff["changed"] == []
    assert diff["conftest_diff"]["conftest_modified"] is False


# ---------------------------------------------------------------------------
# Job R end to end
# ---------------------------------------------------------------------------


def run_standard(tmp_path, contract, repo, base, head, mutate=None, **kwargs):
    contract_path, state_path, state = write_meta(tmp_path, contract, mutate)
    result = run_job_r(
        repo.path,
        contract_path,
        state_path,
        12,
        head,
        1,
        tmp_path / "work",
        base_sha=base,
        **kwargs,
    )
    return result, state_path


def test_job_r_success_hands_off_and_retains_the_lease(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()
    result, state_path = run_standard(
        tmp_path,
        contract,
        repo,
        base,
        head,
        regressions_sha=SHA_A,
        engine_lock_sha=SHA_B,
        pr_meta={"state": "open", "merged": False, "user": {"login": "builder-bot"}},
    )

    assert result["passed"] is True
    assert result["status"] == "HANDOFF_TO_JOB_G"
    assert result["skip_job_g"] is False
    assert result["lease_released"] is False
    assert result["fast_lane_short_circuit"] is False
    assert result["noop_cache_hit"] is False
    assert result["attempt_id"]
    assert result["ephemeral_seed"]
    assert result["content_id"]
    assert result["sut_archive"]["file_count"] > 0
    assert result["rc_archive"]["overlaid_test_paths"] == [
        "tests/test_core.py",
        "tests/test_more.py",
    ]
    assert result["external_id"].startswith("TASK-2026-042:")
    assert result["dependency_diff"]["manifest_files"] == []
    assert validate_schema("oracle-grade", result["public_grade_payload"])["valid"] is True

    persisted = load_structured_file(state_path)
    assert persisted["lease"] is not None
    assert persisted["ledger_events"][0]["status"] == "reserved"
    assert validate_schema("state", persisted)["valid"] is True
    assert (tmp_path / "work" / "sut-source.tar.zst").exists()


def test_job_r_fast_lane_short_circuits_and_releases_the_lease(tmp_path):
    repo, base = static_gate_repo(tmp_path / "repo")
    repo.write("README.md", "# updated docs\n")
    head = repo.commit("docs")
    contract = build_contract(
        lane="fast", change_type="docs_only", ac_kinds=(), include_smoke=False
    )
    result, state_path = run_standard(tmp_path, contract, repo, base, head)

    assert result["passed"] is True
    assert result["status"] == "FAST_LANE_PASS"
    assert result["skip_job_g"] is True
    assert result["fast_lane_short_circuit"] is True
    assert result["lease_released"] is True
    assert result["external_id"] == f"fast-lane:{head}"
    persisted = load_structured_file(state_path)
    assert persisted["lease"] is None
    assert persisted["ledger_events"] == []


def test_job_r_fast_lane_blocks_locked_paths(tmp_path):
    repo, base = static_gate_repo(tmp_path / "repo")
    repo.write("REVIEW.md", "poisoned policy\n")
    head = repo.commit("review edit")
    contract = build_contract(
        lane="fast", change_type="docs_only", ac_kinds=(), include_smoke=False
    )
    result, state_path = run_standard(tmp_path, contract, repo, base, head)

    assert result["passed"] is False
    assert result["status"] == "LOCKED_PATH_VIOLATION"
    assert result["skip_job_g"] is False
    assert result["lease_released"] is True
    assert load_structured_file(state_path)["lease"] is None


def test_job_r_rejects_a_stale_base_without_charging(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    repo.write("oracle.config.yaml", dump_yaml(base_config()))
    repo.write("api/Dockerfile", "FROM scratch\n")
    repo.write("README.md", "main\n")
    base = repo.commit("main")
    repo.git("checkout", "--orphan", "other")
    repo.git("rm", "-rf", ".")
    repo.write("oracle.config.yaml", dump_yaml(base_config()))
    repo.write("README.md", "other\n")
    head = repo.commit("other root")

    contract = build_contract()
    result, state_path = run_standard(tmp_path, contract, repo, base, head)
    assert result["passed"] is False
    assert result["status"] == "STALE_BASE_REBASE_REQUIRED"
    assert result["lease_released"] is True
    persisted = load_structured_file(state_path)
    assert persisted["retries_used"] == 0
    assert persisted["ledger_events"] == []


def test_job_r_fails_closed_when_the_lease_is_held(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()

    def hold_lease(state):
        state["lease"] = {
            "lease_run_id": 9,
            "head_sha": head,
            "acquired_at": T0.isoformat(),
            "lease_expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            "fencing_token": 5,
        }

    result, _state_path = run_standard(
        tmp_path, contract, repo, base, head, mutate=hold_lease
    )
    assert result["passed"] is False
    assert result["status"] == "LEASE_HELD"
    assert result["lease_released"] is False
    assert result["state"]["lease"]["fencing_token"] == 5


def test_job_r_noop_cache_hit_releases_the_lease(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()
    tree_sha = repo.git("rev-parse", f"{head}^{{tree}}").strip()

    def seed_cache(state):
        state.update(
            last_graded_base_sha=base,
            last_graded_tree_sha=tree_sha,
            last_graded_contract_sha256=state["contract_sha256"],
            last_verdict="PASS",
            regressions_sha=SHA_A,
            engine_lock_sha=SHA_B,
        )

    result, state_path = run_standard(
        tmp_path,
        contract,
        repo,
        base,
        head,
        mutate=seed_cache,
        regressions_sha=SHA_A,
        engine_lock_sha=SHA_B,
    )
    assert result["passed"] is True
    assert result["status"] == "NOOP_CACHE_HIT"
    assert result["noop_cache_hit"] is True
    assert result["skip_job_g"] is True
    assert result["lease_released"] is True
    assert load_structured_file(state_path)["lease"] is None


def test_job_r_retry_budget_exhausted(tmp_path):
    config = base_config()
    config["budgets"]["by_lane"]["standard"]["max_grading_retries_per_task"] = 1
    repo, base, head = standard_head_repo(tmp_path, config=config)
    contract = build_contract()

    result, state_path = run_standard(
        tmp_path,
        contract,
        repo,
        base,
        head,
        mutate=lambda state: state.update(retries_used=1),
    )
    assert result["passed"] is False
    assert result["status"] == "RETRY_BUDGET_EXHAUSTED"
    assert result["lease_released"] is True
    persisted = load_structured_file(state_path)
    assert persisted["retries_used"] == 1
    assert persisted["ledger_events"] == []


def test_job_r_static_gate_failure_charges_the_reserved_attempt(tmp_path):
    repo, base = static_gate_repo(tmp_path / "repo")
    repo.write("src/core.py", "VALUE = 2\n")
    repo.write("tests/test_bad.py", "def test_bad():\n    assert True\n")
    head = repo.commit("vacuous test")
    contract = build_contract()

    result, state_path = run_standard(tmp_path, contract, repo, base, head)
    assert result["passed"] is False
    assert result["status"] == "NO_VACUOUS_ASSERTIONS"
    assert result["lease_released"] is True
    persisted = load_structured_file(state_path)
    assert persisted["retries_used"] == 1
    assert persisted["ledger_events"][0]["status"] == "charged"
    assert persisted["ledger_events"][0]["reason"] == "NO_VACUOUS_ASSERTIONS"


def test_job_r_rejects_an_untrusted_issue_author(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()
    result, state_path = run_standard(
        tmp_path,
        contract,
        repo,
        base,
        head,
        issue_meta={"number": 7, "user": {"login": "mallory"}},
        owner_login="owner",
        judge_app_login="oracle-judge[bot]",
    )
    assert result["passed"] is False
    assert result["status"] == "UNTRUSTED_TASK_ISSUE_AUTHOR"
    assert load_structured_file(state_path)["lease"] is None


def test_job_r_rejects_contract_hash_drift(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()
    result, _state_path = run_standard(
        tmp_path,
        contract,
        repo,
        base,
        head,
        mutate=lambda state: state.update(contract_sha256="0" * 64),
    )
    assert result["passed"] is False
    assert result["status"] == "CONTRACT_HASH_MISMATCH"


def test_job_r_rejects_a_closed_pull_request(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()
    result, _state_path = run_standard(
        tmp_path,
        contract,
        repo,
        base,
        head,
        pr_meta={"state": "closed", "merged": False},
    )
    assert result["passed"] is False
    assert result["status"] == "CONTRACT_NOT_ACTIVE"


def test_job_r_rejects_a_second_bound_pull_request(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()
    result, _state_path = run_standard(
        tmp_path,
        contract,
        repo,
        base,
        head,
        mutate=lambda state: state.update(bound_pr_number=99),
    )
    assert result["passed"] is False
    assert result["status"] == "CONTRACT_BINDING_MISMATCH"


# ---------------------------------------------------------------------------
# Batch 1 audit fixes: lease TTL, reclaim verdicts, atomicity and persistence
# ---------------------------------------------------------------------------


def test_extend_lease_ttl_helper_and_fencing_check():
    _contract, state = new_contract_state()
    token = acquire(state)["fencing_token"]
    config = {"budgets": {"max_sut_build_seconds": 1000, "max_grade_seconds": 500}}
    result = ledger.extend_lease_ttl(state, token, config, now=T0)
    assert result["ttl_seconds"] == 1680
    assert state["lease"]["lease_expires_at"] == (T0 + timedelta(seconds=1680)).isoformat()
    with pytest.raises(ledger.FencingTokenError):
        ledger.extend_lease_ttl(state, token + 1, config, now=T0)


def test_job_r_extends_lease_ttl_from_large_base_config_budgets(tmp_path):
    config = base_config()
    config["budgets"]["max_sut_build_seconds"] = 1800
    config["budgets"]["max_grade_seconds"] = 1200
    repo, base, head = standard_head_repo(tmp_path, config=config)
    contract = build_contract()

    result, state_path = run_standard(tmp_path, contract, repo, base, head, now=T0)
    assert result["passed"] is True
    persisted = load_structured_file(state_path)
    expires = datetime.fromisoformat(persisted["lease"]["lease_expires_at"])
    assert (expires - T0).total_seconds() == 1800 + 1200 + 180
    assert (expires - T0).total_seconds() > 1800 + 1200


@pytest.mark.parametrize("conclusion", ["failure", "timed_out", "action_required"])
def test_expired_lease_reclaim_records_fail_verdict_for_failed_check_run(conclusion):
    contract, state = new_contract_state()
    first = acquire(state)
    reserve(state, contract, token=first["fencing_token"])

    ttl = ledger.compute_lease_ttl_seconds(None)
    later = T0 + timedelta(seconds=ttl + 5)
    reclaimed = acquire(
        state,
        run_id=2,
        now=later,
        check_run_lookup=lambda sha: {"status": "completed", "conclusion": conclusion},
    )
    assert reclaimed["reclaim_settlement"]["outcome"] == "charged"
    assert reclaimed["reclaim_settlement"]["reason"] == "RECLAIMED_VERDICT_POSTED"
    assert state["ledger_events"][0]["verdict"] == "FAIL"
    assert state["last_verdict"] == "FAIL"
    assert state["retries_used"] == 1


def test_expired_lease_reclaim_records_pass_verdict_for_success_check_run():
    contract, state = new_contract_state()
    first = acquire(state)
    reserve(state, contract, token=first["fencing_token"])
    ttl = ledger.compute_lease_ttl_seconds(None)
    reclaimed = acquire(
        state,
        run_id=2,
        now=T0 + timedelta(seconds=ttl + 5),
        check_run_lookup=lambda sha: {"status": "completed", "conclusion": "success"},
    )
    assert state["ledger_events"][0]["verdict"] == "PASS"
    assert state["last_verdict"] == "PASS"
    assert reclaimed["reclaim_settlement"]["outcome"] == "charged"


def test_job_r_git_error_after_reservation_refunds_uncommitted_event(tmp_path, monkeypatch):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()

    def git_boom(*args, **kwargs):
        raise GitCommandError(["diff"], 1, "simulated git failure")

    monkeypatch.setattr(job_r_module, "evaluate_treesitter_static_gate", git_boom)
    result, state_path = run_standard(tmp_path, contract, repo, base, head)
    assert result["passed"] is False
    assert result["status"] == "GIT_ERROR"
    persisted = load_structured_file(state_path)
    assert persisted["retries_used"] == 0
    assert persisted["lease"] is None
    assert len(persisted["ledger_events"]) == 1
    assert persisted["ledger_events"][0]["status"] == "refunded"
    assert persisted["ledger_events"][0]["reason"] == "INFRA_OUTAGE"


def test_job_r_unexpected_exception_after_reservation_refunds_event(tmp_path, monkeypatch):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()

    def unexpected_boom(*args, **kwargs):
        raise RuntimeError("simulated unexpected failure")

    monkeypatch.setattr(job_r_module, "compute_dependency_diff", unexpected_boom)
    result, state_path = run_standard(tmp_path, contract, repo, base, head)
    assert result["passed"] is False
    assert result["status"] == "JOB_R_ERROR"
    persisted = load_structured_file(state_path)
    assert persisted["retries_used"] == 0
    assert persisted["lease"] is None
    assert persisted["ledger_events"][0]["status"] == "refunded"
    assert persisted["ledger_events"][0]["reason"] == "INFRA_OUTAGE"


def test_job_r_lease_held_does_not_overwrite_state_file(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()

    def hold_lease(state):
        state["lease"] = {
            "lease_run_id": 9,
            "head_sha": head,
            "acquired_at": T0.isoformat(),
            "lease_expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            "fencing_token": 5,
        }

    contract_path, state_path, _state = write_meta(tmp_path, contract, hold_lease)
    before = state_path.read_bytes()
    result = run_job_r(
        repo.path,
        contract_path,
        state_path,
        12,
        head,
        1,
        tmp_path / "work",
        base_sha=base,
    )
    assert result["status"] == "LEASE_HELD"
    assert result["lease_released"] is False
    assert state_path.read_bytes() == before


def test_job_r_fencing_token_mismatch_skips_state_write(tmp_path, monkeypatch):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()
    contract_path, state_path, _state = write_meta(tmp_path, contract)
    before = state_path.read_bytes()

    def fake_release(state, fencing_token, **kwargs):
        return {
            "released": False,
            "reason": "FENCING_TOKEN_MISMATCH",
            "state": state,
        }

    monkeypatch.setattr(job_r_module, "release_lease_if_no_handoff", fake_release)
    result = run_job_r(
        repo.path,
        contract_path,
        state_path,
        12,
        head,
        1,
        tmp_path / "work",
        base_sha=base,
        issue_meta={"number": 7, "user": {"login": "mallory"}},
        owner_login="owner",
        judge_app_login="oracle-judge[bot]",
    )
    assert result["lease_released"] is False
    assert state_path.read_bytes() == before


def test_job_r_does_not_bind_pr_before_pre_binding_checks_pass(tmp_path):
    repo, base, head = standard_head_repo(tmp_path)
    contract = build_contract()
    result, state_path = run_standard(
        tmp_path,
        contract,
        repo,
        base,
        head,
        mutate=lambda state: state.update(bound_pr_number=None),
        issue_meta={"number": 7, "user": {"login": "mallory"}},
        owner_login="owner",
        judge_app_login="oracle-judge[bot]",
    )
    assert result["status"] == "UNTRUSTED_TASK_ISSUE_AUTHOR"
    assert load_structured_file(state_path)["bound_pr_number"] is None

    stale_repo = GitRepo(tmp_path / "stale-repo")
    stale_repo.write("oracle.config.yaml", dump_yaml(base_config()))
    stale_repo.write("api/Dockerfile", "FROM scratch\n")
    stale_repo.write("README.md", "main\n")
    stale_base = stale_repo.commit("main")
    stale_repo.git("checkout", "--orphan", "other")
    stale_repo.git("rm", "-rf", ".")
    stale_repo.write("oracle.config.yaml", dump_yaml(base_config()))
    stale_repo.write("README.md", "other\n")
    stale_head = stale_repo.commit("other root")
    stale_result, stale_state_path = run_standard(
        tmp_path / "stale-meta",
        contract,
        stale_repo,
        stale_base,
        stale_head,
        mutate=lambda state: state.update(bound_pr_number=None),
    )
    assert stale_result["status"] == "STALE_BASE_REBASE_REQUIRED"
    assert load_structured_file(stale_state_path)["bound_pr_number"] is None
