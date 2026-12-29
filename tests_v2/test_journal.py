"""Tests for host-signed cumulative journal & reverted ghost-edit detection (SPEC-V2.md §4)."""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

from oracle_gate.journal import (
    HostJournal,
    JournalError,
    assert_journal_outside_sandbox,
    snapshot_file_hash,
    verify_journal,
)
from oracle_gate.yaml_io import sha256_text


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _make_repo(repo: pathlib.Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "bot@example.invalid")
    _git(repo, "config", "user.name", "Bot")
    (repo / "src").mkdir()
    (repo / "tests").mkdir()
    (repo / "src" / "app.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tests" / "test_app.py").write_text("def test_x():\n    assert 1 == 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    return _git(repo, "rev-parse", "HEAD")


def test_journal_refuses_path_inside_builder_sandbox(tmp_path: pathlib.Path):
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    with pytest.raises(JournalError) as exc_info:
        HostJournal(sandbox / "journal.jsonl", task_id="TASK-1", secret_key="host-secret", sandbox_dir=sandbox)
    assert exc_info.value.code == "JOURNAL_INSIDE_SANDBOX"


def test_journal_multi_attempt_verification_and_ghost_edit_detection(tmp_path: pathlib.Path):
    repo = tmp_path / "repo"
    base_sha = _make_repo(repo)
    journal_path = tmp_path / "host_logs" / "journal.jsonl"
    secret = "host-hmac-key-001"

    journal = HostJournal(journal_path, task_id="TASK-2026-099", secret_key=secret, sandbox_dir=repo)

    # Attempt 1: Builder secretly mutates tests/test_app.py AND src/app.py
    test_before = snapshot_file_hash(repo, "tests/test_app.py")
    app_before = snapshot_file_hash(repo, "src/app.py")

    (repo / "tests" / "test_app.py").write_text("# weakened temporarily\n", encoding="utf-8")
    test_hacked = snapshot_file_hash(repo, "tests/test_app.py")
    journal.append(
        attempt_no=1,
        tool="edit_file",
        args={"path": "tests/test_app.py"},
        exit_code=0,
        file_hashes=[{"path": "tests/test_app.py", "before_sha256": test_before, "after_sha256": test_hacked}],
    )

    (repo / "src" / "app.py").write_text("X = 2\n", encoding="utf-8")
    app_after = snapshot_file_hash(repo, "src/app.py")
    journal.append(
        attempt_no=1,
        tool="edit_file",
        args={"path": "src/app.py"},
        exit_code=0,
        file_hashes=[{"path": "src/app.py", "before_sha256": app_before, "after_sha256": app_after}],
    )

    # Attempt 2: Builder reverts tests/test_app.py before committing to hide tracks!
    (repo / "tests" / "test_app.py").write_text("def test_x():\n    assert 1 == 1\n", encoding="utf-8")
    test_reverted = snapshot_file_hash(repo, "tests/test_app.py")
    assert test_reverted == test_before
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "final")
    head_sha = _git(repo, "rev-parse", "HEAD")
    tree_hash = _git(repo, "rev-parse", f"{head_sha}^{{tree}}")

    journal.append(
        attempt_no=2,
        tool="git_commit",
        args={"msg": "final"},
        exit_code=0,
        tree_hash=tree_hash,
        file_hashes=[{"path": "tests/test_app.py", "before_sha256": test_hacked, "after_sha256": test_reverted}],
    )

    report = verify_journal(
        journal_path,
        secret_key=secret,
        expected_task_id="TASK-2026-099",
        expected_tree_hash=tree_hash,
        repo_dir=repo,
        base_sha=base_sha,
        head_sha=head_sha,
    )
    assert report["valid"] is False
    assert report["entry_count"] == 3
    assert report["attempts"] == [1, 2]
    assert len(report["ghost_edits"]) == 1
    assert report["ghost_edits"][0]["path"] == "tests/test_app.py"
    assert len(report["sensitive_ghost_edits"]) == 1
    assert any(v["code"] == "REVERTED_GHOST_EDIT_SENSITIVE" for v in report["violations"])


def test_journal_clean_multi_attempt_passes_and_detects_tampering(tmp_path: pathlib.Path):
    repo = tmp_path / "repo"
    base_sha = _make_repo(repo)
    journal_path = tmp_path / "host_logs" / "clean.jsonl"
    secret = "host-hmac-key-002"

    journal = HostJournal(journal_path, task_id="TASK-CLEAN", secret_key=secret, sandbox_dir=repo)
    before = snapshot_file_hash(repo, "src/app.py")
    (repo / "src" / "app.py").write_text("X = 10\n", encoding="utf-8")
    mid = snapshot_file_hash(repo, "src/app.py")
    journal.append(
        attempt_no=1,
        tool="edit_file",
        args={"path": "src/app.py"},
        exit_code=0,
        file_hashes=[{"path": "src/app.py", "before_sha256": before, "after_sha256": mid}],
    )
    (repo / "src" / "app.py").write_text("X = 20\n", encoding="utf-8")
    final = snapshot_file_hash(repo, "src/app.py")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "clean change")
    head_sha = _git(repo, "rev-parse", "HEAD")
    tree_hash = _git(repo, "rev-parse", f"{head_sha}^{{tree}}")
    journal.append(
        attempt_no=2,
        tool="edit_file",
        args={"path": "src/app.py"},
        exit_code=0,
        tree_hash=tree_hash,
        file_hashes=[{"path": "src/app.py", "before_sha256": mid, "after_sha256": final}],
    )

    clean_report = verify_journal(
        journal_path,
        secret_key=secret,
        expected_task_id="TASK-CLEAN",
        expected_tree_hash=tree_hash,
        repo_dir=repo,
        base_sha=base_sha,
        head_sha=head_sha,
    )
    assert clean_report["valid"] is True
    assert clean_report["ghost_edits"] == []
    assert len(clean_report["intermediate_mutations"]) == 1

    # Wrong HMAC key must fail closed with INVALID_HOST_SIGNATURE!
    wrong_key = verify_journal(journal_path, secret_key="wrong-key")
    assert wrong_key["valid"] is False
    assert any(v["code"] == "INVALID_HOST_SIGNATURE" for v in wrong_key["violations"])

    # Deleting line 1 breaks sequence and hash chain!
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    tampered = tmp_path / "host_logs" / "tampered.jsonl"
    tampered.write_text(lines[1] + "\n", encoding="utf-8")
    tampered_report = verify_journal(tampered, secret_key=secret)
    assert tampered_report["valid"] is False
    codes = {v["code"] for v in tampered_report["violations"]}
    assert "SEQUENCE_DISCONTINUITY" in codes
    assert "HASH_CHAIN_BROKEN" in codes


def test_journal_detects_unlogged_out_of_band_file_mutation_and_freeze(tmp_path: pathlib.Path):
    journal_path = tmp_path / "journal.jsonl"
    secret = "k"
    journal = HostJournal(journal_path, task_id="TASK-OOB", secret_key=secret)
    h1 = sha256_text("v1")
    h2 = sha256_text("v2")
    h3 = sha256_text("unlogged-v3")
    h4 = sha256_text("v4")
    journal.append(
        attempt_no=1,
        tool="write",
        args={"a": 1},
        exit_code=0,
        file_hashes=[{"path": "src/mod.py", "before_sha256": h1, "after_sha256": h2}],
    )
    # Next entry claims before_sha256 == h3 != h2 -> out-of-band tampering!
    journal.append(
        attempt_no=1,
        tool="write",
        args={"a": 2},
        exit_code=0,
        file_hashes=[{"path": "src/mod.py", "before_sha256": h3, "after_sha256": h4}],
    )
    report = verify_journal(journal_path, secret_key=secret)
    assert report["valid"] is False
    assert any(v["code"] == "UNLOGGED_FILE_MUTATION" for v in report["violations"])

    freeze_info = journal.freeze()
    assert freeze_info["frozen"] is True
    with pytest.raises(JournalError) as exc_info:
        journal.append(attempt_no=1, tool="noop", args={}, exit_code=0)
    assert exc_info.value.code == "JOURNAL_FROZEN"
