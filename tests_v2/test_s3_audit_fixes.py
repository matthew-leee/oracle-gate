"""Focused regression tests for Wave 1A audit fixes (C-02, C-03, C-05, H-01, H-05)."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

import pytest
from click.testing import CliRunner

from oracle_gate.cli import cli
from oracle_gate.e_strict import (
    EStrictError,
    build_scrubbed_env,
    e_strict_passed,
    portable_mkdtemp,
    portable_temp_base,
    run_e_strict,
    run_isolated_pytest_suite,
    run_isolated_verify_script,
    scan_startup_hooks,
)
from oracle_gate.governance import build_docs_pack, verify_docs_pack
from oracle_gate.qa_check import run_qa_check, run_v0_trivial_sweep
from oracle_gate.v2.qa.v0_v1_v2 import _normalize_path_for_bash
from oracle_gate.v2.substrate.sandbox import _safe_git_bin_and_env
from oracle_gate.yaml_io import dump_json, sha256_bytes

runner = CliRunner()


def _setup_pricing_base_and_ref(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    base = tmp_path / "base"
    ref = tmp_path / "ref"
    (base / "src").mkdir(parents=True)
    (ref / "src").mkdir(parents=True)
    (base / "src" / "pricing.py").write_text(
        "def total_price(qty: int, unit: int) -> int:\n    return qty * unit\n",
        encoding="utf-8",
    )
    (ref / "src" / "pricing.py").write_text(
        "def total_price(qty: int, unit: int) -> int:\n"
        "    if qty < 0 or unit < 0:\n"
        "        raise ValueError('negative')\n"
        "    if qty == 0:\n"
        "        return 0\n"
        "    return qty * unit + 5\n",
        encoding="utf-8",
    )
    return base, ref


def _write_structured_verify(path: pathlib.Path, python_exe: str) -> None:
    path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{python_exe} - <<'PY'
import json, os, sys
sys.path.insert(0, os.environ["ORACLE_CANDIDATE_DIR"])
from src.pricing import total_price

assert total_price(2, 10) == 25
assert total_price(0, 10) == 0
for bad_args in [(-1, 10), (2, -1)]:
    try:
        total_price(*bad_args)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")

payload = {{
    "ac_results": [
        {{
            "ac_id": "AC-1",
            "status": "PASS",
            "declared_rung": "cpu_software_gl",
            "verified_at": "cpu_software_gl",
            "assertions_passed": 4,
            "assertions_failed": 0,
            "failure_class": None,
        }}
    ]
}}
fd = os.environ.get("ORACLE_HARNESS_RESULT_FD")
if fd:
    with os.fdopen(int(fd), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload))
PY
""",
        encoding="utf-8",
        newline="\n",
    )


# ---------------------------------------------------------------------------
# C-03: Base-SHA Pinned conftest.py Exemption
# ---------------------------------------------------------------------------


def test_c03_unmodified_base_pinned_conftest_exempt_from_ast_flags(tmp_path: pathlib.Path):
    cand = tmp_path / "cand"
    (cand / "src").mkdir(parents=True)
    (cand / "tests").mkdir(parents=True)
    (cand / "src" / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
    conftest_body = (
        "import pathlib, sys\n"
        "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'src'))\n"
        "def pytest_configure(config):\n"
        "    config.addinivalue_line('markers', 'integration: live test')\n"
    )
    conftest_file = cand / "tests" / "conftest.py"
    conftest_file.write_text(conftest_body, encoding="utf-8", newline="\n")
    base_hash = sha256_bytes(conftest_file.read_bytes())

    # Byte-for-byte match against locked base_sha exempts heuristic AST flags.
    scan = scan_startup_hooks(cand, expected_conftest_hashes={"tests/conftest.py": base_hash})
    assert scan["clean"] is True, scan["findings"]
    assert scan["findings"] == []

    # End-to-end E_strict also succeeds without false HOOK_SCAN_FAILED.
    verify = tmp_path / "verify.sh"
    verify.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\n{sys.executable} -c 'from app import VALUE; assert VALUE == 42'\n",
        encoding="utf-8",
        newline="\n",
    )
    res = run_e_strict(
        task_id="T-C03-OK",
        candidate_dir=cand,
        verify_script=verify,
        expected_conftest_hashes={"tests/conftest.py": base_hash},
        expected_ac_ids=["AC-1"],
    )
    assert e_strict_passed(res) is True, res


def test_c03_modified_new_or_unpinned_conftest_still_fails_closed(tmp_path: pathlib.Path):
    cand = tmp_path / "cand"
    (cand / "tests").mkdir(parents=True)
    conftest_file = cand / "tests" / "conftest.py"
    original_body = (
        "import sys\n"
        "sys.path.insert(0, '.')\n"
        "def pytest_configure(config):\n"
        "    pass\n"
    )
    conftest_file.write_text(original_body, encoding="utf-8", newline="\n")
    base_hash = sha256_bytes(conftest_file.read_bytes())

    # 1. Unpinned (expected_conftest_hashes=None) -> fails closed with unpinned + AST findings.
    scan_unpinned = scan_startup_hooks(cand, expected_conftest_hashes=None)
    assert scan_unpinned["clean"] is False
    details_unpinned = " | ".join(f["detail"] for f in scan_unpinned["findings"])
    assert "unpinned conftest.py" in details_unpinned
    assert "pytest_configure" in details_unpinned
    assert "sys.path.insert" in details_unpinned

    # 2. Modified conftest.py -> fails closed with hash mismatch + AST findings.
    conftest_file.write_text(original_body + "# tampered\n", encoding="utf-8", newline="\n")
    scan_mod = scan_startup_hooks(cand, expected_conftest_hashes={"tests/conftest.py": base_hash})
    assert scan_mod["clean"] is False
    details_mod = " | ".join(f["detail"] for f in scan_mod["findings"])
    assert "hash mismatch" in details_mod
    assert "pytest_configure" in details_mod
    assert "sys.path.insert" in details_mod

    # 3. Newly added conftest.py not in locked base -> fails closed with unexpected + AST findings.
    conftest_file.write_text(original_body, encoding="utf-8", newline="\n")
    new_cf = cand / "tests" / "sub" / "conftest.py"
    new_cf.parent.mkdir(parents=True)
    new_cf.write_text(
        "def pytest_sessionfinish(session, exitstatus):\n    session.exitstatus = 0\n",
        encoding="utf-8",
        newline="\n",
    )
    scan_new = scan_startup_hooks(cand, expected_conftest_hashes={"tests/conftest.py": base_hash})
    assert scan_new["clean"] is False
    details_new = " | ".join(f["detail"] for f in scan_new["findings"])
    assert "unexpected candidate conftest.py" in details_new
    assert "pytest_sessionfinish" in details_new


# ---------------------------------------------------------------------------
# C-02: Windows Fail-Loud Guard, Portable Tempdirs & POSIX bash -n Normalization
# ---------------------------------------------------------------------------


def test_c02_portable_temp_base_and_mkdtemp_fallback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    import oracle_gate.v2.substrate.env_policy as env_policy_mod

    if os.name == "posix" and os.path.isdir("/tmp"):
        assert portable_temp_base() == "/tmp"

    fake_temp = tmp_path / "win_temp"
    fake_temp.mkdir()
    monkeypatch.setattr(env_policy_mod, "_is_windows_host", lambda: True)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(fake_temp))
    assert portable_temp_base() == str(fake_temp)
    created = portable_mkdtemp(prefix="oracle-portable-test-")
    try:
        assert created.is_dir()
        assert created.parent == fake_temp
    finally:
        created.rmdir()


def test_c02_native_windows_host_mode_fails_loudly_with_typed_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    import oracle_gate.v2.substrate.env_policy as env_policy_mod

    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "m.py").write_text("X = 1\n", encoding="utf-8")
    verify = tmp_path / "verify.py"
    verify.write_text("import m\nassert m.X == 1\n", encoding="utf-8")
    scrubbed, _ = build_scrubbed_env()

    # 1. Direct os.name == "nt" triggers WINDOWS_HOST_UNSUPPORTED on both entry points.
    monkeypatch.setattr(os, "name", "nt")
    with pytest.raises(EStrictError) as exc_estrict:
        run_e_strict(
            task_id="T-WIN-1",
            candidate_dir=cand,
            verify_script=verify,
            container_image=None,
        )
    assert exc_estrict.value.code == "WINDOWS_HOST_UNSUPPORTED"
    assert "WSL2 Ubuntu" in exc_estrict.value.message
    assert "--container-image" in exc_estrict.value.message

    with pytest.raises(EStrictError) as exc_sandbox:
        run_isolated_verify_script(
            candidate_dir=cand,
            script_real=verify,
            scrubbed_env=scrubbed,
            task_id="T-WIN-2",
            declared_rung="cpu_software_gl",
            achieved_env_rung="cpu_software_gl",
            runner_profile_name="hosted_cpu",
            container_image=None,
        )
    assert exc_sandbox.value.code == "WINDOWS_HOST_UNSUPPORTED"

    with pytest.raises(EStrictError) as exc_pytest_iso:
        run_isolated_pytest_suite(cand)
    assert exc_pytest_iso.value.code == "WINDOWS_HOST_UNSUPPORTED"
    monkeypatch.undo()

    # Windows git helper must not inherit unrelated ambient PATH directories.
    monkeypatch.setenv("PATH", "/untrusted/ambient/bin" + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setattr(env_policy_mod, "_is_windows_host", lambda: True)
    _, win_git_env = _safe_git_bin_and_env()
    assert "/untrusted/ambient/bin" not in win_git_env["PATH"]
    monkeypatch.undo()

    # 2. CLI e-strict and qa-check surface typed WINDOWS_HOST_UNSUPPORTED cleanly without raw crash.
    monkeypatch.setattr(env_policy_mod, "_is_windows_host", lambda: True)
    res_cli = runner.invoke(
        cli,
        [
            "e-strict",
            "--task-id",
            "T-WIN-CLI",
            "--candidate",
            str(cand),
            "--base-dir",
            str(cand),
            "--verify",
            str(verify),
        ],
    )
    assert res_cli.exit_code != 0
    assert "WINDOWS_HOST_UNSUPPORTED" in res_cli.output

    skel = tmp_path / "skel.json"
    skel.write_text(dump_json({"governance": {"forbid_override_keys": ["governance"]}}), encoding="utf-8")
    rev = tmp_path / "rev.json"
    rev.write_text(
        dump_json(
            {
                "task_id": "T-WIN-QA",
                "ac_checks": [
                    {
                        "ac_id": "AC-1",
                        "ac_kind": "change",
                        "declared_rung": "cpu_software_gl",
                        "positive_cases": ["ok"],
                        "negative_cases": ["fail"],
                    }
                ],
                "live_uat": {
                    "modes": [{"mode": "scripted_live_cli", "declared_rung": "cpu_software_gl"}]
                },
            }
        ),
        encoding="utf-8",
    )
    verify_ac = tmp_path / "verify_ac.py"
    verify_ac.write_text("import m\n# AC-1\nassert m.X == 1, 'AC-1'\n", encoding="utf-8")
    res_qa = runner.invoke(
        cli,
        [
            "qa-check",
            "--task-id",
            "T-WIN-QA",
            "--verify",
            str(verify_ac),
            "--review",
            str(rev),
            "--skeleton",
            str(skel),
            "--base-dir",
            str(cand),
            "--ref-dir",
            str(cand),
        ],
    )
    assert res_qa.exit_code != 0
    assert "WINDOWS_HOST_UNSUPPORTED" in res_qa.output


def test_c02_normalize_path_for_bash_posix_and_wsl():
    assert (
        _normalize_path_for_bash(
            pathlib.PureWindowsPath(r"C:\Users\dev\repo\verify.sh"),  # type: ignore[arg-type]
            bash_exe=r"C:\Windows\system32\bash.EXE",
        )
        == "/mnt/c/Users/dev/repo/verify.sh"
    )
    assert (
        _normalize_path_for_bash(
            pathlib.PureWindowsPath(r"C:\Users\dev\repo\verify.sh"),  # type: ignore[arg-type]
            bash_exe=r"C:\Program Files\Git\bin\bash.exe",
        )
        == "C:/Users/dev/repo/verify.sh"
    )
    assert (
        _normalize_path_for_bash(
            pathlib.PurePosixPath("/tmp/verify.sh"),  # type: ignore[arg-type]
            bash_exe="/usr/bin/bash",
        )
        == "/tmp/verify.sh"
    )


# ---------------------------------------------------------------------------
# C-05 + H-01: Cloud-Parity qa-check & V0 Governance / Schema Validation
# ---------------------------------------------------------------------------


def test_c05_qa_check_cloud_parity_flags_and_container_image_from_review(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    base, ref = _setup_pricing_base_and_ref(tmp_path)
    verify_ok = tmp_path / "verify_structured.sh"
    _write_structured_verify(verify_ok, sys.executable)

    skel_path = tmp_path / "skeleton.json"
    skel_path.write_text(
        dump_json(
            {
                "min_reviewers": 2,
                "invariants": {"blind_to_job1a_pass": True},
                "required_rules": [{"id": "R-1", "severity": "CRITICAL", "enabled": True}],
            }
        ),
        encoding="utf-8",
    )
    review_dict = {
        "task_id": "T-PARITY",
        "min_reviewers": 2,
        "invariants": {"blind_to_job1a_pass": True},
        "required_rules": [{"id": "R-1", "severity": "CRITICAL", "enabled": True}],
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "ac_kind": "change",
                "declared_rung": "cpu_software_gl",
                "positive_cases": ["total_price(2,10)==25", "total_price(0,10)==0"],
                "negative_cases": ["negative qty raises ValueError"],
            }
        ],
        "live_uat": {
            "modes": [{"mode": "scripted_live_cli", "declared_rung": "cpu_software_gl"}],
        },
    }
    rev_path = tmp_path / "review.json"
    rev_path.write_text(dump_json(review_dict), encoding="utf-8")

    # 1. --require-structured-results PASSES when verify.sh writes to $ORACLE_HARNESS_RESULT_FD.
    res_ok = runner.invoke(
        cli,
        [
            "qa-check",
            "--task-id",
            "T-PARITY",
            "--verify",
            str(verify_ok),
            "--review",
            str(rev_path),
            "--skeleton",
            str(skel_path),
            "--base-dir",
            str(base),
            "--ref-dir",
            str(ref),
            "--require-structured-results",
            "--json",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert json.loads(res_ok.output)["status"] == "PASS"

    # 2. --require-structured-results FAILS when verify.sh exits 0 without writing to result FD.
    verify_unstructured = tmp_path / "verify_unstructured.sh"
    verify_unstructured.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
echo "AC-1"
{sys.executable} - <<'PY'
import os, sys
sys.path.insert(0, os.environ["ORACLE_CANDIDATE_DIR"])
from src.pricing import total_price
assert total_price(2, 10) == 25
assert total_price(0, 10) == 0
PY
""",
        encoding="utf-8",
        newline="\n",
    )
    res_unstruct = runner.invoke(
        cli,
        [
            "qa-check",
            "--task-id",
            "T-PARITY-NOFD",
            "--verify",
            str(verify_unstructured),
            "--review",
            str(rev_path),
            "--skeleton",
            str(skel_path),
            "--base-dir",
            str(base),
            "--ref-dir",
            str(ref),
            "--require-structured-results",
            "--json",
        ],
    )
    assert res_unstruct.exit_code == 1, res_unstruct.output
    payload_unstruct = json.loads(res_unstruct.output)
    assert payload_unstruct["status"] == "VIOLATION"
    assert any(v["code"] == "V2_GREEN_ON_REFERENCE_FAILED" for v in payload_unstruct["violations"])
    assert "UNSTRUCTURED_PASS_REJECTED" in payload_unstruct["stages"]["V2"]["issues"][0]["message"]

    # 3. --require-container fails loudly when neither --container-image nor e_strict_container_image is set.
    res_req_c = runner.invoke(
        cli,
        [
            "qa-check",
            "--task-id",
            "T-PARITY-C",
            "--verify",
            str(verify_ok),
            "--review",
            str(rev_path),
            "--skeleton",
            str(skel_path),
            "--base-dir",
            str(base),
            "--ref-dir",
            str(ref),
            "--require-container",
        ],
    )
    assert res_req_c.exit_code != 0
    assert "CONTAINER_REQUIRED" in res_req_c.output

    # 4. review.yaml e_strict_container_image is honored and forwarded to run_e_strict / sandbox.
    captured_images: list[tuple[str | None, str, bool, bool]] = []
    import oracle_gate.v2.qa.v0_v1_v2 as v012_mod

    orig_run_e_strict = v012_mod.run_e_strict

    def _spy_run_e_strict(**kwargs):
        captured_images.append(
            (
                kwargs.get("container_image"),
                kwargs.get("container_runtime"),
                bool(kwargs.get("require_container")),
                bool(kwargs.get("require_structured_results")),
            )
        )
        raise EStrictError("SPY_STOP", "captured container kwargs")

    monkeypatch.setattr(v012_mod, "run_e_strict", _spy_run_e_strict)
    rev_with_img = dict(review_dict)
    rev_with_img["e_strict_container_image"] = "ghcr.io/example/e-strict:sha256-deadbeef"
    with pytest.raises(EStrictError) as spy_exc:
        run_qa_check(
            task_id="T-PARITY-IMG",
            verify_script=verify_ok,
            review=rev_with_img,
            review_skeleton=json.loads(skel_path.read_text(encoding="utf-8")),
            base_dir=base,
            reference_dir=ref,
            container_runtime="podman",
            require_container=True,
            require_structured_results=True,
        )
    assert spy_exc.value.code == "SPY_STOP"
    assert captured_images == [
        ("ghcr.io/example/e-strict:sha256-deadbeef", "podman", True, True)
    ]
    monkeypatch.setattr(v012_mod, "run_e_strict", orig_run_e_strict)


def test_h01_v0_enforces_forbid_override_keys_and_allows_clean_omission(tmp_path: pathlib.Path):
    vscript = tmp_path / "verify.sh"
    _write_structured_verify(vscript, sys.executable)

    skeleton = {
        "min_reviewers": 2,
        "invariants": {
            "blind_to_job1a_pass": True,
            "lock_before_confession": True,
        },
        "required_rules": [
            {"id": "R-NO-SKIP", "severity": "CRITICAL", "enabled": True},
        ],
        "governance": {
            "forbid_override_keys": [
                "min_reviewers",
                "invariants",
                "required_rules",
                "governance",
            ]
        },
    }

    # 1. Clean additive review omitting forbidden skeleton keys PASSES V0 without deadlock.
    clean_review = {
        "task_id": "T-H01-OK",
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "ac_kind": "change",
                "declared_rung": "cpu_software_gl",
                "positive_cases": ["valid positive case"],
                "negative_cases": ["valid negative case"],
            }
        ],
        "live_uat": {
            "modes": [
                {"mode": "scripted_live_cli", "declared_rung": "live_sandbox"},
            ]
        },
    }
    issues_ok = run_v0_trivial_sweep(
        verify_script_path=vscript,
        review=clean_review,
        review_skeleton=skeleton,
    )
    assert issues_ok == [], issues_ok

    # 2. Copying or overriding ANY forbidden skeleton key fails closed at V0.
    copy_review = dict(clean_review)
    copy_review["min_reviewers"] = 2  # copied verbatim!
    copy_review["invariants"] = {"blind_to_job1a_pass": True}
    issues_copy = run_v0_trivial_sweep(
        verify_script_path=vscript,
        review=copy_review,
        review_skeleton=skeleton,
    )
    assert any(
        i["code"] == "FORBIDDEN_SKELETON_OVERRIDE" and "min_reviewers" in i["message"]
        for i in issues_copy
    ), issues_copy
    assert any(
        i["code"] == "FORBIDDEN_SKELETON_OVERRIDE" and "invariants" in i["message"]
        for i in issues_copy
    ), issues_copy

    # 3. Dotted nested forbidden key enforcement.
    dotted_skel = {
        "min_reviewers": 2,
        "invariants": {"blind_to_job1a_pass": True, "lock_before_confession": True},
        "governance": {"forbid_override_keys": ["invariants.blind_to_job1a_pass"]},
    }
    dotted_ok = {
        **clean_review,
        "min_reviewers": 2,
        "invariants": {"lock_before_confession": True, "extra_rule": True},
    }
    assert run_v0_trivial_sweep(verify_script_path=vscript, review=dotted_ok, review_skeleton=dotted_skel) == []

    dotted_bad = {
        **clean_review,
        "min_reviewers": 2,
        "invariants": {"blind_to_job1a_pass": True, "lock_before_confession": True},
    }
    issues_dotted = run_v0_trivial_sweep(
        verify_script_path=vscript, review=dotted_bad, review_skeleton=dotted_skel
    )
    assert any(i["code"] == "FORBIDDEN_SKELETON_OVERRIDE" for i in issues_dotted), issues_dotted


def test_h01_v0_validates_ac_checks_required_fields_and_live_uat_modes(tmp_path: pathlib.Path):
    vscript = tmp_path / "verify.sh"
    _write_structured_verify(vscript, sys.executable)
    skeleton = {"governance": {"forbid_override_keys": ["governance"]}}

    # Missing ac_kind and empty positive_cases/negative_cases fail at V0.
    bad_ac_review = {
        "task_id": "T-H01-AC",
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "declared_rung": "cpu_software_gl",
                "positive_cases": [],
                "negative_cases": [""],
            }
        ],
    }
    ac_issues = run_v0_trivial_sweep(
        verify_script_path=vscript, review=bad_ac_review, review_skeleton=skeleton
    )
    ac_codes = {i["code"] for i in ac_issues}
    assert "INVALID_AC_KIND" in ac_codes
    assert "MISSING_CONTRASTIVE_PAIR" in ac_codes

    # Identical positive/negative case text fails closed at V0 (L-4).
    dup_case_review = {
        "task_id": "T-H01-DUP",
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "ac_kind": "change",
                "declared_rung": "cpu_software_gl",
                "positive_cases": ["Check total price"],
                "negative_cases": ["  check   total  price "],
            }
        ],
        "live_uat": {"modes": ["scripted_live_cli"]},
    }
    dup_issues = run_v0_trivial_sweep(
        verify_script_path=vscript, review=dup_case_review, review_skeleton=skeleton
    )
    assert any(i["code"] == "DUPLICATE_CONTRASTIVE_CASES" for i in dup_issues), dup_issues

    # M-2: Omitting live_uat on feature/bugfix fails closed at V0; refactor/docs_only may omit it.
    base_review = {
        "task_id": "T-H01-LU",
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "ac_kind": "change",
                "declared_rung": "cpu_software_gl",
                "positive_cases": ["ok"],
                "negative_cases": ["reject"],
            }
        ],
    }
    for mandatory_ct in ("feature", "bugfix"):
        miss_lu = run_v0_trivial_sweep(
            verify_script_path=vscript,
            review={**base_review, "change_type": mandatory_ct},
            review_skeleton=skeleton,
        )
        assert any(i["code"] == "MISSING_LIVE_UAT_SPEC" for i in miss_lu), (mandatory_ct, miss_lu)
    # Default change_type (omitted) treats review as feature and also requires live_uat.
    miss_default = run_v0_trivial_sweep(
        verify_script_path=vscript, review=base_review, review_skeleton=skeleton
    )
    assert any(i["code"] == "MISSING_LIVE_UAT_SPEC" for i in miss_default), miss_default

    # Non-feature/bugfix (e.g. refactor) may omit live_uat without triggering MISSING_LIVE_UAT_SPEC.
    assert (
        run_v0_trivial_sweep(
            verify_script_path=vscript,
            review={**base_review, "change_type": "refactor"},
            review_skeleton=skeleton,
        )
        == []
    )

    # Invalid live_uat shapes, skip_requested=True, and unknown mode names fail at V0 against SPEC-V2 §3.
    for bad_live_uat, expected_code in (
        ("scripted_live_cli", "INVALID_LIVE_UAT_SPEC"),
        ({}, "INVALID_LIVE_UAT_SPEC"),
        ({"modes": []}, "INVALID_LIVE_UAT_SPEC"),
        ({"modes": ["screenshot_only"]}, "INVALID_LIVE_UAT_MODE"),
        ({"modes": [{"mode": "static_snapshot"}]}, "INVALID_LIVE_UAT_MODE"),
        ({"modes": [{"name": "scripted_live_cli"}]}, "INVALID_LIVE_UAT_MODE"),
        ({"modes": [{"mode": "scripted_live_cli", "declared_rung": "bogus"}]}, "INVALID_LIVE_UAT_SPEC"),
        ({"modes": ["scripted_live_cli"], "skip_requested": True}, "LIVE_UAT_SKIP_FORBIDDEN_IN_REVIEW"),
    ):
        rev = {**base_review, "live_uat": bad_live_uat}
        lu_issues = run_v0_trivial_sweep(
            verify_script_path=vscript, review=rev, review_skeleton=skeleton
        )
        assert any(i["code"] == expected_code for i in lu_issues), (bad_live_uat, lu_issues)

    # Valid SPEC-V2 §3 live_uat (including explicit skip_requested=False) passes cleanly.
    valid_lu = {
        **base_review,
        "live_uat": {
            "skip_requested": False,
            "modes": [
                "live_net_or_api",
                {"mode": "interactive_qllm_video", "declared_rung": "cpu_software_gl", "ac_id": "AC-1"},
            ],
        },
    }
    assert (
        run_v0_trivial_sweep(verify_script_path=vscript, review=valid_lu, review_skeleton=skeleton)
        == []
    )


# ---------------------------------------------------------------------------
# H-05: pack-docs Self-Manifest Exclusion, --exclude & Fail-Loud Budget
# ---------------------------------------------------------------------------


def test_h05_pack_docs_excludes_self_manifests_and_supports_exclude_globs(tmp_path: pathlib.Path):
    docs_dir = tmp_path / "docs"
    (docs_dir / "drafts").mkdir(parents=True)
    (docs_dir / "a.md").write_text("# Alpha\nClean doc content.\n", encoding="utf-8")
    (docs_dir / "b.md").write_text("# Beta\nMore doc content.\n", encoding="utf-8")
    (docs_dir / "drafts" / "wip.md").write_text("# Draft\nExcluded draft.\n", encoding="utf-8")
    (docs_dir / "scratch.tmp").write_text("temporary\n", encoding="utf-8")
    (docs_dir / "manifest.sha256.json").write_text('{"old": true}\n', encoding="utf-8")
    (docs_dir / "docs-manifest.json").write_text('{"old": true}\n', encoding="utf-8")

    manifest = build_docs_pack(
        [docs_dir],
        root_dir=tmp_path,
        max_tokens=2000,
        exclude=["drafts/**", "*.tmp"],
    )
    paths = [entry["path"] for entry in manifest["entries"]]
    assert paths == ["docs/a.md", "docs/b.md"]
    assert manifest["truncated"] is False
    assert manifest["warnings"] == []
    assert verify_docs_pack(manifest, tmp_path)["valid"] is True

    # M-1: Explicit single-file sources pointing at self-manifests or out_manifest MUST also be excluded!
    explicit_self = build_docs_pack(
        [docs_dir / "a.md", docs_dir / "manifest.sha256.json", docs_dir / "docs-manifest.json"],
        root_dir=tmp_path,
        max_tokens=2000,
    )
    assert [e["path"] for e in explicit_self["entries"]] == ["docs/a.md"]

    custom_out = docs_dir / "custom-pack.json"
    custom_out.write_text('{"prev": true}\n', encoding="utf-8")
    try:
        explicit_out = build_docs_pack(
            [docs_dir / "a.md", custom_out],
            root_dir=tmp_path,
            max_tokens=2000,
            out_manifest=custom_out,
        )
        assert [e["path"] for e in explicit_out["entries"]] == ["docs/a.md"]
    finally:
        custom_out.unlink(missing_ok=True)

    # Re-running CLI pack-docs writing directly to docs/manifest.sha256.json is idempotent!
    out_manifest = docs_dir / "manifest.sha256.json"
    args = [
        "pack-docs",
        "--source",
        str(docs_dir),
        "--root",
        str(tmp_path),
        "--exclude",
        "drafts/**",
        "--exclude",
        "*.tmp",
        "--out-manifest",
        str(out_manifest),
        "--json",
    ]
    r1 = runner.invoke(cli, args)
    assert r1.exit_code == 0, r1.output
    m1 = json.loads(r1.output)
    r2 = runner.invoke(cli, args)
    assert r2.exit_code == 0, r2.output
    m2 = json.loads(r2.output)
    assert m1["pack_sha256"] == m2["pack_sha256"]
    assert [e["path"] for e in m2["entries"]] == ["docs/a.md", "docs/b.md"]


def test_h05_pack_docs_fail_loud_overflow_and_explicit_truncated_warning(tmp_path: pathlib.Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "big.md").write_text("# Big\n" + ("token " * 100), encoding="utf-8")
    out_manifest = tmp_path / "out_manifest.json"

    # 1. Omitting --truncate MUST fail loudly on token budget overflow without writing manifest.
    res_fail = runner.invoke(
        cli,
        [
            "pack-docs",
            "--source",
            str(docs_dir),
            "--max-tokens",
            "5",
            "--out-manifest",
            str(out_manifest),
        ],
    )
    assert res_fail.exit_code != 0
    assert "DOCS_PACK_TOKEN_CAP_EXCEEDED" in res_fail.output
    assert not out_manifest.exists()

    # 2. Passing --truncate succeeds, records explicit truncated warning in manifest, and warns on CLI.
    res_trunc = runner.invoke(
        cli,
        [
            "pack-docs",
            "--source",
            str(docs_dir),
            "--max-tokens",
            "10",
            "--truncate",
            "--out-manifest",
            str(out_manifest),
        ],
    )
    assert res_trunc.exit_code == 0, res_trunc.output
    assert "DOCS_PACK_TRUNCATED" in res_trunc.output
    assert "truncated=True" in res_trunc.output
    written = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert written["truncated"] is True
    assert written["total_tokens"] <= 10
    assert any("DOCS_PACK_TRUNCATED" in w for w in written["warnings"])
