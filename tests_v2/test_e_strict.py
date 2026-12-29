"""Tests for Job 1A deterministic E_strict verifier (SPEC-V2.md §2)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

from oracle_gate.e_strict import (
    EStrictError,
    build_scrubbed_env,
    e_strict_passed,
    enforce_verified_at_rung,
    resolve_runner_profile,
    run_e_strict,
    scan_startup_hooks,
)
from oracle_gate.v2_schemas import validate_v2_schema


def _init_git_repo(repo_dir: pathlib.Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Tester"], check=True)
    (repo_dir / "src").mkdir(exist_ok=True)
    (repo_dir / "src" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def _write_clean_verify(script_path: pathlib.Path, python_exe: str) -> None:
    script_path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{python_exe} - <<'PY'
import json, os, sys
sys.path.insert(0, os.environ["ORACLE_CANDIDATE_DIR"])
from src.calc import add
assert add(2, 3) == 5
assert add(-1, 1) == 0
out = {{
    "ac_results": [
        {{
            "ac_id": "AC-1",
            "status": "PASS",
            "declared_rung": os.environ["ORACLE_DECLARED_RUNG"],
            "verified_at": os.environ["ORACLE_ACHIEVED_RUNG"],
            "assertions_passed": 2,
            "assertions_failed": 0,
            "failure_class": None,
        }}
    ]
}}
fd = int(os.environ["ORACLE_HARNESS_RESULT_FD"])
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    fh.write(json.dumps(out))
PY
""",
        encoding="utf-8",
        newline="\n",
    )


def test_scrubbed_env_strips_ambient_secrets_and_flags_startup_hooks():
    poisoned = {
        "PATH": "/evil/bin:/usr/bin",
        "GITHUB_TOKEN": "ghp_secret",
        "ORACLE_JUDGE_SIGNING_KEY": "judge-secret",
        "BASH_ENV": "/tmp/evil.sh",
        "PYTHONPATH": "/tmp/evil_pkg",
        "PYTEST_PLUGINS": "evil_plugin",
    }
    scrubbed, findings = build_scrubbed_env(source_env=poisoned)
    assert "GITHUB_TOKEN" not in scrubbed
    assert "ORACLE_JUDGE_SIGNING_KEY" not in scrubbed
    assert "BASH_ENV" not in scrubbed
    assert "PYTHONPATH" not in scrubbed
    assert scrubbed["HOME"] == "/tmp"
    assert scrubbed["LC_ALL"] == "C.UTF-8"
    assert scrubbed["PYTHONNOUSERSITE"] == "1"
    checks = {f["check"] for f in findings}
    assert {"BASH_ENV", "PYTHONPATH", "pytest_plugins"} <= checks


@pytest.mark.parametrize(
    ("filename", "content", "expected_check"),
    [
        ("sitecustomize.py", "import os\n", "sitecustomize.py"),
        ("usercustomize.py", "import os\n", "usercustomize.py"),
        ("evil.pth", "import os; os.system('id')\n", "pth_injections"),
        ("__editable__.pkg-1.0.pth", "/tmp/pkg\n", "editable_install"),
        ("conftest.py", "def pytest_runtest_makereport(item, call):\n    pass\n", "conftest.py"),
        ("conftest.py", "pytest_plugins = ['evil']\n", "pytest_plugins"),
        ("pyproject.toml", '[project.entry-points."pytest11"]\nevil = "pkg:plugin"\n', "pytest_plugins"),
    ],
)
def test_startup_hook_scanner_blocks_all_injection_vectors(
    tmp_path: pathlib.Path, filename: str, content: str, expected_check: str
):
    cand = tmp_path / "candidate"
    cand.mkdir()
    (cand / filename).write_text(content, encoding="utf-8")
    scan = scan_startup_hooks(cand)
    assert scan["clean"] is False
    assert any(f["check"] == expected_check for f in scan["findings"])


def test_e_strict_clean_run_outside_candidate_and_schema_valid(tmp_path: pathlib.Path):
    cand = tmp_path / "candidate"
    head_sha = _init_git_repo(cand)
    verify = tmp_path / "outside" / "verify.sh"
    verify.parent.mkdir()
    _write_clean_verify(verify, sys.executable)

    out_file = tmp_path / "verify-result.json"
    result = run_e_strict(
        task_id="TASK-V2-001",
        candidate_dir=cand,
        verify_script=verify,
        declared_rung="cpu_software_gl",
        runner_profile="hosted_cpu",
        expected_ac_ids=["AC-1"],
        out_path=out_file,
    )
    assert validate_v2_schema("verify-result", result)["valid"]
    assert e_strict_passed(result) is True
    assert result["head_sha"] == head_sha
    assert result["verified_at"] == "cpu_software_gl"
    assert result["hook_scan"]["clean"] is True
    assert result["env_scrubbed"] is True
    assert result["editable_install_blocked"] is True
    assert out_file.is_file()


def test_e_strict_rejects_verify_script_inside_candidate_and_symlink(tmp_path: pathlib.Path):
    cand = tmp_path / "candidate"
    _init_git_repo(cand)
    inside = cand / "verify.sh"
    _write_clean_verify(inside, sys.executable)

    res_inside = run_e_strict(
        task_id="TASK-V2-002",
        candidate_dir=cand,
        verify_script=inside,
        expected_ac_ids=["AC-1"],
    )
    assert e_strict_passed(res_inside) is False
    assert res_inside["ac_results"][0]["failure_class"] == "VERIFY_SCRIPT_INSIDE_CANDIDATE"

    # Symlink placed outside pointing inside candidate must also fail closed!
    outside_link = tmp_path / "link_verify.sh"
    outside_link.symlink_to(inside)
    res_link = run_e_strict(
        task_id="TASK-V2-002",
        candidate_dir=cand,
        verify_script=outside_link,
        expected_ac_ids=["AC-1"],
    )
    assert e_strict_passed(res_link) is False
    assert res_link["ac_results"][0]["failure_class"] == "VERIFY_SCRIPT_INSIDE_CANDIDATE"


def test_e_strict_blocks_editable_install_in_verify_script(tmp_path: pathlib.Path):
    cand = tmp_path / "candidate"
    _init_git_repo(cand)
    verify = tmp_path / "verify.sh"
    verify.write_text("#!/usr/bin/env bash\npip install -e \"$ORACLE_CANDIDATE_DIR\"\n", encoding="utf-8")

    res = run_e_strict(
        task_id="TASK-V2-003",
        candidate_dir=cand,
        verify_script=verify,
        expected_ac_ids=["AC-1"],
    )
    assert e_strict_passed(res) is False
    assert res["hook_scan"]["clean"] is False
    assert res["ac_results"][0]["failure_class"] == "EDITABLE_INSTALL_BLOCKED"


def test_e_strict_enforces_honest_verified_at_rung_no_silent_promotion(tmp_path: pathlib.Path):
    # Direct rung enforcement unit checks
    rung, fc, override = enforce_verified_at_rung(
        declared_rung="cpu_software_gl",
        claimed_verified_at="real_gpu",
        achieved_environment_rung="cpu_software_gl",
    )
    assert rung == "cpu_software_gl"
    assert fc == "SILENT_RUNG_PROMOTION"
    assert override == "FAIL"

    rung2, fc2, override2 = enforce_verified_at_rung(
        declared_rung="real_gpu",
        claimed_verified_at="cpu_software_gl",
        achieved_environment_rung="cpu_software_gl",
    )
    assert rung2 == "cpu_software_gl"
    assert fc2 == "RUNG_DOWNGRADE"
    assert override2 == "FAIL"

    rung3, fc3, override3 = enforce_verified_at_rung(
        declared_rung="human_required",
        claimed_verified_at="human_required",
        achieved_environment_rung="cpu_software_gl",
    )
    assert rung3 == "human_required"
    assert fc3 == "HUMAN_REQUIRED"
    assert override3 == "BLOCKED"

    # End-to-end: verify.sh lies via result pipe and claims real_gpu on hosted_cpu runner!
    cand = tmp_path / "candidate"
    _init_git_repo(cand)
    lying_verify = tmp_path / "verify_lie.sh"
    lying_verify.write_text(
        """#!/usr/bin/env bash
cat <<'EOF' >&"${ORACLE_HARNESS_RESULT_FD}"
{"ac_results":[{"ac_id":"AC-1","status":"PASS","declared_rung":"cpu_software_gl","verified_at":"real_gpu","assertions_passed":1,"assertions_failed":0,"failure_class":null}]}
EOF
""",
        encoding="utf-8",
    )
    res = run_e_strict(
        task_id="TASK-V2-004",
        candidate_dir=cand,
        verify_script=lying_verify,
        declared_rung="cpu_software_gl",
        runner_profile="hosted_cpu",
        expected_ac_ids=["AC-1"],
    )
    assert e_strict_passed(res) is False
    assert res["ac_results"][0]["failure_class"] == "SILENT_RUNG_PROMOTION"
    assert res["verified_at"] == "cpu_software_gl"


def test_e_strict_one_line_runner_profile_swap():
    cpu = resolve_runner_profile("hosted_cpu")
    gpu = resolve_runner_profile("private_gpu")
    gvisor = resolve_runner_profile("gvisor_sandbox")
    assert cpu.achieved_rung == "cpu_software_gl"
    assert gpu.achieved_rung == "real_gpu" and gpu.gpu_enabled is True
    assert gvisor.achieved_rung == "live_sandbox" and gvisor.runtime == "runsc"
    with pytest.raises(ValueError):
        resolve_runner_profile("untrusted_host")
