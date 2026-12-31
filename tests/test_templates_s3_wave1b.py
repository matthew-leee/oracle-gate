"""Unit tests for Wave 1B public templates (C-01 dispatch-oracle.yml, C-08 & H-06 templates)."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
DISPATCH_YML = ROOT / "templates" / "dispatch-oracle.yml"
DETERRENCE_MD = ROOT / "templates" / "builder-deterrence.md"
AGENTS_TPL = ROOT / "templates" / "AGENTS.template.md"


def _load_dispatch() -> tuple[str, dict]:
    raw = DISPATCH_YML.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return raw, parsed


def _run_resolve_script(script: str, env_overrides: dict[str, str], tmp_path: pathlib.Path) -> tuple[int, dict[str, str], str]:
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash not available")
    out_file = tmp_path / "github_output.txt"
    out_file.write_text("", encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path),
        "GITHUB_OUTPUT": str(out_file),
        **env_overrides,
    }
    proc = subprocess.run(
        [bash, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    outputs: dict[str, str] = {}
    for line in out_file.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            outputs[k] = v
    return proc.returncode, outputs, proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# C-01: dispatch-oracle.yml YAML Validity, Zero Shell Injection, Allowlist & BranchMap
# ---------------------------------------------------------------------------


def test_c01_dispatch_oracle_yaml_validity_and_zero_shell_injection():
    raw, doc = _load_dispatch()

    # GitHub Free & security invariants: zero environment:, zero actions/checkout, zero workflow-level secrets.
    assert "pull_request.title" not in raw
    assert "pull_request.body" not in raw
    top_env = doc.get("env") or {}
    assert "secrets." not in str(top_env)

    jobs = doc.get("jobs") or {}
    assert "ring_oracle_doorbell" in jobs
    job = jobs["ring_oracle_doorbell"]
    assert "environment" not in job
    steps = job.get("steps") or []
    assert len(steps) >= 2
    for idx, step in enumerate(steps):
        uses_val = str(step.get("uses") or "")
        assert "checkout" not in uses_val.lower(), f"step[{idx}] must NEVER check out untrusted PR code"

    # ZERO ${{ ... }} interpolation inside ANY `run:` shell block!
    for idx, step in enumerate(steps):
        run_block = step.get("run") or ""
        assert "${{" not in run_block, f"step[{idx}] run: contains unsafe GHA expression interpolation"

    resolve_step = steps[0]
    dispatch_step = steps[-1]
    resolve_env = resolve_step.get("env") or {}
    dispatch_env = dispatch_step.get("env") or {}

    # Author allowlist + head_ref + head_owner MUST be passed strictly through env:
    assert resolve_env.get("EVT_PR_AUTHOR") == "${{ github.event.pull_request.user.login }}"
    assert resolve_env.get("REPO_OWNER") == "${{ github.repository_owner }}"
    assert resolve_env.get("ALLOWED_PR_AUTHORS") == "${{ vars.ALLOWED_PR_AUTHORS }}"
    assert resolve_env.get("BOT_USER") == "${{ vars.BOT_USER }}"
    assert resolve_env.get("EVT_HEAD_REF") == "${{ github.event.pull_request.head.ref }}"
    assert resolve_env.get("EVT_HEAD_OWNER") in {
        "${{ github.event.pull_request.head.repo.owner.login }}",
        "${{ github.event.pull_request.head.user.login }}",
    }

    # Final doorbell step must gate on should_dispatch == 'true' and forward head_ref & head_owner.
    assert "should_dispatch" in str(dispatch_step.get("if") or "")
    assert dispatch_env.get("HEAD_REF") == "${{ steps.resolve.outputs.head_ref }}"
    assert dispatch_env.get("HEAD_OWNER") == "${{ steps.resolve.outputs.head_owner }}"
    dispatch_run = dispatch_step.get("run") or ""
    assert 'inputs[head_ref]=${HEAD_REF}' in dispatch_run
    assert 'inputs[head_owner]=${HEAD_OWNER}' in dispatch_run
    assert "tasks/branch-bindings.json" in raw

    # bash -n syntax check on every run: block
    bash = shutil.which("bash")
    if bash:
        for idx, step in enumerate(steps):
            run_block = step.get("run") or ""
            if run_block.strip():
                chk = subprocess.run(
                    [bash, "-n"],
                    input=run_block,
                    text=True,
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                assert chk.returncode == 0, f"step[{idx}] bash -n failed: {chk.stderr}"


def test_c01_dispatch_oracle_resolve_author_allowlist_and_branch_validation(tmp_path: pathlib.Path):
    _, doc = _load_dispatch()
    resolve_script = doc["jobs"]["ring_oracle_doorbell"]["steps"][0]["run"]

    base_env = {
        "EVENT_NAME": "pull_request_target",
        "TARGET_REPO": "acme-org/sample-app",
        "REPO_OWNER": "acme-owner",
        "EVT_PR_NUMBER": "42",
        "EVT_BASE_SHA": "a" * 40,
        "EVT_HEAD_SHA": "b" * 40,
        "EVT_HEAD_REF": "feat/task-101_v2.0",
        "EVT_HEAD_OWNER": "acme-bot",
        "EVT_PR_AUTHOR": "acme-owner",
        "ALLOWED_PR_AUTHORS": "",
        "BOT_USER": "acme-bot",
        "IN_PR_NUMBER": "",
        "IN_TASK_ID": "",
        "IN_CHANGE_TYPE": "",
        "IN_RUNNER_PROFILE": "",
        "IN_OWNER_WAIVER_PATH": "",
    }

    # 1. Default allowlist allows repository owner.
    rc, out, log = _run_resolve_script(resolve_script, base_env, tmp_path)
    assert rc == 0, log
    assert out["should_dispatch"] == "true"
    assert out["head_ref"] == "feat/task-101_v2.0"
    assert out["head_owner"] == "acme-bot"

    # 2. Default allowlist allows BOT_USER.
    rc_bot, out_bot, log_bot = _run_resolve_script(
        resolve_script, {**base_env, "EVT_PR_AUTHOR": "acme-bot"}, tmp_path
    )
    assert rc_bot == 0, log_bot
    assert out_bot["should_dispatch"] == "true"

    # 3. Random third-party PR author on public repo is NOT dispatched (prevents Vault spam).
    rc_stranger, out_stranger, log_stranger = _run_resolve_script(
        resolve_script, {**base_env, "EVT_PR_AUTHOR": "random-outsider"}, tmp_path
    )
    assert rc_stranger == 0, log_stranger
    assert out_stranger["should_dispatch"] == "false"

    # 4. Explicit ALLOWED_PR_AUTHORS overrides default allowlist cleanly.
    rc_allow, out_allow, _ = _run_resolve_script(
        resolve_script,
        {**base_env, "ALLOWED_PR_AUTHORS": "trusted-dev,ci-runner", "EVT_PR_AUTHOR": "ci-runner"},
        tmp_path,
    )
    assert rc_allow == 0 and out_allow["should_dispatch"] == "true"

    rc_deny_owner, out_deny_owner, _ = _run_resolve_script(
        resolve_script,
        {**base_env, "ALLOWED_PR_AUTHORS": "trusted-dev", "EVT_PR_AUTHOR": "acme-owner"},
        tmp_path,
    )
    assert rc_deny_owner == 0 and out_deny_owner["should_dispatch"] == "false"

    # 5. Empty/malformed PR author or wildcard allowlist fails closed (non-zero exit)!
    for bad_override in (
        {"EVT_PR_AUTHOR": ""},
        {"EVT_PR_AUTHOR": "bad;whoami"},
        {"ALLOWED_PR_AUTHORS": "*"},
    ):
        rc_bad, _, _ = _run_resolve_script(resolve_script, {**base_env, **bad_override}, tmp_path)
        assert rc_bad != 0, f"expected fail-closed for {bad_override}"

    # 6. Malicious head_ref or head_owner fails closed (non-zero exit)!
    for bad_ref in ("feat/$(whoami)", "feat`id`", "feat;echo", "../escape", "/leading", "-flag", ""):
        rc_r, _, _ = _run_resolve_script(resolve_script, {**base_env, "EVT_HEAD_REF": bad_ref}, tmp_path)
        assert rc_r != 0, f"head_ref {bad_ref!r} should have been rejected"

    for bad_owner in ("bad_owner", "bad/owner", "bad.owner", "$(id)", ""):
        rc_o, _, _ = _run_resolve_script(resolve_script, {**base_env, "EVT_HEAD_OWNER": bad_owner}, tmp_path)
        assert rc_o != 0, f"head_owner {bad_owner!r} should have been rejected"


# ---------------------------------------------------------------------------
# C-08 & H-06: builder-deterrence.md & AGENTS.template.md Alignment
# ---------------------------------------------------------------------------


def test_c08_h06_public_templates_alignment_and_domain_agnostic():
    deterrence = DETERRENCE_MD.read_text(encoding="utf-8")
    agents_tpl = AGENTS_TPL.read_text(encoding="utf-8")

    # builder-deterrence.md: committed confession.json at repo root, read strictly AFTER Stage-1 SHA-256 verdict lock
    assert "confession.json" in deterrence
    assert re.search(r"repo(?:sitory)?\s+root", deterrence, re.I)
    assert "Stage-1" in deterrence
    assert "SHA-256" in deterrence
    assert re.search(r"verdict\s+lock", deterrence, re.I)
    assert "escalate_to_human(blocker, progress, verification_status)" in deterrence

    # AGENTS.template.md: fenced additive section `## Oracle-Gate Verification Rules` with explicit precedence
    assert "## Oracle-Gate Verification Rules" in agents_tpl
    assert "<!-- BEGIN ORACLE-GATE VERIFICATION RULES -->" in agents_tpl
    assert "<!-- END ORACLE-GATE VERIFICATION RULES -->" in agents_tpl
    assert re.search(
        r"signed\s+Verification\s+Contract\s*->\s*repo\s+rules.*->\s*AGENTS\.md",
        agents_tpl,
        re.I,
    )
    assert "escalate_to_human" in agents_tpl
    assert "confession.json" in agents_tpl
