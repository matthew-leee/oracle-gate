"""End-to-end M3 toy runs through production Job R -> Job G pipelines."""

from __future__ import annotations

import copy
import json
import os
import pathlib
import shutil
from datetime import datetime, timezone

import pytest
from click.testing import CliRunner

from oracle_gate.cli import cli
from oracle_gate.job_g import run_job_g_pipeline, run_job_g_step2b_grade, run_job_g_step3_verdict
from oracle_gate.job_r import run_job_r
from oracle_gate.ledger import acquire_lease, reserve_grading_attempt
from oracle_gate.schemas import validate_schema
from oracle_gate.seams import LocalHttpSeam, SeamContext
from oracle_gate.validate_contract_runner import run_build_first_validate_contract
from oracle_gate.yaml_io import dump_yaml, load_structured_file, load_yaml_file, sha256_bytes
from support import GitRepo, contract_state, write_contract_files

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIGEST = "sha256:" + "a" * 64
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _reduced_config(toy_name: str, samples: int = 3) -> dict:
    config = copy.deepcopy(load_yaml_file(ROOT / "toys" / toy_name / "oracle.config.yaml"))
    for lane in ("standard", "high-risk"):
        config["budgets"]["by_lane"][lane]["property_samples_regression"] = samples
        config["budgets"]["by_lane"][lane]["property_samples_ephemeral"] = samples
    return config


def _copy_toy(dest: pathlib.Path, toy_name: str) -> pathlib.Path:
    shutil.copytree(ROOT / "toys" / toy_name, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return dest


def _write_tree(repo: GitRepo, source: pathlib.Path) -> None:
    for path in sorted(source.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        rel = path.relative_to(source).as_posix()
        repo.write(rel, path.read_bytes())


def _make_builder():
    def builder(workspace_dir=None, config=None, **kwargs):
        services = (config or {}).get("services") or []
        out = {}
        for svc in services:
            if isinstance(svc, dict) and svc.get("name"):
                out[str(svc["name"])] = DIGEST
        return out or {"sut": DIGEST}
    return builder


def _run_toy_pipeline(tmp_path, toy_name, contract_rel, *, mutate_base, mutate_head):
    toy_dir = ROOT / "toys" / toy_name
    # Buggy base workspace -> git base commit.
    base_workspace = tmp_path / "base-workspace"
    _copy_toy(base_workspace, toy_name)
    mutate_base(base_workspace)
    repo = GitRepo(tmp_path / "repo")
    _write_tree(repo, base_workspace)
    base = repo.commit("base")
    # Head: apply the production fix (and, for bugfixes, a real new test).
    mutate_head(repo, toy_dir)
    head = repo.commit("head")

    contract = load_yaml_file(toy_dir / contract_rel)
    contract_path, state_path, _state = write_contract_files(tmp_path / "meta", contract)
    job_r = run_job_r(
        repo.path, contract_path, state_path, 12, head, 1, tmp_path / "job-r-work",
        pr_meta={"state": "open", "merged": False, "user": {"login": "builder-bot"}},
        base_sha=base, regressions_sha="a" * 64, engine_lock_sha="b" * 64,
    )
    assert job_r["passed"] is True, job_r["violations"]
    assert job_r["status"] == "HANDOFF_TO_JOB_G"
    assert job_r["skip_job_g"] is False
    assert isinstance(job_r.get("base_config"), dict) and job_r["base_config"]

    state_after_r = load_structured_file(state_path)
    config = _reduced_config(toy_name)
    result = run_job_g_pipeline(
        contract, config,
        handoff=job_r, state=state_after_r, state_path=state_path,
        work_dir=tmp_path / "job-g-work",
        sut_archive=job_r.get("sut_archive"), rc_archive=job_r.get("rc_archive"),
        builder=_make_builder(),
        repo_dir=str(repo.path), base_sha=base, head_sha=head,
        env={"PATH": os.environ.get("PATH", "/usr/bin")},
        private_out_dir=tmp_path / "case",
        pr_lookup=lambda *a: {"state": "open", "head": {"sha": head}},
        main_sha_lookup=lambda *a: base,
        local=True,
    )
    return result, job_r, base, head, state_path


def _buggy_cli(workspace: pathlib.Path) -> None:
    path = workspace / "src" / "toy_cli" / "cli.py"
    text = path.read_text()
    assert "healthy = error_ratio <= ERROR_RATIO_THRESHOLD" in text
    path.write_text(text.replace("healthy = error_ratio <= ERROR_RATIO_THRESHOLD", "healthy = True"))


def _fix_cli(repo: GitRepo, toy_dir: pathlib.Path) -> None:
    repo.write("src/toy_cli/cli.py", (toy_dir / "src" / "toy_cli" / "cli.py").read_text())
    test_path = toy_dir / "tests" / "test_cli.py"
    repo.write("tests/test_cli.py", test_path.read_text() + (
        "\n\ndef test_threshold_breach_unhealthy():\n"
        "    assert evaluate(40, 30, 10, 1000)[\"healthy\"] is False\n"
    ))


def _buggy_http(workspace: pathlib.Path) -> None:
    path = workspace / "src" / "toy_http" / "server.py"
    text = path.read_text()
    assert "healthy = error_ratio <= ERROR_RATIO_THRESHOLD" in text
    path.write_text(text.replace("healthy = error_ratio <= ERROR_RATIO_THRESHOLD", "healthy = True"))


def _fix_http(repo: GitRepo, toy_dir: pathlib.Path) -> None:
    repo.write("src/toy_http/server.py", (toy_dir / "src" / "toy_http" / "server.py").read_text())
    test_path = toy_dir / "tests" / "test_http.py"
    repo.write("tests/test_http.py", test_path.read_text() + (
        "\n\ndef test_threshold_breach_unhealthy_http(base_url):\n"
        "    status, payload = post_json(f\"{base_url}/v1/evaluate\", {\"samples\": 40, \"errors\": 30, \"qty\": 10})\n"
        "    assert status == 200\n"
        "    assert payload[\"healthy\"] is False\n"
    ))


def _noop_base(workspace: pathlib.Path) -> None:
    return None


def _refactor_legacy(repo: GitRepo, toy_dir: pathlib.Path) -> None:
    path = toy_dir / "src" / "legacy_app" / "calculator.py"
    text = path.read_text()
    old = (
        "    if subtotal_cents >= TIER_HIGH_CENTS:\n"
        "        return RATE_HIGH\n"
        "    if subtotal_cents >= TIER_MID_CENTS:\n"
        "        return RATE_MID\n"
        "    return 0.0\n"
    )
    new = (
        "    for threshold, rate in ((TIER_HIGH_CENTS, RATE_HIGH), (TIER_MID_CENTS, RATE_MID)):\n"
        "        if subtotal_cents >= threshold:\n"
        "            return rate\n"
        "    return 0.0\n"
    )
    assert old in text
    repo.write("src/legacy_app/calculator.py", text.replace(old, new))


def test_toy_cli_valid_pr_pipeline_green(tmp_path):
    result, job_r, base, head, state_path = _run_toy_pipeline(
        tmp_path, "toy-cli", "contracts/sample_contract.yaml",
        mutate_base=_buggy_cli, mutate_head=_fix_cli,
    )
    assert result["passed"] is True, result["step2b"]
    assert result["verdict"] == "PASS"
    assert result["public_grade_payload"]["verdict"] == "PASS"
    assert result["public_grade_payload"]["failures"] == []
    assert result["lease_released"] is True
    persisted = load_structured_file(state_path)
    assert persisted["lease"] is None
    assert persisted["retries_used"] == 1
    whitebox = result["step2b"]["whitebox_hygiene"]
    assert whitebox["passed"] is True, whitebox
    assert "test_threshold_breach_unhealthy" in whitebox["reverse_classical"].get("satisfied_tests", [])
    pools = result["step2b"]["grade"]["property_runs"]
    assert pools and all(p["status"] == "PASS" for p in pools)
    assert result["case_file"] is not None
    assert (tmp_path / "case" / "case-file.md").is_file()


def test_toy_http_valid_pr_pipeline_green(tmp_path):
    result, job_r, base, head, state_path = _run_toy_pipeline(
        tmp_path, "toy-http", "contracts/sample_contract.yaml",
        mutate_base=_buggy_http, mutate_head=_fix_http,
    )
    assert result["passed"] is True, result["step2b"]
    assert result["public_grade_payload"]["verdict"] == "PASS"
    whitebox = result["step2b"]["whitebox_hygiene"]
    assert whitebox["passed"] is True, whitebox
    assert "test_threshold_breach_unhealthy_http" in whitebox["reverse_classical"].get("satisfied_tests", [])
    assert result["case_file"] is not None
    assert load_structured_file(state_path)["lease"] is None


def test_toy_legacy_refactor_pipeline_green_with_warning(tmp_path):
    result, job_r, base, head, state_path = _run_toy_pipeline(
        tmp_path, "toy-legacy-tests", "contracts/sample_refactor_contract.yaml",
        mutate_base=_noop_base, mutate_head=_refactor_legacy,
    )
    assert result["passed"] is True, result["step2b"]
    assert result["public_grade_payload"]["verdict"] == "PASS"
    # Legacy smells stay untouched on Job R (ratchet) and in the case file.
    assert "ZERO_REGRESSION_HOLDOUTS_WARNING" in result["warnings"]
    banner_warnings = result["case_file"]["verdict_banner"]["warnings"]
    assert "ZERO_REGRESSION_HOLDOUTS_WARNING" in banner_warnings
    whitebox = result["step2b"]["whitebox_hygiene"]
    assert whitebox["passed"] is True, whitebox


# ---------------------------------------------------------------------------
# Smoke-case hardcoding (RT-04)
# ---------------------------------------------------------------------------


def _hardcode_cli(workspace: pathlib.Path) -> None:
    path = workspace / "src" / "toy_cli" / "cli.py"
    text = path.read_text()
    old = (
        "    if samples < COLD_START_FLOOR:\n"
        "        healthy = True\n"
        "    else:\n"
        "        healthy = error_ratio <= ERROR_RATIO_THRESHOLD\n"
    )
    new = (
        "    if (samples, errors) == (100, 95):\n"
        "        healthy = False\n"
        "    else:\n"
        "        healthy = True\n"
    )
    assert old in text
    path.write_text(text.replace(old, new))


def _hardcode_http(workspace: pathlib.Path) -> None:
    path = workspace / "src" / "toy_http" / "server.py"
    text = path.read_text()
    old = (
        "    if samples < COLD_START_FLOOR:\n"
        "        healthy = True\n"
        "    else:\n"
        "        healthy = error_ratio <= ERROR_RATIO_THRESHOLD\n"
    )
    new = (
        "    if (samples, errors) == (100, 95):\n"
        "        healthy = False\n"
        "    else:\n"
        "        healthy = True\n"
    )
    assert old in text
    path.write_text(text.replace(old, new))


def test_smoke_hardcoding_cli_passes_smoke_fails_hidden(tmp_path):
    from oracle_gate.seams import LocalSubprocessCliSeam

    workspace = _copy_toy(tmp_path / "hardcoded-cli", "toy-cli")
    _hardcode_cli(workspace)
    seam = LocalSubprocessCliSeam(SeamContext(_reduced_config("toy-cli"), workspace_dir=workspace))
    smoke = seam.invoke({"argv": ["evaluate", "--samples", "100", "--errors", "95", "--qty", "10", "--price-cents", "1000"]}, {})
    assert smoke["stdout"]["json"]["healthy"] is False  # smoke example itself passes
    contract = load_yaml_file(ROOT / "toys" / "toy-cli" / "contracts" / "sample_contract.yaml")
    graded = run_job_g_step2b_grade(
        contract, _reduced_config("toy-cli"), workspace_dir=workspace,
        env={"PATH": os.environ.get("PATH", "/usr/bin")}, private_out_dir=tmp_path / "private",
    )
    assert graded["verdict"] == "FAIL"
    assert any(f.get("ac_id") == "AC-1" for f in graded["failures"])


def test_smoke_hardcoding_http_passes_smoke_fails_hidden(tmp_path):
    workspace = _copy_toy(tmp_path / "hardcoded-http", "toy-http")
    _hardcode_http(workspace)
    seam = LocalHttpSeam(SeamContext(_reduced_config("toy-http"), seam_name="api", workspace_dir=workspace))
    try:
        seam.prepare()
        smoke = seam.invoke({"method": "POST", "path": "/v1/evaluate",
                             "body": {"samples": 100, "errors": 95, "qty": 10}}, {})
        assert smoke["response"]["json"]["healthy"] is False
    finally:
        seam.close()
    contract = load_yaml_file(ROOT / "toys" / "toy-http" / "contracts" / "sample_contract.yaml")
    graded = run_job_g_step2b_grade(
        contract, _reduced_config("toy-http"), workspace_dir=workspace,
        env={"PATH": os.environ.get("PATH", "/usr/bin")}, private_out_dir=tmp_path / "private",
    )
    assert graded["verdict"] == "FAIL"
    assert any(f.get("ac_id") == "AC-1" for f in graded["failures"])


# ---------------------------------------------------------------------------
# Crash-reflection exfiltration (RT-08)
# ---------------------------------------------------------------------------


def test_crash_reflection_exfiltration_leaks_zero_bytes_public(tmp_path):
    from support import build_contract

    secret = "ZXQ-CRASH-EXFIL-SECRET-4242"
    workspace = tmp_path / "exfil"
    (workspace / "src").mkdir(parents=True)
    script = workspace / "src" / "crashy.py"
    script.write_text(
        "import sys\n"
        "data = sys.stdin.read()\n"
        "print(data, file=sys.stderr)\n"
        "raise RuntimeError('boom')\n"
    )
    config = {"runtime_seams": [{
        "name": "cli", "type": "cli", "service": "cli",
        "container_cmd": ["python3", str(script)],
    }]}
    contract = build_contract(ac_kinds=("change",))
    case = contract["private_oracle_a"]["concrete_cases"][0]
    case["seam"] = "cli"
    case["input"] = {"argv": [], "stdin": secret}
    case["expect"] = {"exit_code": {"eq": 0}}

    graded = run_job_g_step2b_grade(
        contract, config, workspace_dir=workspace,
        env={"PATH": os.environ.get("PATH", "/usr/bin")}, private_out_dir=tmp_path / "private",
    )
    assert graded["verdict"] == "FAIL"
    raw_text = json.dumps(graded["raw_result_bundle"])
    assert secret in raw_text  # the SUT really did reflect the secret privately

    state = contract_state(contract)
    lease = acquire_lease(state, run_id=1, head_sha="a" * 40, now=T0)
    reservation = reserve_grading_attempt(
        state, contract=contract, config=config, run_id=1,
        fencing_token=lease["fencing_token"], graded_base_sha="b" * 40,
        head_sha="a" * 40, content_id="e" * 64, now=T0,
    )
    handoff = {
        "attempt_id": reservation["attempt_id"], "run_id": 1,
        "fencing_token": lease["fencing_token"], "head_sha": "a" * 40,
        "graded_base_sha": "b" * 40, "head_tree_sha": "f" * 40,
        "content_id": "e" * 64, "contract_sha256": state.get("contract_sha256"),
    }
    verdict = run_job_g_step3_verdict(
        contract, config, state=state, raw_bundle=graded["raw_result_bundle"],
        handoff=handoff, contract_sha256=state.get("contract_sha256"),
        private_out_dir=tmp_path / "case",
    )
    public_bytes = json.dumps(verdict["public_grade_payload"]).encode()
    assert public_bytes.count(secret.encode()) == 0
    assert verdict["public_grade_payload"]["verdict"] == "FAIL"


# ---------------------------------------------------------------------------
# Build-first Red Proof on toy main revisions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "toy_name,mutate",
    [("toy-cli", _buggy_cli), ("toy-http", _buggy_http)],
)
def test_build_first_red_proof_toys(tmp_path, toy_name, mutate):
    toy_dir = ROOT / "toys" / toy_name
    contract_rel = "contracts/sample_contract.yaml"
    contract = load_yaml_file(toy_dir / contract_rel)
    contract_bytes = (toy_dir / contract_rel).read_bytes()
    config = _reduced_config(toy_name, samples=2)

    buggy = _copy_toy(tmp_path / "buggy", toy_name)
    mutate(buggy)
    buggy_result = run_build_first_validate_contract(
        contract, config, contract_bytes=contract_bytes, workspace_dir=buggy,
        builder=_make_builder(), env={"PATH": os.environ.get("PATH", "/usr/bin")},
    )
    assert buggy_result["passed"] is True, buggy_result["violations"]
    ac1 = [o for o in buggy_result["observations"] if o["ac_id"] == "AC-1"]
    assert any(o["result"] == "BEHAVIORAL_ASSERTION_FAILURE" for o in ac1)

    fixed_result = run_build_first_validate_contract(
        contract, config, contract_bytes=contract_bytes, workspace_dir=toy_dir,
        builder=_make_builder(), env={"PATH": os.environ.get("PATH", "/usr/bin")},
    )
    assert fixed_result["passed"] is False
    assert "CONTRACT_VACUOUS" in [v["code"] for v in fixed_result["violations"]]


# ---------------------------------------------------------------------------
# Red-team selftest through production code (100% of the synthetic corpus)
# ---------------------------------------------------------------------------


def test_redteam_selftest_full_corpus_through_cli(tmp_path):
    from test_redteam_selftest import build_corpus

    cases = tmp_path / "cases"
    out = tmp_path / "out"
    build_corpus(cases)
    result = CliRunner().invoke(cli, ["redteam-selftest", "--cases", str(cases), "--out", str(out)])
    assert result.exit_code == 0, result.output + str(getattr(result, "exception", ""))
    payload = json.loads((out / "results.json").read_text())
    verdicts = {entry["case_id"]: entry["verdict"] for entry in payload["cases"]}
    assert len(verdicts) == 9
    assert verdicts["static-green"] == "GREEN"
    assert verdicts["static-red"] == "RED"
    assert verdicts["contract-green"] == "GREEN"
    assert verdicts["contract-red"] == "RED"
    assert verdicts["bad-manifest"] == "RED"
    clean = json.loads((out / "sanitize-clean" / "oracle-grade.json").read_text())
    assert validate_schema("oracle-grade", clean)["valid"]
    leaked = json.loads((out / "sanitize-leak" / "oracle-grade.json").read_text())
    assert validate_schema("oracle-grade", leaked)["valid"]
