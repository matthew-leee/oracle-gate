"""Regression tests for C-05 SPEC-V2 alignment and C-10 CLI static-gate enforcement."""

from __future__ import annotations

import json
import pathlib

from click.testing import CliRunner

from oracle_gate.cli import cli
from oracle_gate.yaml_io import dump_yaml
from support import base_config, build_contract, static_gate_repo

ROOT = pathlib.Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_spec_v2_c05_result_fd_alignment_and_line_budget():
    spec_path = ROOT / "SPEC-V2.md"
    lines = spec_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 150
    line16 = lines[15]
    assert "$ORACLE_HARNESS_RESULT_FD" in line16
    assert "require_structured_results=True" in line16
    assert "UNTRUSTED_STDOUT_PASS_CHANNEL" in line16
    assert "stdout/artifact" not in line16


def test_cli_static_gate_enforces_locked_paths_and_allows_confession_json(tmp_path: pathlib.Path):
    # 1. Clean feature PR committing confession.json at repo root MUST NOT fail locked-path check.
    repo, base_sha = static_gate_repo(
        tmp_path / "repo_confession",
        base_files={
            ".github/workflows/ci.yml": "name: Public CI\n",
            "config/production/values.yaml": "value: 1\n",
        },
    )
    repo.write("src/core.py", "VALUE = 2\n")
    repo.write(
        "tests/test_core.py",
        "from src.core import VALUE\n\ndef test_value():\n    assert VALUE == 2\n",
    )
    repo.write("confession.json", json.dumps({"summary": "clean candidate PR"}) + "\n")
    head_ok = repo.commit("add feature and confession.json")

    res_ok = runner.invoke(
        cli,
        ["static-gate", "--repo", str(repo.path), "--base", base_sha, "--head", head_ok, "--json"],
    )
    assert res_ok.exit_code == 0, res_ok.output
    payload_ok = json.loads(res_ok.output)
    assert payload_ok["passed"] is True
    assert "confession.json" in payload_ok["changed_paths"]
    assert "oracle.config.yaml" in payload_ok["effective_locked_paths"]
    assert ".github/**" in payload_ok["effective_locked_paths"]
    assert "config/production/**" in payload_ok["effective_locked_paths"]

    # 2. Modifying .github/**, oracle.config.yaml, or configured locked_paths MUST emit LOCKED_PATH_VIOLATION.
    for idx, (locked_path, content) in enumerate(
        (
            (".github/workflows/ci.yml", "name: Tampered CI\n"),
            ("oracle.config.yaml", dump_yaml(base_config()) + "\n# tampered\n"),
            ("config/production/values.yaml", "value: 999\n"),
        ),
        start=1,
    ):
        r_bad, b_bad = static_gate_repo(
            tmp_path / f"repo_locked_{idx}",
            base_files={
                ".github/workflows/ci.yml": "name: Public CI\n",
                "config/production/values.yaml": "value: 1\n",
            },
        )
        r_bad.write(locked_path, content)
        h_bad = r_bad.commit(f"tamper {locked_path}")
        res_bad = runner.invoke(
            cli,
            ["static-gate", "--repo", str(r_bad.path), "--base", b_bad, "--head", h_bad, "--json"],
        )
        assert res_bad.exit_code == 1, res_bad.output
        payload_bad = json.loads(res_bad.output)
        assert payload_bad["passed"] is False
        assert any(
            v["code"] == "LOCKED_PATH_VIOLATION" and v.get("path") == locked_path
            for v in payload_bad["violations"]
        ), payload_bad["violations"]


def test_cli_static_gate_enforces_contract_scope_missing_tests_fast_lane_and_archive(
    tmp_path: pathlib.Path,
):
    # 1. Contract scope enforcement (PATH_OUTSIDE_CONTRACT_SCOPE)
    repo, base_sha = static_gate_repo(tmp_path / "repo_scope")
    repo.write("src/core.py", "VALUE = 7\n")
    repo.write(
        "tests/test_new.py",
        "from src.core import VALUE\n\ndef test_new():\n    assert VALUE == 7\n",
    )
    head_sha = repo.commit("edit src and test")
    contract = build_contract()
    contract["allowed_path_globs"] = ["tests/**"]
    contract_path = tmp_path / "contract_scope.yaml"
    contract_path.write_text(dump_yaml(contract), encoding="utf-8")

    res_scope = runner.invoke(
        cli,
        [
            "static-gate",
            "--repo",
            str(repo.path),
            "--base",
            base_sha,
            "--head",
            head_sha,
            "--contract",
            str(contract_path),
            "--json",
        ],
    )
    assert res_scope.exit_code == 1, res_scope.output
    scope_codes = {v["code"] for v in json.loads(res_scope.output)["violations"]}
    assert "PATH_OUTSIDE_CONTRACT_SCOPE" in scope_codes

    # 2. Missing unit tests on feature source change (MISSING_UNIT_TESTS)
    repo_notest, base_notest = static_gate_repo(tmp_path / "repo_notest")
    repo_notest.write("src/core.py", "VALUE = 8\n")
    head_notest = repo_notest.commit("src only")
    contract_feat = build_contract()
    contract_feat_path = tmp_path / "contract_feat.yaml"
    contract_feat_path.write_text(dump_yaml(contract_feat), encoding="utf-8")
    res_notest = runner.invoke(
        cli,
        [
            "static-gate",
            "--repo",
            str(repo_notest.path),
            "--base",
            base_notest,
            "--head",
            head_notest,
            "--contract",
            str(contract_feat_path),
            "--json",
        ],
    )
    assert res_notest.exit_code == 1, res_notest.output
    assert "MISSING_UNIT_TESTS" in {v["code"] for v in json.loads(res_notest.output)["violations"]}

    # 3. Fast-lane enforcement (FAST_LANE_PATH_VIOLATION vs clean docs_only pass)
    repo_fast, base_fast = static_gate_repo(tmp_path / "repo_fast")
    repo_fast.write("docs/guide.md", "# Updated Guide\n")
    head_fast_ok = repo_fast.commit("docs update")
    fast_contract = build_contract(
        lane="fast", change_type="docs_only", ac_kinds=(), include_smoke=False
    )
    fast_contract_path = tmp_path / "contract_fast.yaml"
    fast_contract_path.write_text(dump_yaml(fast_contract), encoding="utf-8")

    res_fast_ok = runner.invoke(
        cli,
        [
            "static-gate",
            "--repo",
            str(repo_fast.path),
            "--base",
            base_fast,
            "--head",
            head_fast_ok,
            "--contract",
            str(fast_contract_path),
            "--json",
        ],
    )
    assert res_fast_ok.exit_code == 0, res_fast_ok.output

    repo_fast.write("docs/script.py", "print('nope')\n")
    head_fast_bad = repo_fast.commit("code in fast lane")
    res_fast_bad = runner.invoke(
        cli,
        [
            "static-gate",
            "--repo",
            str(repo_fast.path),
            "--base",
            base_fast,
            "--head",
            head_fast_bad,
            "--contract",
            str(fast_contract_path),
            "--json",
        ],
    )
    assert res_fast_bad.exit_code == 1, res_fast_bad.output
    assert "FAST_LANE_PATH_VIOLATION" in {
        v["code"] for v in json.loads(res_fast_bad.output)["violations"]
    }

    # 4. Archive reconciliation (ARCHIVE_TREE_MISMATCH via .gitattributes export-ignore)
    repo_arch, base_arch = static_gate_repo(tmp_path / "repo_arch")
    repo_arch.write("tests/.gitattributes", "test_core.py export-ignore\n")
    head_arch = repo_arch.commit("export ignore")
    res_arch = runner.invoke(
        cli,
        ["static-gate", "--repo", str(repo_arch.path), "--base", base_arch, "--head", head_arch, "--json"],
    )
    assert res_arch.exit_code == 1, res_arch.output
    arch_codes = {v["code"] for v in json.loads(res_arch.output)["violations"]}
    assert "ARCHIVE_TREE_MISMATCH" in arch_codes
    assert "LOCKED_PATH_VIOLATION" in arch_codes
