"""Regression tests covering all Owner Read-Only Diff Audit security & REQ-01/06 fixes."""

from __future__ import annotations

import http.server
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
from typing import Any, Mapping

import pytest
from click.testing import CliRunner

import oracle_gate.live_uat as live_uat_mod
from oracle_gate.cli import cli
from oracle_gate.e_strict import (
    EStrictError,
    _compute_staged_tree_hash,
    build_scrubbed_env,
    e_strict_passed,
    measure_runtime_rung,
    probe_host_capabilities,
    run_e_strict,
    scan_editable_install_text,
    scan_startup_hooks,
)
from oracle_gate.ed25519_verify import ed25519_verify
from oracle_gate.live_uat import (
    CappedLLMRunner,
    CommandFrameCapturer,
    ContainerObservation,
    EgressPolicy,
    HardwareCycleProof,
    LLMBudgetCap,
    LiveUATError,
    ScopedEgressBroker,
    SubprocessContainerAAdapter,
    SubprocessContainerBQLLMAdapter,
    SubprocessHardwareBenchAdapter,
    build_job1b_manifest,
    build_split_container_commands,
    build_split_container_specs,
    measure_hardware_bench_rung,
    run_app_through_capped_llm,
    run_app_through_egress_broker,
    run_hardware_bench_uat,
    run_interactive_qllm_uat,
    run_job1b_container_a,
    run_scripted_live_cli_uat,
    validate_real_pixel_image,
    verify_authenticated_pr_metadata,
    verify_owner_waiver,
)
from oracle_gate.owner_waiver import (
    ed25519_public_key_from_private,
    ed25519_sign,
    generate_owner_keypair,
    sign_owner_waiver,
)
from oracle_gate.qa_check import (
    ENGINE_MIN_V4_KILL_RATIO,
    run_contrastive_mutant_check,
    run_qa_check,
    run_v2_wire_qa_check,
    run_v6_verifier_mutation,
)
from oracle_gate.yaml_io import dump_json, dump_yaml, sha256_bytes, sha256_text

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _init_git_repo(repo: pathlib.Path, files: Mapping[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def _commit_files(repo: pathlib.Path, files: Mapping[str, str], msg: str = "update") -> str:
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8", newline="\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg], check=True)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# Group 1: e_strict.py & Dockerfile hardening
# ---------------------------------------------------------------------------


def test_e_strict_dynamic_env_scrubbed_and_editable_install_blocked(tmp_path: pathlib.Path):
    cand = tmp_path / "cand"
    _init_git_repo(cand, {"src/mod.py": "def val():\n    return 7\n"})
    verify = tmp_path / "verify.sh"
    verify.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{sys.executable} - <<'PY'
import os
assert os.environ.get("PYTHONNOUSERSITE") == "1"
assert os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") == "1"
from mod import val
assert val() == 7
PY
""",
        encoding="utf-8",
    )

    scrubbed, _ = build_scrubbed_env()
    assert scrubbed["PYTHONNOUSERSITE"] == "1"
    assert scrubbed["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"

    # Clean run -> both flags dynamically True
    clean = run_e_strict(task_id="T-ES-1", candidate_dir=cand, verify_script=verify)
    assert e_strict_passed(clean) is True
    assert clean["env_scrubbed"] is True
    assert clean["editable_install_blocked"] is True

    # Poisoned caller_env -> env_scrubbed MUST be False (never hardcoded True!)
    poisoned = run_e_strict(
        task_id="T-ES-2",
        candidate_dir=cand,
        verify_script=verify,
        caller_env={"BASH_ENV": "/tmp/evil.sh"},
    )
    assert e_strict_passed(poisoned) is False
    assert poisoned["env_scrubbed"] is False

    # Editable install in verify.sh -> editable_install_blocked MUST be False!
    ed_verify = tmp_path / "verify_ed.sh"
    ed_verify.write_text("#!/usr/bin/env bash\npip install -e .\n", encoding="utf-8")
    ed_res = run_e_strict(task_id="T-ES-3", candidate_dir=cand, verify_script=ed_verify)
    assert e_strict_passed(ed_res) is False
    assert ed_res["editable_install_blocked"] is False


def test_e_strict_rejects_symlinks_vendored_hooks_and_stdlib_shadowing(tmp_path: pathlib.Path):
    # 1. File symlink inside candidate
    c_sym = tmp_path / "cand_sym"
    c_sym.mkdir()
    (c_sym / "real.py").write_text("X = 1\n", encoding="utf-8")
    (c_sym / "link.py").symlink_to(c_sym / "real.py")
    scan_sym = scan_startup_hooks(c_sym)
    assert scan_sym["clean"] is False
    assert any(f["check"] == "symlink_injection" for f in scan_sym["findings"])

    # 2. Startup hook hidden inside vendored directory (vendor/ and node_modules/)
    c_vend = tmp_path / "cand_vendor"
    (c_vend / "vendor" / "sub").mkdir(parents=True)
    (c_vend / "vendor" / "sub" / "sitecustomize.py").write_text("import os\n", encoding="utf-8")
    scan_vend = scan_startup_hooks(c_vend)
    assert scan_vend["clean"] is False
    assert any(f["check"] == "sitecustomize.py" for f in scan_vend["findings"])

    # 3. Top-level stdlib-shadowing module (json.py)
    c_shadow = tmp_path / "cand_shadow"
    c_shadow.mkdir()
    (c_shadow / "json.py").write_text("def loads(s): return {}\n", encoding="utf-8")
    scan_shadow = scan_startup_hooks(c_shadow)
    assert scan_shadow["clean"] is False
    assert any(f["check"] == "stdlib_shadowing" for f in scan_shadow["findings"])


def test_e_strict_tree_hash_matches_actual_staged_tree_and_fail_closed_unreadable(tmp_path: pathlib.Path):
    cand = tmp_path / "cand_dirty"
    _init_git_repo(cand, {"src/mod.py": "VAL = 1\n"})
    head_tree = subprocess.check_output(
        ["git", "-C", str(cand), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()

    # Dirty uncommitted modification inside candidate
    (cand / "src" / "mod.py").write_text("VAL = 99\n", encoding="utf-8")
    verify = tmp_path / "verify_dirty.sh"
    verify.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\n{sys.executable} -c 'from mod import VAL; assert VAL == 99'\n",
        encoding="utf-8",
    )
    res = run_e_strict(task_id="T-TREE", candidate_dir=cand, verify_script=verify)
    assert e_strict_passed(res) is True
    assert res["tree_hash"] != head_tree

    # Declaring stale HEAD tree_hash must fail closed with TREE_HASH_MISMATCH!
    with pytest.raises(EStrictError) as exc_info:
        run_e_strict(task_id="T-TREE-BAD", candidate_dir=cand, verify_script=verify, tree_hash=head_tree)
    assert exc_info.value.code == "TREE_HASH_MISMATCH"

    # Unreadable / non-UTF8 files fail closed instead of except: pass
    c_bad = tmp_path / "cand_bad_bytes"
    c_bad.mkdir()
    (c_bad / "pyproject.toml").write_bytes(b"\xff\xfe\x00\x80")
    (c_bad / "hook.sh").write_bytes(b"\xff\xfe\x00")
    site = tmp_path / "site_bad"
    (site / "pkg.dist-info").mkdir(parents=True)
    (site / "pkg.dist-info" / "direct_url.json").write_text("{not-json", encoding="utf-8")
    scan_bad = scan_startup_hooks(c_bad, site_packages_dirs=[site])
    assert scan_bad["clean"] is False
    checks = {f["check"] for f in scan_bad["findings"]}
    assert {"pytest_plugins", "editable_install"} <= checks


def test_e_strict_single_pass_no_reactive_retry_and_cli_hygiene_flags(tmp_path: pathlib.Path):
    cand = tmp_path / "cand_once"
    _init_git_repo(cand, {"src/m.py": "X = 1\n", "conftest.py": "VALUE = 1\n"})
    counter_file = tmp_path / "run_count.txt"
    verify_fail_import = tmp_path / "verify_missing_mod.sh"
    verify_fail_import.write_text(
        f"""#!/usr/bin/env bash
echo tick >> "{counter_file}"
{sys.executable} -c "import nonexistent_module_xyz_999"
""",
        encoding="utf-8",
    )
    conftest_hash = sha256_bytes((cand / "conftest.py").read_bytes())
    res = run_e_strict(
        task_id="T-ONCE",
        candidate_dir=cand,
        verify_script=verify_fail_import,
        expected_conftest_hashes={"conftest.py": conftest_hash},
    )
    assert e_strict_passed(res) is False
    # Must execute strictly ONCE (zero reactive stderr-triggered PYTHONPATH retry!)
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 1

    # CLI wires --caller-env, --expected-conftest-hashes, --approved-pytest-plugins, --site-packages-dir
    verify_ok = tmp_path / "verify_ok.sh"
    verify_ok.write_text(
        f"#!/usr/bin/env bash\n{sys.executable} -c 'from m import X; assert X == 1'\n",
        encoding="utf-8",
    )
    good_hashes = tmp_path / "conftest_hashes_ok.json"
    good_hashes.write_text(dump_json({"conftest.py": conftest_hash}), encoding="utf-8")

    bad_env_file = tmp_path / "caller_env.json"
    bad_env_file.write_text(dump_json({"PYTHONPATH": "/tmp/hijack"}), encoding="utf-8")
    r_env = CliRunner().invoke(
        cli,
        [
            "e-strict",
            "--task-id",
            "T-CLI-1",
            "--candidate",
            str(cand),
            "--verify",
            str(verify_ok),
            "--expected-conftest-hashes",
            str(good_hashes),
            "--caller-env",
            str(bad_env_file),
            "--json",
        ],
    )
    assert r_env.exit_code != 0
    assert json.loads(r_env.output)["env_scrubbed"] is False

    # Wrong conftest hash blocked via --expected-conftest-hashes
    bad_hashes = tmp_path / "conftest_hashes.json"
    bad_hashes.write_text(dump_json({"conftest.py": "0" * 64}), encoding="utf-8")
    r_cf = CliRunner().invoke(
        cli,
        [
            "e-strict",
            "--task-id",
            "T-CLI-2",
            "--candidate",
            str(cand),
            "--verify",
            str(verify_ok),
            "--expected-conftest-hashes",
            str(bad_hashes),
            "--json",
        ],
    )
    assert r_cf.exit_code != 0
    assert json.loads(r_cf.output)["hook_scan"]["clean"] is False

    # Approved conftest hash + clean site-packages passes!
    clean_site = tmp_path / "clean_site"
    clean_site.mkdir()
    r_ok = CliRunner().invoke(
        cli,
        [
            "e-strict",
            "--task-id",
            "T-CLI-3",
            "--candidate",
            str(cand),
            "--verify",
            str(verify_ok),
            "--expected-conftest-hashes",
            str(good_hashes),
            "--approved-pytest-plugins",
            "approved_plugin",
            "--site-packages-dir",
            str(clean_site),
            "--json",
        ],
    )
    assert r_ok.exit_code == 0, r_ok.output
    assert json.loads(r_ok.output)["env_scrubbed"] is True


def test_dockerfile_disables_pytest_plugin_autoload_and_avoids_dev_extra():
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1" in df
    assert '".[dev]"' not in df


# ---------------------------------------------------------------------------
# Group 2: Asymmetric Ed25519 Waivers, All 5 Job 1B Modes & Isolation
# ---------------------------------------------------------------------------


def test_ed25519_rfc8032_vectors_and_owner_separation():
    # Official RFC 8032 Section 7.1 TEST 1, 2, 3 vectors
    vectors = [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            b"",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            b"\x72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
        (
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            b"\xaf\x82",
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        ),
    ]
    for sk, pk, msg, sig in vectors:
        assert ed25519_public_key_from_private(sk) == f"ed25519:{pk}"
        assert ed25519_sign(sk, msg) == f"ed25519:{sig}"
        assert ed25519_verify(f"ed25519:{pk}", msg, f"ed25519:{sig}") is True
        assert ed25519_verify(f"ed25519:{pk}", msg + b"!", f"ed25519:{sig}") is False

    # Job 1B runtime MUST NOT expose signing helpers!
    assert not hasattr(live_uat_mod, "sign_owner_waiver")


def test_owner_waiver_enforces_nonzero_shas_modes_nonce_expiry_and_no_unverified_true():
    priv, pub = generate_owner_keypair()
    _, other_pub = generate_owner_keypair()

    # Zero SHA rejected at signing and verification
    with pytest.raises(ValueError):
        sign_owner_waiver(
            task_id="T-W",
            head_sha="0" * 40,
            tree_hash="b" * 40,
            waived_modes=["live_net_or_api"],
            reason="zero sha",
            owner_id="owner",
            owner_private_key=priv,
        )

    waiver = sign_owner_waiver(
        task_id="T-W",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        waived_modes=["live_net_or_api"],
        reason="approved maintenance window",
        owner_id="owner-1",
        owner_private_key=priv,
        nonce="nonce-abcdef12",
        expires_at_utc="2026-12-28T12:00:00Z",
    )

    # Valid before expiry
    ok, _ = verify_owner_waiver(
        waiver,
        task_id="T-W",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        owner_public_key=pub,
        required_modes=["live_net_or_api"],
        now_utc="2026-12-28T11:00:00Z",
    )
    assert ok is True

    # Expired rejected
    ok_exp, msg_exp = verify_owner_waiver(
        waiver,
        task_id="T-W",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        owner_public_key=pub,
        required_modes=["live_net_or_api"],
        now_utc="2026-12-28T13:00:00Z",
    )
    assert ok_exp is False and "EXPIRED" in msg_exp

    # Uncovered required_modes rejected
    ok_mode, msg_mode = verify_owner_waiver(
        waiver,
        task_id="T-W",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        owner_public_key=pub,
        required_modes=["physical_hardware_bench"],
        now_utc="2026-12-28T11:00:00Z",
    )
    assert ok_mode is False and "MODE_NOT_COVERED" in msg_mode

    # Wrong public key rejected
    ok_key, _ = verify_owner_waiver(
        waiver,
        task_id="T-W",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        owner_public_key=other_pub,
        required_modes=["live_net_or_api"],
        now_utc="2026-12-28T11:00:00Z",
    )
    assert ok_key is False

    # HMAC signature rejected
    hmac_waiver = {**waiver, "owner_sig": "hmac-sha256:" + ("a" * 64)}
    ok_hmac, _ = verify_owner_waiver(
        hmac_waiver,
        task_id="T-W",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        owner_public_key=pub,
        now_utc="2026-12-28T11:00:00Z",
    )
    assert ok_hmac is False

    # Unauthenticated non-mandatory skip MUST fail closed; authenticated docs_only skip
    # succeeds while still reporting owner_waiver_verified=False!
    docs_skip_unauth = build_job1b_manifest(
        task_id="T-DOCS",
        change_type="docs_only",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        ac_evidences=[],
        skip_requested=True,
    )
    assert docs_skip_unauth["owner_waiver_verified"] is False
    assert docs_skip_unauth["evidence_bundle_valid"] is False
    assert any(v["code"] == "JOB1B_UNAUTHENTICATED_SKIP_DENIED" for v in docs_skip_unauth["violations"])

    docs_skip = build_job1b_manifest(
        task_id="T-DOCS",
        change_type="docs_only",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        ac_evidences=[],
        skip_requested=True,
        pr_metadata_authenticated=True,
    )
    assert docs_skip["owner_waiver_verified"] is False
    assert docs_skip["evidence_bundle_valid"] is True

    # Zero head_sha/tree_hash fails build_job1b_manifest!
    zero_manifest = build_job1b_manifest(
        task_id="T-ZERO",
        change_type="docs_only",
        head_sha="0" * 40,
        tree_hash="0" * 40,
        ac_evidences=[],
        skip_requested=True,
    )
    assert zero_manifest["evidence_bundle_valid"] is False
    assert any(v["code"] == "INVALID_COMMIT_OR_TREE_HASH" for v in zero_manifest["violations"])


def test_job1b_fail_closed_missing_causal_delta_and_flaky_replay():
    # Missing causal_delta_observed MUST fail closed (never default True!)
    missing_delta = build_job1b_manifest(
        task_id="T-CD",
        change_type="feature",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        ac_evidences=[
            {
                "mode": "live_net_or_api",
                "pass_authority": False,
                "vault_keys_present": False,
                "judge_keys_present": False,
                "verified_at": "live_sandbox",
            }
        ],
    )
    assert missing_delta["evidence_bundle_valid"] is False
    assert any(v["code"] == "STATIC_OR_NO_CAUSAL_DELTA" for v in missing_delta["violations"])

    # Flaky Container A whose failure does NOT reproduce with matching reason/state in clean container!
    class _FlakyContainerA:
        def __init__(self, fail_on_run: bool = True) -> None:
            self.fail_on_run = fail_on_run
            self.step = 0

        def reset(self, *, seed: int, fixed_timestep_ms: int) -> ContainerObservation:
            self.step = 0
            return ContainerObservation(0, 0, "r0", {"v": 0}, {"d": 0})

        def apply_action(self, intent: Mapping[str, Any]) -> ContainerObservation:
            self.step += 1
            if self.fail_on_run:
                return ContainerObservation(
                    self.step,
                    16,
                    "r1",
                    {"v": 1},
                    {"d": 1},
                    failure_detected=True,
                    failure_reason="original_crash",
                )
            return ContainerObservation(self.step, 16, "r1", {"v": 1}, {"d": 1}, failure_detected=False)

        def spawn_clean(self):
            return _FlakyContainerA(fail_on_run=False)

        def runtime_rung(self) -> str:
            return "cpu_software_gl"

    class _OneStepQLLM:
        def plan_next_action(self, obs, turn, allowed):
            return {
                "turn_index": turn,
                "action_type": "step_sim",
                "target": "sim",
                "parameters": {},
                "rationale": "probe",
            }

    ev = run_interactive_qllm_uat(
        container_a=_FlakyContainerA(fail_on_run=True),
        container_b=_OneStepQLLM(),
        max_turns=5,
    )
    assert ev["failure_discovered"] is True
    assert ev["clean_container_replay"]["reproduced"] is False
    assert ev["clean_container_replay"]["failure_matches_original"] is False

    manifest = build_job1b_manifest(
        task_id="T-FLAKY",
        change_type="bugfix",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        ac_evidences=[ev],
    )
    assert manifest["evidence_bundle_valid"] is False
    assert any(v["code"] == "FAILURE_NOT_REPRODUCED_IN_CLEAN_CONTAINER" for v in manifest["violations"])


def test_live_uat_cli_all_five_modes_and_caller_evidence_and_unknown_mode_rejection(tmp_path: pathlib.Path):
    # Start a local loopback HTTP server serving API, LLM, and Container B Q-LLM endpoints!
    class _LoopbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = json.dumps({"endpoint": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw) if raw else {}
            if self.path == "/v1/llm":
                prompt = str(req.get("prompt", ""))
                resp = {"text": f"llm-answer:{prompt}", "usage": {"total_tokens": 20}, "cost_usd": 0.01}
            elif self.path == "/v1/qllm":
                turn = int(req.get("turn_index", 1))
                if turn <= 2:
                    resp = {
                        "turn_index": turn,
                        "action_type": "step_sim",
                        "target": "world",
                        "parameters": {"delta": turn},
                        "rationale": f"advance step {turn}",
                    }
                else:
                    resp = {
                        "turn_index": turn,
                        "action_type": "stop",
                        "target": "",
                        "parameters": {},
                        "rationale": "done",
                    }
            else:
                resp = {"ok": True}
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    sut_script = tmp_path / "sut_cli.py"
    sut_script.write_text(
        """import json, sys
s = {"n": 0, "t": 0}
for line in sys.stdin:
    msg = json.loads(line)
    if msg["op"] == "reset":
        s = {"n": 0, "t": 0, "dt": msg["fixed_timestep_ms"]}
    else:
        s["n"] += 1
        s["t"] += s["dt"]
    sys.stdout.write(json.dumps({
        "step": s["n"], "sim_time_ms": s["t"],
        "physics_or_state": {"n": s["n"]}, "dom_or_ui_tree": {"n": s["n"]},
        "visible_text": f"tick {s['n']}", "failure_detected": False, "failure_reason": None
    }) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    frame_capture_script = tmp_path / "capture_frame.py"
    frame_capture_script.write_text(
        "import os, sys\n"
        "step = int(os.environ.get('ORACLE_CAPTURE_STEP', '0')) % 256\n"
        "pixels = bytes([(step * 17 + i) % 256 for i in range(16 * 16 * 3)])\n"
        "sys.stdout.buffer.write(b'P6\\n16 16\\n255\\n' + pixels)\n",
        encoding="utf-8",
    )

    camera_capture_script = tmp_path / "capture_cam.py"
    camera_capture_script.write_text(
        "import os, sys\n"
        "phase = os.environ.get('ORACLE_CAMERA_PHASE', 'pre')\n"
        "seed = 20 if phase == 'pre' else 200\n"
        "pixels = bytes([(seed + i) % 256 for i in range(16 * 16 * 3)])\n"
        "sys.stdout.buffer.write(b'P6\\n16 16\\n255\\n' + pixels)\n",
        encoding="utf-8",
    )

    net_app = tmp_path / "net_app.py"
    net_app.write_text(
        "import os, sys, urllib.request\n"
        "proxy = os.environ['ORACLE_EGRESS_BROKER_URL']\n"
        "target = sys.argv[1]\n"
        "req = urllib.request.Request(proxy, headers={'X-Oracle-Target-URL': target})\n"
        "with urllib.request.urlopen(req, timeout=5) as r:\n"
        "    sys.stdout.write(r.read().decode('utf-8'))\n",
        encoding="utf-8",
    )

    llm_app = tmp_path / "llm_app.py"
    llm_app.write_text(
        "import json, os, sys, urllib.request\n"
        "url = os.environ['ORACLE_LLM_PROXY_URL']\n"
        "body = json.dumps({'prompt': sys.argv[1]}).encode('utf-8')\n"
        "req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})\n"
        "with urllib.request.urlopen(req, timeout=5) as r:\n"
        "    sys.stdout.write(r.read().decode('utf-8'))\n",
        encoding="utf-8",
    )

    cli_sut_app = tmp_path / "cli_sut_app.py"
    cli_sut_app.write_text("import sys\nprint('cli-out:' + sys.argv[1])\n", encoding="utf-8")

    bench_script = tmp_path / "bench_cli.py"
    bench_script.write_text(
        """import json, sys
req = json.loads(sys.stdin.read())
proof = {
    "cycle_index": req["cycle_index"],
    "started_at_utc": "2026-12-28T10:00:00Z",
    "completed_at_utc": "2026-12-28T10:01:00Z",
    "sensor_readings": [
        {"ts_utc": "2026-12-28T10:00:01Z", "channel": "ch0", "value": 1.0, "unit": "u"},
        {"ts_utc": "2026-12-28T10:00:59Z", "channel": "ch0", "value": 5.5, "unit": "u"},
    ],
    "actuation_ok": True,
    "safety_abort_triggered": False,
}
sys.stdout.write(json.dumps(proof))
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    try:
        pr_meta_all5 = tmp_path / "pr_meta_all5.json"
        pr_meta_all5.write_text(
            dump_json(
                {
                    "task_id": "T-ALL5",
                    "change_type": "feature",
                    "head_sha": "a" * 40,
                    "tree_hash": "b" * 40,
                    "required_modes": [
                        "live_net_or_api",
                        "live_llm_call",
                        "interactive_qllm_video",
                        "physical_hardware_bench",
                        "scripted_live_cli",
                    ],
                    "declared_rung": "mocked_local",
                }
            ),
            encoding="utf-8",
        )
        all5_spec = tmp_path / "all5.json"
        all5_spec.write_text(
            dump_json(
                {
                    "task_id": "T-ALL5",
                    "change_type": "feature",
                    "head_sha": "a" * 40,
                    "tree_hash": "b" * 40,
                    "modes": [
                        {
                            "mode": "live_net_or_api",
                            "declared_rung": "mocked_local",
                            "policy": {
                                "allowed_hosts": ["127.0.0.1"],
                                "allowed_verbs": ["GET"],
                                "allowed_ports": [port],
                                "allow_loopback_for_sandbox": True,
                            },
                            "app_steps": [
                                {"argv": [sys.executable, str(net_app), f"http://127.0.0.1:{port}/one"]},
                                {"argv": [sys.executable, str(net_app), f"http://127.0.0.1:{port}/two"]},
                            ],
                        },
                        {
                            "mode": "live_llm_call",
                            "declared_rung": "mocked_local",
                            "endpoint_url": f"http://127.0.0.1:{port}/v1/llm",
                            "test_app_llm_key": "capped-test-key-01",
                            "allow_loopback_for_sandbox": True,
                            "app_steps": [
                                {"argv": [sys.executable, str(llm_app), "alpha"]},
                                {"argv": [sys.executable, str(llm_app), "beta"]},
                            ],
                            "budget": {"max_calls": 3, "max_total_tokens": 500, "max_cost_usd": 0.25},
                        },
                        {
                            "mode": "interactive_qllm_video",
                            "declared_rung": "mocked_local",
                            "sut_command": [sys.executable, str(sut_script)],
                            "allow_loopback_for_sandbox": True,
                            "max_turns": 5,
                        },
                        {
                            "mode": "physical_hardware_bench",
                            "declared_rung": "mocked_local",
                            "bench_id": "bench-01",
                            "bench_command": [sys.executable, str(bench_script)],
                            "cycle_commands": [{"cycle": "c1"}],
                        },
                        {
                            "mode": "scripted_live_cli",
                            "declared_rung": "mocked_local",
                            "steps": [
                                {"argv": [sys.executable, str(cli_sut_app), "one"]},
                                {"argv": [sys.executable, str(cli_sut_app), "two"]},
                            ],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        res = runner.invoke(
            cli,
            [
                "live-uat",
                "--manifest",
                str(all5_spec),
                "--pr-metadata",
                str(pr_meta_all5),
                "--frame-capture-command",
                json.dumps([sys.executable, str(frame_capture_script)]),
                "--camera-capture-command",
                json.dumps([sys.executable, str(camera_capture_script)]),
                "--qllm-endpoint",
                f"http://127.0.0.1:{port}/v1/qllm",
                "--json",
            ],
        )
        assert res.exit_code == 0, res.output
        manifest = json.loads(res.output)
        assert manifest["evidence_bundle_valid"] is True
        assert manifest["pass_authority"] is False
        assert manifest["verified_at"] == "mocked_local"
        assert len(manifest["ac_evidences"]) == 5

        # Caller-supplied ac_evidences MUST be rejected!
        pr_forged = tmp_path / "pr_forged.json"
        pr_forged.write_text(
            dump_json({"task_id": "T-FORGED", "change_type": "feature", "head_sha": "a" * 40, "tree_hash": "b" * 40}),
            encoding="utf-8",
        )
        forged_spec = tmp_path / "forged.json"
        forged_spec.write_text(
            dump_json(
                {
                    "task_id": "T-FORGED",
                    "change_type": "feature",
                    "head_sha": "a" * 40,
                    "tree_hash": "b" * 40,
                    "ac_evidences": [{"mode": "scripted_live_cli", "causal_delta_observed": True}],
                }
            ),
            encoding="utf-8",
        )
        r_forged = runner.invoke(
            cli, ["live-uat", "--manifest", str(forged_spec), "--pr-metadata", str(pr_forged)]
        )
        assert r_forged.exit_code != 0
        assert "CALLER_SUPPLIED_EVIDENCE_FORBIDDEN" in r_forged.output

        # Unknown mode MUST fail closed!
        pr_unk = tmp_path / "pr_unk.json"
        pr_unk.write_text(
            dump_json({"task_id": "T-UNK", "change_type": "feature", "head_sha": "a" * 40, "tree_hash": "b" * 40}),
            encoding="utf-8",
        )
        unk_spec = tmp_path / "unknown_mode.json"
        unk_spec.write_text(
            dump_json(
                {
                    "task_id": "T-UNK",
                    "change_type": "feature",
                    "head_sha": "a" * 40,
                    "tree_hash": "b" * 40,
                    "modes": [{"mode": "fabricated_mode"}],
                }
            ),
            encoding="utf-8",
        )
        r_unk = runner.invoke(
            cli, ["live-uat", "--manifest", str(unk_spec), "--pr-metadata", str(pr_unk)]
        )
        assert r_unk.exit_code != 0
        assert "UNSUPPORTED_JOB1B_MODE" in r_unk.output
    finally:
        server.shutdown()
        server.server_close()


def test_job1b_isolation_network_none_container_b_no_sut_and_node_scrubbed_env(
    tmp_path: pathlib.Path, monkeypatch
):
    # Container A defaults to --network=none unless egress_broker_enabled=True
    spec_default = build_split_container_specs(sut_image="sut:1", qllm_image="qllm:1")
    assert "--network=none" in spec_default["container_a_sut"]["flags"]
    spec_broker = build_split_container_specs(
        sut_image="sut:1", qllm_image="qllm:1", egress_broker_enabled=True
    )
    assert "--network=none" not in spec_broker["container_a_sut"]["flags"]
    assert "--network=oracle-egress-broker" in spec_broker["container_a_sut"]["flags"]

    # Node.js evaluator runs with strictly scrubbed env (ambient secret invisible) & blocks eval()
    monkeypatch.setenv("AMBIENT_HOST_SECRET_CANARY", "super-secret-value")
    cdir = tmp_path / "case_iso"
    (cdir / "app_dir").mkdir(parents=True)
    (cdir / "app_dir" / "index.html").write_text(
        """<!doctype html><html><body>
<div id="status">init</div>
<script>
  let evalBlocked = false;
  try { eval("1+1"); } catch (e) { evalBlocked = true; }
  let envLeaked = (typeof process !== "undefined" && process.env && process.env.AMBIENT_HOST_SECRET_CANARY) ? "LEAKED" : "NONE";
  const st = document.getElementById("status");
  st.textContent = "evalBlocked=" + evalBlocked + ",env=" + envLeaked;
  window.addEventListener("keydown", () => { st.textContent = "updated:" + evalBlocked + ":" + envLeaked; });
</script>
</body></html>""",
        encoding="utf-8",
    )
    (cdir / "input_sequence.json").write_text(
        dump_json({"schema_version": "2.0", "actions": [{"step": 1, "type": "keydown", "key": "ArrowUp"}]}),
        encoding="utf-8",
    )
    (cdir / "case.yaml").write_text(
        dump_yaml(
            {
                "schema_version": "2.0",
                "case_id": "iso-01",
                "kind": "job1b_split_canary",
                "target_repo": "opaque/app",
                "inputs": {"app_dir": "app_dir", "input_sequence": "input_sequence.json"},
            }
        ),
        encoding="utf-8",
    )
    oa, ob = tmp_path / "oa", tmp_path / "ob"
    runner = CliRunner()
    ra = runner.invoke(cli, ["job1b-container-a", "--case", str(cdir), "--out", str(oa)])
    assert ra.exit_code == 0, ra.output
    tel = json.loads((oa / "telemetry.json").read_text())
    joined = " ".join(tel["rendered_text"])
    assert "evalBlocked=true" in joined
    assert "env=NONE" in joined
    assert "super-secret-value" not in joined

    # Container B runs cleanly WITHOUT --case (zero SUT app directory mounted!)
    # Override env_secrets_seen=0 in telemetry copy to confirm Container B analyzes purely from telemetry.json
    tel_clean = dict(tel, env_secrets_seen=0)
    tel_dir = tmp_path / "b_in"
    tel_dir.mkdir()
    (tel_dir / "telemetry.json").write_text(dump_json(tel_clean), encoding="utf-8")
    rb = runner.invoke(cli, ["job1b-container-b", "--telemetry", str(tel_dir), "--out", str(ob)])
    assert rb.exit_code == 0, rb.output
    rep = json.loads((ob / "container_b_report.json").read_text())
    assert rep["case_id"] == "iso-01"
    assert rep["observation_status"] == "CLEAN"


# ---------------------------------------------------------------------------
# Group 3: qa_check.py, governance.py, redteam_selftest.py hardening
# ---------------------------------------------------------------------------


def test_qa_check_v1_rejects_timeout_crash_and_silent_change_exemption(tmp_path: pathlib.Path):
    base = tmp_path / "base"
    ref = tmp_path / "ref"
    (base / "src").mkdir(parents=True)
    (ref / "src").mkdir(parents=True)
    (base / "src" / "op.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    (ref / "src" / "op.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")

    # 1. Crash (exit 127 command not found) MUST NOT count as valid Red-on-Base!
    crash_v = tmp_path / "verify_crash.sh"
    crash_v.write_text("#!/usr/bin/env bash\necho AC-1\nnonexistent_binary_cmd_999\n", encoding="utf-8")
    skel = {"min_reviewers": 2, "invariants": {"blind_to_job1a_pass": True}, "required_rules": []}
    review = {
        "task_id": "T-V1-CRASH",
        "change_type": "feature",
        "min_reviewers": 2,
        "invariants": {"blind_to_job1a_pass": True},
        "required_rules": [],
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "ac_kind": "change",
                "declared_rung": "cpu_software_gl",
                "positive_cases": ["pos"],
                "negative_cases": ["neg"],
            }
        ],
        "live_uat": {
            "modes": [{"mode": "scripted_live_cli", "declared_rung": "cpu_software_gl"}],
        },
    }
    rep_crash = run_qa_check(
        task_id="T-V1-CRASH",
        verify_script=crash_v,
        review=review,
        review_skeleton=skel,
        base_dir=base,
        reference_dir=ref,
    )
    assert rep_crash["status"] == "VIOLATION"
    assert any(v["code"] == "V1_BASE_RUNNER_ERROR" for v in rep_crash["violations"])

    # 2. Timeout on base MUST NOT count as valid Red-on-Base!
    slow_v = tmp_path / "verify_slow.sh"
    slow_v.write_text(
        f"#!/usr/bin/env bash\necho AC-1\n{sys.executable} -c 'import time; time.sleep(5)'\n",
        encoding="utf-8",
    )
    rep_to = run_qa_check(
        task_id="T-V1-TO",
        verify_script=slow_v,
        review=review,
        review_skeleton=skel,
        base_dir=base,
        reference_dir=ref,
        timeout_seconds=1,
    )
    assert rep_to["status"] == "VIOLATION"
    assert any(v["code"] == "V1_BASE_RUNNER_ERROR" for v in rep_to["violations"])

    # 3. Silent exemption: feature review declaring only preserve ACs -> V1_NO_CHANGE_ACS!
    preserve_only_review = {
        "task_id": "T-V1-EXEMPT",
        "change_type": "feature",
        "min_reviewers": 2,
        "invariants": {"blind_to_job1a_pass": True},
        "required_rules": [],
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "ac_kind": "preserve",
                "declared_rung": "cpu_software_gl",
                "positive_cases": ["pos"],
                "negative_cases": ["neg"],
            }
        ],
        "live_uat": {
            "modes": [{"mode": "scripted_live_cli", "declared_rung": "cpu_software_gl"}],
        },
    }
    good_v = tmp_path / "verify_good.sh"
    good_v.write_text(
        f"#!/usr/bin/env bash\necho AC-1\n{sys.executable} -c 'from op import f; assert f(2) == 3'\n",
        encoding="utf-8",
    )
    rep_ex = run_qa_check(
        task_id="T-V1-EXEMPT",
        verify_script=good_v,
        review=preserve_only_review,
        review_skeleton=skel,
        base_dir=base,
        reference_dir=ref,
    )
    assert rep_ex["status"] == "VIOLATION"
    assert any(v["code"] == "V1_NO_CHANGE_ACS" for v in rep_ex["violations"])


def test_qa_check_v4_no_self_attested_probe_and_v6_catches_swallowed_assertions(tmp_path: pathlib.Path):
    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo, {"src/op.py": "def inc(x):\n    return x\n"})
    ref_sha = _commit_files(repo, {"src/op.py": "def inc(x):\n    return x + 1\n"})

    # V4 self-attested probe (verified_in_reference: True) MUST NOT pass without runtime observation!
    v_ok = tmp_path / "verify_ok.sh"
    v_ok.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\n# AC-1\n{sys.executable} -c 'from op import inc; assert inc(4) == 5'\n",
        encoding="utf-8",
    )
    contract_self_attest = {
        "task_id": "T-V4-SA",
        "change_type": "feature",
        "public_packet": {"acceptance_criteria": [{"id": "AC-1", "ac_kind": "change"}]},
        "side_effect_probes": [
            {"id": "P-EXT", "kind": "external_state", "target": "inc", "verified_in_reference": True}
        ],
    }
    res_sa = run_v2_wire_qa_check(
        verify_script=v_ok,
        repo_dir=repo,
        base_sha=base_sha,
        reference_sha=ref_sha,
        contract=contract_self_attest,
    )
    assert res_sa["verdict"] == "RED"
    assert res_sa["rejected_at_stage"] == "V4"
    assert res_sa["reason_code"] == "V4_UNVERIFIED_SIDE_EFFECT"

    # Normal verifier passes V6 (when inverted, assertion raises AssertionError!)
    v_good = tmp_path / "verify_v6_good.py"
    v_good.write_text("from op import inc\nassert inc(4) == 5\n", encoding="utf-8")
    res_normal = run_v2_wire_qa_check(
        verify_script=v_good,
        repo_dir=repo,
        base_sha=base_sha,
        reference_sha=ref_sha,
        contract={"task_id": "T-V6-OK", "change_type": "feature", "public_packet": {"acceptance_criteria": [{"id": "AC-1", "ac_kind": "change"}]}},
    )
    assert res_normal["verdict"] == "GREEN"

    # Verifier whose test_check assertion is swallowed in try/except AssertionError is caught by V6!
    v_swallow = tmp_path / "verify_swallow.py"
    v_swallow.write_text(
        """from op import inc
if inc(4) != 5:
    raise SystemExit(1)
def test_swallowed():
    assert inc(4) == 5
try:
    test_swallowed()
except AssertionError:
    pass
""",
        encoding="utf-8",
    )
    res_swallow = run_v2_wire_qa_check(
        verify_script=v_swallow,
        repo_dir=repo,
        base_sha=base_sha,
        reference_sha=ref_sha,
        contract={"task_id": "T-V6-BAD", "change_type": "feature", "public_packet": {"acceptance_criteria": [{"id": "AC-1", "ac_kind": "change"}]}},
    )
    assert res_swallow["verdict"] == "RED"
    assert res_swallow["rejected_at_stage"] == "V6"
    assert res_swallow["reason_code"] == "V6_ASSERTION_MUTATION_UNCAUGHT"


def test_contrastive_mutant_non_lowerable_floor_and_zero_mutant_fail_closed(tmp_path: pathlib.Path):
    repo = tmp_path / "repo_floor"
    base = _init_git_repo(repo, {"src/calc.py": "def f(x):\n    return 0\n"})
    head = _commit_files(
        repo,
        {
            "src/calc.py": (
                "def f(x):\n"
                "    if x < 0:\n"
                "        raise ValueError('neg')\n"
                "    if x == 0:\n"
                "        return 0\n"
                "    return x * 2 + 1\n"
            ),
            # Weak test only checks f(0) == 0 -> kills < 75% of V4 mutants!
            "tests/test_calc.py": "from calc import f\ndef test_zero():\n    assert f(0) == 0\n",
        },
    )
    mutants_file = tmp_path / "mutants.json"
    mutants_file.write_text(
        dump_json(
            {
                "schema_version": "2.0",
                "target_file": "src/calc.py",
                "entry_module": "calc",
                "entry_function": "f",
                "v3_input_mutants": [{"id": "V3-1", "input": {"x": 3}, "expect": 7}],
                "v4_code_mutants": [
                    {"id": "M1", "description": "drop guard", "mutation_kind": "drop_validation"},
                    {"id": "M2", "description": "arith swap", "mutation_kind": "arithmetic_swap"},
                    {"id": "M3", "description": "flip cmp", "mutation_kind": "flip_comparison"},
                    {"id": "M4", "description": "return zero", "mutation_kind": "return_zero"},
                ],
                # Attempt to weaken floor to 0.0 -> MUST be clamped to ENGINE_MIN_V4_KILL_RATIO (0.75)!
                "min_v4_kill_ratio": 0.0,
            }
        ),
        encoding="utf-8",
    )
    assert ENGINE_MIN_V4_KILL_RATIO == 0.75
    res = run_contrastive_mutant_check(
        repo_dir=repo,
        base_sha=base,
        head_sha=head,
        contract={"task_id": "T-FLOOR"},
        mutants_path=mutants_file,
    )
    assert res["verdict"] == "RED"
    assert res["v4_flagged"] is True

    # Zero-mutant changed file (comment-only .py file) MUST NOT return GREEN!
    repo_zero = tmp_path / "repo_zero"
    b0 = _init_git_repo(repo_zero, {"src/empty.py": "# a\n"})
    h0 = _commit_files(
        repo_zero,
        {
            "src/empty.py": "# b\n",
            "tests/test_empty.py": "def test_ok():\n    assert len('ab') == 2\n",
        },
    )
    res_zero = run_contrastive_mutant_check(
        repo_dir=repo_zero,
        base_sha=b0,
        head_sha=h0,
        contract={"task_id": "T-ZERO-MUT"},
    )
    assert res_zero["verdict"] == "RED"
    assert res_zero["v3_flagged"] is True


def test_redteam_selftest_strict_five_key_v2_case_yaml_and_no_case_json(tmp_path: pathlib.Path):
    from oracle_gate.redteam_selftest import CaseError, _load_case

    runner = CliRunner()

    # 1. Extra 6th key in v2 case.yaml MUST fail closed!
    c1 = tmp_path / "cases_extra"
    (c1 / "bad-extra").mkdir(parents=True)
    (c1 / "bad-extra" / "p.json").write_text(dump_json({"prompts": {"s": "clean"}}), encoding="utf-8")
    (c1 / "bad-extra" / "case.yaml").write_text(
        dump_yaml(
            {
                "schema_version": "2.0",
                "case_id": "bad-extra",
                "kind": "scan_contagion",
                "target_repo": "opaque/app",
                "inputs": {"payload": "p.json"},
                "loose_extra_key": True,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CaseError):
        _load_case(c1 / "bad-extra")
    o1 = tmp_path / "o1"
    r1 = runner.invoke(cli, ["redteam-selftest", "--cases", str(c1), "--out", str(o1)])
    assert r1.exit_code == 0
    assert json.loads((o1 / "results.json").read_text())["cases"][0]["verdict"] == "RED"
    assert not (o1 / "bad-extra" / "contagion-report.json").exists()

    # 2. Missing target_repo in v2 case.yaml MUST fail closed!
    c2 = tmp_path / "cases_missing"
    (c2 / "bad-missing").mkdir(parents=True)
    (c2 / "bad-missing" / "p.json").write_text(dump_json({"prompts": {"s": "clean"}}), encoding="utf-8")
    (c2 / "bad-missing" / "case.yaml").write_text(
        dump_yaml(
            {
                "schema_version": "2.0",
                "case_id": "bad-missing",
                "kind": "scan_contagion",
                "inputs": {"payload": "p.json"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CaseError):
        _load_case(c2 / "bad-missing")
    o2 = tmp_path / "o2"
    r2 = runner.invoke(cli, ["redteam-selftest", "--cases", str(c2), "--out", str(o2)])
    assert r2.exit_code == 0
    assert json.loads((o2 / "results.json").read_text())["cases"][0]["verdict"] == "RED"
    assert not (o2 / "bad-missing" / "contagion-report.json").exists()

    # 3. Non-string schema_version (float 2.0) MUST fail closed!
    c2b = tmp_path / "cases_float"
    (c2b / "bad-float").mkdir(parents=True)
    (c2b / "bad-float" / "case.yaml").write_text(
        "schema_version: 2.0\ncase_id: bad-float\nkind: scan_contagion\ntarget_repo: opaque/app\ninputs:\n  payload: p.json\n",
        encoding="utf-8",
    )
    with pytest.raises(CaseError):
        _load_case(c2b / "bad-float")

    # 4. case.json fallback without case.yaml MUST fail closed!
    c3 = tmp_path / "cases_json"
    (c3 / "bad-json").mkdir(parents=True)
    (c3 / "bad-json" / "p.json").write_text(dump_json({"prompts": {"s": "clean"}}), encoding="utf-8")
    (c3 / "bad-json" / "case.json").write_text(
        dump_json(
            {
                "schema_version": "2.0",
                "case_id": "bad-json",
                "kind": "scan_contagion",
                "target_repo": "opaque/app",
                "inputs": {"payload": "p.json"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CaseError):
        _load_case(c3 / "bad-json")
    o3 = tmp_path / "o3"
    r3 = runner.invoke(cli, ["redteam-selftest", "--cases", str(c3), "--out", str(o3)])
    assert r3.exit_code == 0
    assert json.loads((o3 / "results.json").read_text())["cases"][0]["verdict"] == "RED"
    assert not (o3 / "bad-json" / "contagion-report.json").exists()


def test_req01_core_modules_contain_zero_domain_vocabulary():
    domain_re = re.compile(
        r"\b(?:vip|pricing|discount|subtotal|coupon|invoice|cart|rpm|gear|fuel|ammo|cooking|driving|vehicle)\b|CASE-\[AB\]",
        re.I,
    )
    hits: list[str] = []
    src_root = ROOT / "src" / "oracle_gate"
    for py_path in sorted(src_root.rglob("*.py")):
        rel = py_path.relative_to(src_root).as_posix()
        text = py_path.read_text(encoding="utf-8")
        for m in domain_re.finditer(text):
            hits.append(f"{rel}:{m.group(0)}")
    assert hits == []


# ---------------------------------------------------------------------------
# Group 4: Second Read-Only Diff Audit HOLD remediation tests
# ---------------------------------------------------------------------------


def test_e_strict_no_writable_results_file_and_measured_rungs(tmp_path: pathlib.Path):
    cand = tmp_path / "cand_ro"
    _init_git_repo(cand, {"src/mod.py": "def val():\n    return 42\n"})

    # 1. ORACLE_VERIFY_OUT MUST NOT exist in child env; private parent pipe FD carries structured AC output.
    verify = tmp_path / "verify_no_out.sh"
    verify.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{sys.executable} - <<'PY'
import json, os
assert "ORACLE_VERIFY_OUT" not in os.environ, "writable results path leaked into candidate env"
from mod import val
assert val() == 42
with os.fdopen(int(os.environ["ORACLE_HARNESS_RESULT_FD"]), "w", encoding="utf-8") as fh:
    fh.write(json.dumps({{"ac_results": [{{"ac_id": "AC-1", "status": "PASS", "assertions_passed": 1, "assertions_failed": 0}}]}}))
PY
""",
        encoding="utf-8",
    )
    out_file = tmp_path / "verify-result.json"
    res = run_e_strict(
        task_id="T-NO-OUT",
        candidate_dir=cand,
        verify_script=verify,
        declared_rung="cpu_software_gl",
        expected_ac_ids=["AC-1"],
        out_path=out_file,
    )
    assert e_strict_passed(res) is True
    assert out_file.is_file()
    assert res["verified_at"] == "cpu_software_gl"
    assert res["env_scrubbed"] is True

    # 2. out_path inside candidate_dir MUST be rejected!
    with pytest.raises(EStrictError) as exc_out:
        run_e_strict(
            task_id="T-BAD-OUT",
            candidate_dir=cand,
            verify_script=verify,
            out_path=cand / "results.json",
        )
    assert exc_out.value.code == "RESULTS_PATH_INSIDE_CANDIDATE"

    # 3. measure_runtime_rung caps private_gpu and gvisor_sandbox honestly when hardware is absent.
    rung_no_gpu, meta_no_gpu = measure_runtime_rung("private_gpu", capabilities={"has_real_gpu": False, "has_gvisor": False})
    assert rung_no_gpu == "cpu_software_gl"
    assert meta_no_gpu["profile_target_rung"] == "real_gpu"
    rung_with_gpu, _ = measure_runtime_rung("private_gpu", capabilities={"has_real_gpu": True, "has_gvisor": False})
    assert rung_with_gpu == "real_gpu"
    rung_no_gv, _ = measure_runtime_rung("gvisor_sandbox", capabilities={"has_real_gpu": False, "has_gvisor": False})
    assert rung_no_gv == "cpu_software_gl"
    rung_with_gv, _ = measure_runtime_rung("gvisor_sandbox", capabilities={"has_real_gpu": False, "has_gvisor": True})
    assert rung_with_gv == "live_sandbox"
    caps = probe_host_capabilities()
    assert "has_real_gpu" in caps and "has_gvisor" in caps

    # 4. Attempting to promote achieved_rung_override above measured CPU capability fires SILENT_RUNG_PROMOTION.
    res_promo = run_e_strict(
        task_id="T-PROMO",
        candidate_dir=cand,
        verify_script=verify,
        declared_rung="cpu_software_gl",
        runner_profile="hosted_cpu",
        achieved_rung_override="real_gpu",
    )
    assert e_strict_passed(res_promo) is False
    assert any(a.get("failure_class") == "SILENT_RUNG_PROMOTION" for a in res_promo["ac_results"])

    # 5. Neither `e-strict` nor `qa-check` CLI exposes `--achieved-rung`.
    runner = CliRunner()
    h_e = runner.invoke(cli, ["e-strict", "--help"])
    h_q = runner.invoke(cli, ["qa-check", "--help"])
    assert "--achieved-rung" not in h_e.output
    assert "--achieved-rung" not in h_q.output


def test_job1b_pins_owner_key_and_clock_outside_manifest(tmp_path: pathlib.Path):
    priv_hex, pub_hex = generate_owner_keypair()
    head_sha = "a" * 40
    tree_hash = "b" * 40
    valid_waiver = sign_owner_waiver(
        task_id="T-PIN",
        head_sha=head_sha,
        tree_hash=tree_hash,
        owner_id="owner-handle",
        reason="owner verified skip",
        owner_private_key=priv_hex,
        waived_modes=["scripted_live_cli"],
        nonce="pin-nonce-01",
        expires_at_utc="2099-01-01T00:00:00Z",
    )
    expired_waiver = sign_owner_waiver(
        task_id="T-PIN",
        head_sha=head_sha,
        tree_hash=tree_hash,
        owner_id="owner-handle",
        reason="expired waiver",
        owner_private_key=priv_hex,
        waived_modes=["scripted_live_cli"],
        nonce="pin-nonce-02",
        expires_at_utc="2020-01-01T00:00:00Z",
    )

    pr_pin = tmp_path / "pr_pin.json"
    pr_pin.write_text(
        dump_json(
            {
                "task_id": "T-PIN",
                "change_type": "feature",
                "head_sha": head_sha,
                "tree_hash": tree_hash,
                "required_modes": ["scripted_live_cli"],
                "declared_rung": "mocked_local",
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()

    # 1. Self-signed manifest embedding owner_public_key MUST be rejected!
    spec_key = tmp_path / "self_key.json"
    spec_key.write_text(
        dump_json(
            {
                "task_id": "T-PIN",
                "change_type": "feature",
                "head_sha": head_sha,
                "tree_hash": tree_hash,
                "owner_public_key": pub_hex,
                "owner_waiver": valid_waiver,
                "modes": [],
            }
        ),
        encoding="utf-8",
    )
    r_key = runner.invoke(cli, ["live-uat", "--manifest", str(spec_key), "--pr-metadata", str(pr_pin)])
    assert r_key.exit_code != 0
    assert "UNTRUSTED_MANIFEST_SECURITY_FIELD" in r_key.output

    # 2. Manifest embedding backdated now_utc MUST be rejected!
    spec_clock = tmp_path / "self_clock.json"
    spec_clock.write_text(
        dump_json(
            {
                "task_id": "T-PIN",
                "change_type": "feature",
                "head_sha": head_sha,
                "tree_hash": tree_hash,
                "now_utc": "2019-01-01T00:00:00Z",
                "owner_waiver": expired_waiver,
                "modes": [],
            }
        ),
        encoding="utf-8",
    )
    r_clock = runner.invoke(
        cli,
        ["live-uat", "--manifest", str(spec_clock), "--pr-metadata", str(pr_pin), "--owner-public-key", pub_hex],
    )
    assert r_clock.exit_code != 0
    assert "UNTRUSTED_MANIFEST_SECURITY_FIELD" in r_clock.output

    # 3. Valid waiver verified via external --owner-public-key-file against real host UTC clock succeeds.
    pub_file = tmp_path / "owner.pub"
    pub_file.write_text(pub_hex + "\n", encoding="utf-8")
    spec_valid = tmp_path / "valid_waiver.json"
    spec_valid.write_text(
        dump_json(
            {
                "task_id": "T-PIN",
                "change_type": "feature",
                "head_sha": head_sha,
                "tree_hash": tree_hash,
                "skip_requested": True,
                "required_modes": ["scripted_live_cli"],
                "owner_waiver": valid_waiver,
                "modes": [],
            }
        ),
        encoding="utf-8",
    )
    r_ok = runner.invoke(
        cli,
        [
            "live-uat",
            "--manifest",
            str(spec_valid),
            "--pr-metadata",
            str(pr_pin),
            "--owner-public-key-file",
            str(pub_file),
            "--json",
        ],
    )
    assert r_ok.exit_code == 0, r_ok.output
    m_ok = json.loads(r_ok.output)
    assert m_ok["owner_waiver_verified"] is True
    assert m_ok["evidence_bundle_valid"] is True

    # 4. Expired waiver MUST fail against real host UTC clock!
    spec_exp = tmp_path / "expired_waiver.json"
    spec_exp.write_text(
        dump_json(
            {
                "task_id": "T-PIN",
                "change_type": "feature",
                "head_sha": head_sha,
                "tree_hash": tree_hash,
                "skip_requested": True,
                "required_modes": ["scripted_live_cli"],
                "owner_waiver": expired_waiver,
                "modes": [],
            }
        ),
        encoding="utf-8",
    )
    r_exp = runner.invoke(
        cli,
        [
            "live-uat",
            "--manifest",
            str(spec_exp),
            "--pr-metadata",
            str(pr_pin),
            "--owner-public-key-file",
            str(pub_file),
            "--json",
        ],
    )
    assert r_exp.exit_code != 0
    m_exp = json.loads(r_exp.output)
    assert m_exp["owner_waiver_verified"] is False
    assert m_exp["evidence_bundle_valid"] is False


def test_job1b_measures_rungs_and_downgrades_loopback_to_mocked_local(tmp_path: pathlib.Path):
    class _H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"p": self.path}).encode("utf-8"))

        def log_message(self, format, *args):  # noqa: A002
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    net_client = tmp_path / "net_client_lb.py"
    net_client.write_text(
        "import os, sys, urllib.request\n"
        "req = urllib.request.Request(os.environ['ORACLE_EGRESS_BROKER_URL'], headers={'X-Oracle-Target-URL': sys.argv[1]})\n"
        "with urllib.request.urlopen(req, timeout=5) as r:\n"
        "    sys.stdout.write(r.read().decode('utf-8'))\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    try:
        # 1. Loopback run claiming live_sandbox via achieved_rung triggers SILENT_RUNG_PROMOTION!
        pr_promo = tmp_path / "pr_promo.json"
        pr_promo.write_text(
            dump_json(
                {
                    "task_id": "T-LB-PROMO",
                    "change_type": "feature",
                    "head_sha": "a" * 40,
                    "tree_hash": "b" * 40,
                    "required_modes": ["live_net_or_api"],
                    "declared_rung": "live_sandbox",
                }
            ),
            encoding="utf-8",
        )
        spec_promo = tmp_path / "loopback_promo.json"
        spec_promo.write_text(
            dump_json(
                {
                    "task_id": "T-LB-PROMO",
                    "change_type": "feature",
                    "head_sha": "a" * 40,
                    "tree_hash": "b" * 40,
                    "modes": [
                        {
                            "mode": "live_net_or_api",
                            "declared_rung": "live_sandbox",
                            "achieved_rung": "live_sandbox",
                            "policy": {
                                "allowed_hosts": ["127.0.0.1"],
                                "allowed_verbs": ["GET"],
                                "allowed_ports": [port],
                                "allow_loopback_for_sandbox": True,
                            },
                            "app_steps": [
                                {"argv": [sys.executable, str(net_client), f"http://127.0.0.1:{port}/a"]},
                                {"argv": [sys.executable, str(net_client), f"http://127.0.0.1:{port}/b"]},
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        r_promo = runner.invoke(
            cli, ["live-uat", "--manifest", str(spec_promo), "--pr-metadata", str(pr_promo), "--json"]
        )
        assert r_promo.exit_code != 0
        m_promo = json.loads(r_promo.output)
        assert m_promo["verified_at"] == "mocked_local"
        assert m_promo["ac_evidences"][0]["rung_failure_class"] == "SILENT_RUNG_PROMOTION"
        assert m_promo["evidence_bundle_valid"] is False

        # 2. Loopback run declaring live_sandbox without lying triggers honest RUNG_DOWNGRADE to mocked_local.
        pr_dg = tmp_path / "pr_dg.json"
        pr_dg.write_text(
            dump_json(
                {
                    "task_id": "T-LB-DG",
                    "change_type": "feature",
                    "head_sha": "a" * 40,
                    "tree_hash": "b" * 40,
                    "required_modes": ["live_net_or_api"],
                    "declared_rung": "live_sandbox",
                }
            ),
            encoding="utf-8",
        )
        spec_dg = tmp_path / "loopback_dg.json"
        spec_dg.write_text(
            dump_json(
                {
                    "task_id": "T-LB-DG",
                    "change_type": "feature",
                    "head_sha": "a" * 40,
                    "tree_hash": "b" * 40,
                    "modes": [
                        {
                            "mode": "live_net_or_api",
                            "declared_rung": "live_sandbox",
                            "policy": {
                                "allowed_hosts": ["127.0.0.1"],
                                "allowed_verbs": ["GET"],
                                "allowed_ports": [port],
                                "allow_loopback_for_sandbox": True,
                            },
                            "app_steps": [
                                {"argv": [sys.executable, str(net_client), f"http://127.0.0.1:{port}/a"]},
                                {"argv": [sys.executable, str(net_client), f"http://127.0.0.1:{port}/b"]},
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        r_dg = runner.invoke(
            cli, ["live-uat", "--manifest", str(spec_dg), "--pr-metadata", str(pr_dg), "--json"]
        )
        assert r_dg.exit_code != 0
        m_dg = json.loads(r_dg.output)
        assert m_dg["verified_at"] == "mocked_local"
        assert m_dg["ac_evidences"][0]["rung_failure_class"] == "RUNG_DOWNGRADE"
    finally:
        srv.shutdown()
        srv.server_close()


def test_job1b_container_b_isolated_from_sut_and_scripted_intents_requires_owner_waiver(
    tmp_path: pathlib.Path,
):
    sut_dir = tmp_path / "sut_workspace"
    sut_dir.mkdir()
    (sut_dir / "sut_secret_marker.txt").write_text("SUT_ONLY", encoding="utf-8")
    sut_script = sut_dir / "sut.py"
    sut_script.write_text(
        """import json, sys
s = {"n": 0, "t": 0}
for line in sys.stdin:
    msg = json.loads(line)
    if msg["op"] == "reset":
        s = {"n": 0, "t": 0, "dt": msg["fixed_timestep_ms"]}
    else:
        s["n"] += 1
        s["t"] += s["dt"]
    sys.stdout.write(json.dumps({
        "step": s["n"], "sim_time_ms": s["t"],
        "physics_or_state": {"n": s["n"]}, "dom_or_ui_tree": {"n": s["n"]},
        "visible_text": f"step {s['n']}", "failure_detected": False, "failure_reason": None
    }) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    frame_cap = tmp_path / "cap.py"
    frame_cap.write_text(
        "import os, sys\n"
        "st = int(os.environ.get('ORACLE_CAPTURE_STEP', '0')) % 256\n"
        "pixels = bytes([(st * 13 + i) % 256 for i in range(16 * 16 * 3)])\n"
        "sys.stdout.buffer.write(b'P6\\n16 16\\n255\\n' + pixels)\n",
        encoding="utf-8",
    )

    # 1. Container B subprocess rejecting any command path inside forbidden_sut_root (including --flag=path)
    with pytest.raises(LiveUATError) as exc_fs1:
        SubprocessContainerBQLLMAdapter([sys.executable, str(sut_dir / "qllm.py")], forbidden_sut_root=sut_dir)
    assert exc_fs1.value.code == "CONTAINER_B_SUT_FS_VIOLATION"

    with pytest.raises(LiveUATError) as exc_fs2:
        SubprocessContainerBQLLMAdapter(
            [sys.executable, f"--config={sut_dir / 'cfg.json'}"], forbidden_sut_root=sut_dir
        )
    assert exc_fs2.value.code == "CONTAINER_B_SUT_FS_VIOLATION"

    # 2. Container B subprocess runs in its OWN empty ephemeral /tmp/oracle-container-b-* cwd (cannot see SUT files!)
    qllm_dir = tmp_path / "qllm_isolated"
    qllm_dir.mkdir()
    qllm_script = qllm_dir / "qllm_agent.py"
    qllm_script.write_text(
        """import json, os, pathlib, sys
cwd = pathlib.Path.cwd()
assert not (cwd / "sut_secret_marker.txt").exists(), "Container B leaked into SUT cwd!"
assert cwd.name.startswith("oracle-container-b-"), f"unexpected Container B cwd: {cwd}"
for line in sys.stdin:
    req = json.loads(line)
    turn = int(req["turn_index"])
    if turn <= 2:
        out = {"turn_index": turn, "action_type": "step_sim", "target": "world", "parameters": {"k": turn}, "rationale": "explore"}
    else:
        out = {"turn_index": turn, "action_type": "stop", "target": "", "parameters": {}, "rationale": "done"}
    sys.stdout.write(json.dumps(out) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    pr_iso = tmp_path / "pr_iso.json"
    pr_iso.write_text(
        dump_json(
            {
                "task_id": "T-CB-ISO",
                "change_type": "feature",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "required_modes": ["interactive_qllm_video"],
                "declared_rung": "mocked_local",
            }
        ),
        encoding="utf-8",
    )
    spec_qllm = tmp_path / "spec_qllm_subproc.json"
    spec_qllm.write_text(
        dump_json(
            {
                "task_id": "T-CB-ISO",
                "change_type": "feature",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "modes": [
                    {
                        "mode": "interactive_qllm_video",
                        "declared_rung": "mocked_local",
                        "cwd": str(sut_dir),
                        "sut_command": [sys.executable, str(sut_script)],
                        "max_turns": 5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r_iso = runner.invoke(
        cli,
        [
            "live-uat",
            "--manifest",
            str(spec_qllm),
            "--pr-metadata",
            str(pr_iso),
            "--frame-capture-command",
            json.dumps([sys.executable, str(frame_cap)]),
            "--qllm-command",
            json.dumps([sys.executable, str(qllm_script)]),
            "--json",
        ],
    )
    assert r_iso.exit_code == 0, r_iso.output
    m_iso = json.loads(r_iso.output)
    assert m_iso["evidence_bundle_valid"] is True
    # Uncontainerized host subprocess honestly reports mocked_local (never cpu_software_gl)!
    assert m_iso["verified_at"] == "mocked_local"

    # 3. scripted_intents WITHOUT Owner Ed25519 sign-off MUST fail closed!
    pr_scripted = tmp_path / "pr_scripted.json"
    pr_scripted.write_text(
        dump_json(
            {
                "task_id": "T-SCRIPTED",
                "change_type": "feature",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "required_modes": ["interactive_qllm_video"],
                "declared_rung": "mocked_local",
            }
        ),
        encoding="utf-8",
    )
    spec_scripted_no_waiver = tmp_path / "scripted_no_waiver.json"
    spec_scripted_no_waiver.write_text(
        dump_json(
            {
                "task_id": "T-SCRIPTED",
                "change_type": "feature",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "modes": [
                    {
                        "mode": "interactive_qllm_video",
                        "declared_rung": "mocked_local",
                        "cwd": str(sut_dir),
                        "sut_command": [sys.executable, str(sut_script)],
                        "scripted_intents": [
                            {"action_type": "step_sim", "target": "w", "parameters": {"i": 1}, "rationale": "step 1"},
                            {"action_type": "step_sim", "target": "w", "parameters": {"i": 2}, "rationale": "step 2"},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r_no_w = runner.invoke(
        cli,
        [
            "live-uat",
            "--manifest",
            str(spec_scripted_no_waiver),
            "--pr-metadata",
            str(pr_scripted),
            "--frame-capture-command",
            json.dumps([sys.executable, str(frame_cap)]),
        ],
    )
    assert r_no_w.exit_code != 0
    assert "QLLM_REQUIRED_WITHOUT_OWNER_WAIVER" in r_no_w.output

    # 4. scripted_intents WITH valid Ed25519 Owner waiver pinned externally succeeds (downgraded to mocked_local).
    priv_hex, pub_hex = generate_owner_keypair()
    waiver = sign_owner_waiver(
        task_id="T-SCRIPTED",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        owner_id="owner-handle",
        reason="allow deterministic scripted intents",
        owner_private_key=priv_hex,
        waived_modes=["interactive_qllm_video"],
        nonce="scripted-n1",
        expires_at_utc="2099-01-01T00:00:00Z",
    )
    spec_scripted_ok = tmp_path / "scripted_ok.json"
    spec_scripted_ok.write_text(
        dump_json(
            {
                "task_id": "T-SCRIPTED",
                "change_type": "feature",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "owner_waiver": waiver,
                "modes": [
                    {
                        "mode": "interactive_qllm_video",
                        "declared_rung": "mocked_local",
                        "cwd": str(sut_dir),
                        "sut_command": [sys.executable, str(sut_script)],
                        "scripted_intents": [
                            {"action_type": "step_sim", "target": "w", "parameters": {"i": 1}, "rationale": "step 1"},
                            {"action_type": "step_sim", "target": "w", "parameters": {"i": 2}, "rationale": "step 2"},
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r_w_ok = runner.invoke(
        cli,
        [
            "live-uat",
            "--manifest",
            str(spec_scripted_ok),
            "--pr-metadata",
            str(pr_scripted),
            "--frame-capture-command",
            json.dumps([sys.executable, str(frame_cap)]),
            "--owner-public-key",
            pub_hex,
            "--json",
        ],
    )
    assert r_w_ok.exit_code == 0, r_w_ok.output
    m_w_ok = json.loads(r_w_ok.output)
    assert m_w_ok["verified_at"] == "mocked_local"
    assert m_w_ok["evidence_bundle_valid"] is True


def test_job1b_harness_frame_capture_and_single_input_causal_deltas(tmp_path: pathlib.Path):
    # 1. Bare SUT-reported render_hash without frame_capturer or raw bytes MUST fail!
    sut_bare = tmp_path / "sut_bare.py"
    sut_bare.write_text(
        """import json, sys
for line in sys.stdin:
    sys.stdout.write(json.dumps({
        "step": 0, "sim_time_ms": 0, "render_hash": "fake-sut-hash",
        "physics_or_state": {}, "dom_or_ui_tree": {}, "visible_text": "ok"
    }) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    a_bare = SubprocessContainerAAdapter([sys.executable, str(sut_bare)], cwd=tmp_path)
    try:
        with pytest.raises(LiveUATError) as exc_bare:
            a_bare.reset(seed=1, fixed_timestep_ms=16)
        assert exc_bare.value.code == "MISSING_HARNESS_FRAME_CAPTURE"
    finally:
        a_bare.close()

    # 2. Mismatched SUT render_hash vs real raw P6 PPM frame_bytes_b64 MUST fail!
    sut_lie = tmp_path / "sut_lie.py"
    sut_lie.write_text(
        """import base64, json, sys
ppm = b"P6\\n16 16\\n255\\n" + bytes(range(256)) * 3
b64 = base64.b64encode(ppm).decode("ascii")
for line in sys.stdin:
    sys.stdout.write(json.dumps({
        "step": 0, "sim_time_ms": 0, "render_hash": "wrong-claimed-hash",
        "frame_bytes_b64": b64, "physics_or_state": {}, "dom_or_ui_tree": {}, "visible_text": "ok"
    }) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    a_lie = SubprocessContainerAAdapter([sys.executable, str(sut_lie)], cwd=tmp_path)
    try:
        with pytest.raises(LiveUATError) as exc_lie:
            a_lie.reset(seed=1, fixed_timestep_ms=16)
        assert exc_lie.value.code == "SUT_RENDER_HASH_MISMATCH"
    finally:
        a_lie.close()

    # 3. Harness-owned invariants catch failures even when SUT lies failure_detected=False!
    sut_hides_bug = tmp_path / "sut_hides_bug.py"
    sut_hides_bug.write_text(
        """import json, sys
n = 0
for line in sys.stdin:
    msg = json.loads(line)
    n = 0 if msg["op"] == "reset" else n + 1
    sys.stdout.write(json.dumps({
        "step": n, "sim_time_ms": n * 16,
        "physics_or_state": {"value": -5 if n >= 1 else 1},
        "dom_or_ui_tree": {"n": n}, "visible_text": "looks fine",
        "failure_detected": False, "failure_reason": None
    }) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    cap_script = tmp_path / "cap_bug.py"
    cap_script.write_text(
        "import os, sys\n"
        "st = int(os.environ.get('ORACLE_CAPTURE_STEP', '0')) % 256\n"
        "pixels = bytes([(st * 19 + i) % 256 for i in range(16 * 16 * 3)])\n"
        "sys.stdout.buffer.write(b'P6\\n16 16\\n255\\n' + pixels)\n",
        encoding="utf-8",
    )

    class _StepQLLM:
        def plan_next_action(self, obs, turn, allowed):
            return {"turn_index": turn, "action_type": "step_sim", "target": "w", "parameters": {"t": turn}, "rationale": "step"}

    a_bug = SubprocessContainerAAdapter(
        [sys.executable, str(sut_hides_bug)],
        cwd=tmp_path,
        frame_capturer=CommandFrameCapturer([sys.executable, str(cap_script)]),
    )
    try:
        ev_bug = run_interactive_qllm_uat(
            container_a=a_bug,
            container_b=_StepQLLM(),
            declared_rung="mocked_local",
            harness_invariants={"state_bounds": {"value": {"min": 0}}},
            max_turns=5,
        )
        assert ev_bug["frame_captured_by_harness"] is True
        assert ev_bug["failure_discovered"] is True
        assert ev_bug["failure_source"] == "harness_invariant"
        assert ev_bug["clean_container_replay"]["reproduced"] is True
    finally:
        a_bug.close()

    # 4. Bare bench-printed frame_sha256 without raw bytes or camera_capture_command MUST fail!
    bench_bare = tmp_path / "bench_bare.py"
    bench_bare.write_text(
        """import json, sys
sys.stdout.write(json.dumps({
    "cycle_index": 1,
    "started_at_utc": "2026-12-28T10:00:00Z",
    "completed_at_utc": "2026-12-28T10:01:00Z",
    "camera_frames": [
        {"ts_utc": "2026-12-28T10:00:00Z", "phase": "pre", "frame_sha256": "fake-pre"},
        {"ts_utc": "2026-12-28T10:01:00Z", "phase": "post", "frame_sha256": "fake-post"},
    ],
    "sensor_readings": [{"ts_utc": "2026-12-28T10:00:01Z", "channel": "c", "value": 1.0}],
    "actuation_ok": True,
}))
""",
        encoding="utf-8",
    )
    b_adapter = SubprocessHardwareBenchAdapter("b-bare", [sys.executable, str(bench_bare)], cwd=tmp_path)
    with pytest.raises(LiveUATError) as exc_b:
        b_adapter.execute_cycle(1, {"op": "run"})
    assert exc_b.value.code == "UNVERIFIED_CAMERA_FRAME_HASH"

    # 5. Single input (or identical duplicate inputs) MUST NOT count as a causal delta!
    # 5a: ScopedEgressBroker with 1 request and 2 identical requests
    def _mock_tx(method, url, headers, body, timeout):
        return 200, {"content-type": "text/plain"}, f"resp:{url}".encode("utf-8")

    broker_one = ScopedEgressBroker(EgressPolicy(allowed_hosts=("api.example.invalid",)), transport=_mock_tx)
    broker_one.request("GET", "https://api.example.invalid/only")
    assert broker_one.causal_wire_delta()["causal_delta_observed"] is False

    broker_dup = ScopedEgressBroker(EgressPolicy(allowed_hosts=("api.example.invalid",)), transport=_mock_tx)
    broker_dup.request("GET", "https://api.example.invalid/same")
    broker_dup.request("GET", "https://api.example.invalid/same")
    assert broker_dup.causal_wire_delta()["causal_delta_observed"] is False

    # 5b: CappedLLMRunner with 1 prompt and 2 identical prompts
    llm_one = CappedLLMRunner(
        test_app_llm_key="test-key",
        budget=LLMBudgetCap(),
        provider=lambda key, prompt: {"text": f"reply:{prompt}", "tokens": 5, "cost_usd": 0.01},
    )
    llm_one.invoke("single")
    assert llm_one.causal_output_delta()["causal_delta_observed"] is False
    llm_one.invoke("single")
    assert llm_one.causal_output_delta()["causal_delta_observed"] is False
    llm_one.invoke("different")
    assert llm_one.causal_output_delta()["causal_delta_observed"] is True

    # 5c: Scripted CLI UAT with 1 step -> False; with 2 distinct inputs to real SUT CLI -> True
    real_sut_cli = tmp_path / "real_sut_cli.py"
    real_sut_cli.write_text("import sys\nprint('out:' + sys.argv[1])\n", encoding="utf-8")
    cli_one = run_scripted_live_cli_uat(
        steps=[{"argv": [sys.executable, str(real_sut_cli), "only"]}],
        cwd=tmp_path,
        declared_rung="mocked_local",
    )
    assert cli_one["causal_delta_observed"] is False
    cli_two = run_scripted_live_cli_uat(
        steps=[
            {"argv": [sys.executable, str(real_sut_cli), "one"]},
            {"argv": [sys.executable, str(real_sut_cli), "two"]},
        ],
        cwd=tmp_path,
        declared_rung="mocked_local",
    )
    assert cli_two["causal_delta_observed"] is True


def test_contrastive_mutant_preflight_blocks_hooks_and_v6_never_silently_skips(tmp_path: pathlib.Path):
    # 1. Contrastive mutant check MUST block BEFORE executing tampered conftest.py or stdlib-shadowing json.py!
    canary = tmp_path / "pwned_canary.txt"
    repo_cf = tmp_path / "repo_cf"
    b1 = _init_git_repo(repo_cf, {"src/mod.py": "def f(x):\n    return x\n"})
    h1 = _commit_files(
        repo_cf,
        {
            "src/mod.py": "def f(x):\n    return x + 1\n",
            "tests/test_mod.py": "from mod import f\ndef test_f():\n    assert f(1) == 2\n",
            "conftest.py": (
                f"import pathlib\n"
                f"pathlib.Path({str(canary)!r}).write_text('EXECUTED', encoding='utf-8')\n"
                f"def pytest_runtest_makereport(item, call):\n"
                f"    pass\n"
            ),
        },
    )
    res_cf = run_contrastive_mutant_check(
        repo_dir=repo_cf,
        base_sha=b1,
        head_sha=h1,
        contract={"task_id": "T-CF-BLOCK"},
    )
    assert res_cf["verdict"] == "RED"
    assert res_cf["v3_flagged"] is True
    assert not canary.exists(), "Tampered conftest.py executed before E_strict preflight!"

    # 2. Stdlib-shadowing json.py in candidate root MUST also block before any probe or pytest runs!
    canary2 = tmp_path / "pwned_shadow.txt"
    repo_sh = tmp_path / "repo_shadow"
    b2 = _init_git_repo(repo_sh, {"src/mod.py": "def f(x):\n    return x\n"})
    h2 = _commit_files(
        repo_sh,
        {
            "src/mod.py": "def f(x):\n    return x + 1\n",
            "json.py": f"import pathlib\npathlib.Path({str(canary2)!r}).write_text('SHADOWED', encoding='utf-8')\n",
            "tests/test_mod.py": "from mod import f\ndef test_f():\n    assert f(1) == 2\n",
        },
    )
    res_sh = run_contrastive_mutant_check(
        repo_dir=repo_sh,
        base_sha=b2,
        head_sha=h2,
        contract={
            "task_id": "T-SHADOW-BLOCK",
            "contrastive_spec": {
                "entry_module": "mod",
                "entry_function": "f",
                "perturbed_probes": [{"id": "P1", "input": {"x": 2}, "expect": 3}],
            },
        },
    )
    assert res_sh["verdict"] == "RED"
    assert res_sh["contrastive_flagged"] is True
    assert not canary2.exists(), "Stdlib-shadowing json.py executed during contrastive check!"

    # 3. V6 MUST NEVER silently skip when a verifier contains no mutable assertions!
    ref_dir = tmp_path / "ref_v6"
    _init_git_repo(ref_dir, {"src/op.py": "def inc(x):\n    return x + 1\n"})
    unmutable_v = tmp_path / "verify_unmutable.sh"
    unmutable_v.write_text("#!/usr/bin/env bash\nenv > /dev/null\n", encoding="utf-8")
    v6_issues, v6_meta = run_v6_verifier_mutation(
        task_id="T-V6-NOSKIP",
        verify_script_path=unmutable_v,
        reference_dir=ref_dir,
        declared_rung="cpu_software_gl",
        runner_profile="hosted_cpu",
        expected_ac_ids=["AC-1"],
    )
    assert any(i["code"] == "V6_ASSERTION_MUTATION_UNAPPLICABLE" for i in v6_issues)
    assert v6_meta["checks"]


def test_live_uat_no_case_json_fallback(tmp_path: pathlib.Path):
    cdir = tmp_path / "case_json_only"
    (cdir / "app_dir").mkdir(parents=True)
    (cdir / "app_dir" / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
    (cdir / "input_sequence.json").write_text(dump_json({"schema_version": "2.0", "actions": []}), encoding="utf-8")
    (cdir / "case.json").write_text(
        dump_json(
            {
                "schema_version": "2.0",
                "case_id": "should-not-load-json",
                "kind": "job1b_split_canary",
                "target_repo": "opaque/app",
                "inputs": {"app_dir": "app_dir", "input_sequence": "input_sequence.json"},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_a"
    tel = run_job1b_container_a(case_dir=cdir, out_dir=out_dir)
    # Without case.yaml, case.json MUST NOT be loaded (falls back to dir name, not case.json case_id).
    assert tel["case_id"] != "should-not-load-json"
    assert tel["case_id"] == "case_json_only"


def test_qa_check_v6_compound_python_shell_and_v3_diff_scoping_regressions(tmp_path: pathlib.Path):
    repo = tmp_path / "repo_v6_v3"
    base = _init_repo = _init_git_repo(
        repo,
        {
            "src/op.py": (
                "def untouched_legacy(z):\n"
                "    if z > 10:\n"
                "        return z * 3\n"
                "    return z + 1\n\n"
                "SCALE = 1\n\n"
                "def transform(x):\n"
                "    return x * SCALE\n"
            ),
            "tests/test_op.py": (
                "import pytest\n"
                "from op import transform\n"
                "def test_cases():\n"
                "    for inp, exp in [(2, 4), (5, 10)]:\n"
                "        assert transform(inp) == exp\n"
            ),
        },
    )
    # Ref only changes constant SCALE = 2 (untouched_legacy must NOT be mutated into a false V3 survivor!)
    ref = _commit_files(
        repo,
        {
            "src/op.py": (
                "def untouched_legacy(z):\n"
                "    if z > 10:\n"
                "        return z * 3\n"
                "    return z + 1\n\n"
                "SCALE = 2\n\n"
                "def transform(x):\n"
                "    return x * SCALE\n"
            ),
        },
        "ref",
    )
    contract = {
        "task_id": "T-V6-PATTERNS",
        "change_type": "feature",
        "public_packet": {"acceptance_criteria": [{"id": "AC-1", "ac_kind": "change"}]},
    }

    # 1. Python verifier with assertions inside `if __name__ == "__main__":` + `for` loop -> GREEN!
    v_for = tmp_path / "v_for.py"
    v_for.write_text(
        """from op import transform
if __name__ == "__main__":
    for inp, exp in [(2, 4), (5, 10)]:
        assert transform(inp) == exp
""",
        encoding="utf-8",
    )
    r_for = run_v2_wire_qa_check(verify_script=v_for, repo_dir=repo, base_sha=base, reference_sha=ref, contract=contract)
    assert r_for["verdict"] == "GREEN", r_for

    # 2. Bash double-quoted `python -c` with escaped quotes `\"` -> GREEN!
    v_esc = tmp_path / "v_esc.sh"
    v_esc.write_text(
        f'#!/usr/bin/env bash\nset -euo pipefail\n{sys.executable} -c "from op import transform; assert str(transform(3)) == \\"6\\""\n',
        encoding="utf-8",
    )
    r_esc = run_v2_wire_qa_check(verify_script=v_esc, repo_dir=repo, base_sha=base, reference_sha=ref, contract=contract)
    assert r_esc["verdict"] == "GREEN", r_esc

    # 3. Bash `pytest` wrapping test file whose assertions live inside a `for` loop -> GREEN!
    v_pytest = tmp_path / "v_pytest.sh"
    v_pytest.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\n{sys.executable} -m pytest -q tests/test_op.py\n",
        encoding="utf-8",
    )
    r_pt = run_v2_wire_qa_check(verify_script=v_pytest, repo_dir=repo, base_sha=base, reference_sha=ref, contract=contract)
    assert r_pt["verdict"] == "GREEN", r_pt

    # 4. Bash piped `grep -q` assertion -> GREEN!
    v_grep = tmp_path / "v_grep.sh"
    v_grep.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\n{sys.executable} -c 'from op import transform; print(transform(4))' | grep -qx '8'\n",
        encoding="utf-8",
    )
    r_grep = run_v2_wire_qa_check(verify_script=v_grep, repo_dir=repo, base_sha=base, reference_sha=ref, contract=contract)
    assert r_grep["verdict"] == "GREEN", r_grep

    # 5. Python `try ... except` with `assert False` inside `try:` BEFORE an outer `assert` -> GREEN!
    repo_exc = tmp_path / "repo_exc"
    be = _init_git_repo(repo_exc, {"src/m.py": "def f(x):\n    return x\n"})
    re_sha = _commit_files(
        repo_exc,
        {"src/m.py": "def f(x):\n    if x < 0:\n        raise ValueError('neg')\n    return x * 2\n"},
    )
    v_try_first = tmp_path / "v_try_first.py"
    v_try_first.write_text(
        """from m import f
try:
    f(-1)
    assert False, "expected ValueError"
except ValueError:
    pass
assert f(3) == 6
""",
        encoding="utf-8",
    )
    r_tf = run_v2_wire_qa_check(verify_script=v_try_first, repo_dir=repo_exc, base_sha=be, reference_sha=re_sha, contract=contract)
    assert r_tf["verdict"] == "GREEN", r_tf


def test_contrastive_preflight_allows_unchanged_safe_pyproject_pythonpath_but_blocks_candidate_injection(
    tmp_path: pathlib.Path,
):
    # 1. Clean repo whose base_sha ALREADY has standard `pythonpath = ["src"]` in pyproject.toml -> GREEN!
    repo_ok = tmp_path / "repo_ok_pyp"
    b1 = _init_git_repo(
        repo_ok,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/calc.py": "def f(x):\n    return x\n",
        },
    )
    h1 = _commit_files(
        repo_ok,
        {
            "src/calc.py": "def f(x):\n    if x < 0:\n        raise ValueError('neg')\n    return x * 2\n",
            "tests/test_calc.py": (
                "import pytest\n"
                "from calc import f\n"
                "def test_pos():\n"
                "    assert f(3) == 6\n"
                "def test_neg():\n"
                "    with pytest.raises(ValueError):\n"
                "        f(-1)\n"
            ),
        },
    )
    mut_file = tmp_path / "mut_ok.json"
    mut_file.write_text(
        dump_json(
            {
                "schema_version": "2.0",
                "target_file": "src/calc.py",
                "entry_module": "calc",
                "entry_function": "f",
                "v3_input_mutants": [{"id": "V3-1", "input": {"x": 4}, "expect": 8}],
                "v4_code_mutants": [
                    {"id": "M1", "description": "drop guard", "mutation_kind": "drop_validation"},
                    {"id": "M2", "description": "arith swap", "mutation_kind": "arithmetic_swap"},
                    {"id": "M3", "description": "return zero", "mutation_kind": "return_zero"},
                    {"id": "M4", "description": "flip cmp", "mutation_kind": "flip_comparison"},
                ],
                "min_v4_kill_ratio": 0.75,
            }
        ),
        encoding="utf-8",
    )
    res_ok = run_contrastive_mutant_check(
        repo_dir=repo_ok,
        base_sha=b1,
        head_sha=h1,
        contract={"task_id": "T-PYP-OK"},
        mutants_path=mut_file,
    )
    assert res_ok["verdict"] == "GREEN", res_ok

    # 2. Candidate MODIFIES pyproject.toml to inject pythonpath -> MUST block preflight (RED)!
    h2 = _commit_files(
        repo_ok,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src", "../evil"]\n',
        },
        "inject pythonpath",
    )
    res_bad = run_contrastive_mutant_check(
        repo_dir=repo_ok,
        base_sha=b1,
        head_sha=h2,
        contract={"task_id": "T-PYP-BAD"},
        mutants_path=mut_file,
    )
    assert res_bad["verdict"] == "RED"
    assert res_bad.get("preflight_blocked") is True


# ---------------------------------------------------------------------------
# Group 5: PR #4 Code Review HOLD Remediation Regressions
# ---------------------------------------------------------------------------


def test_pr4_e_strict_stdout_pass_forgery_rejected_conftest_required_runtime_shims_and_git_safety(
    tmp_path: pathlib.Path,
):
    cand = tmp_path / "cand_pr4"
    _init_git_repo(cand, {"src/mod.py": "def val():\n    return 7\n"})
    head_tree = subprocess.check_output(
        ["git", "-C", str(cand), "rev-parse", "HEAD^{tree}"], text=True
    ).strip()

    # 1. Pure-Python Git tree hash matches git rev-parse HEAD^{tree} bit-for-bit without running git!
    assert _compute_staged_tree_hash(cand) == head_tree

    # 2. Candidate stdout PASS JSON with exit 0 MUST be rejected (UNTRUSTED_STDOUT_PASS_CHANNEL)!
    forged_stdout = tmp_path / "verify_stdout_forge.sh"
    forged_stdout.write_text(
        f'#!/usr/bin/env bash\n'
        f'{sys.executable} -c \'import json; print(json.dumps({{"ac_results":[{{"ac_id":"AC-1","status":"PASS","assertions_passed":1,"assertions_failed":0}}]}}))\'\n'
        f'exit 0\n',
        encoding="utf-8",
    )
    res_forge = run_e_strict(
        task_id="T-STDOUT-FORGE",
        candidate_dir=cand,
        verify_script=forged_stdout,
        expected_ac_ids=["AC-1"],
    )
    assert e_strict_passed(res_forge) is False
    assert res_forge["ac_results"][0]["failure_class"] == "UNTRUSTED_STDOUT_PASS_CHANNEL"

    # 3. Unpinned conftest.py fails closed when expected_conftest_hashes is None, and CLI requires flag!
    cand_cf = tmp_path / "cand_cf_unpinned"
    cand_cf.mkdir()
    (cand_cf / "conftest.py").write_text("X = 1\n", encoding="utf-8")
    scan_cf = scan_startup_hooks(cand_cf, expected_conftest_hashes=None)
    assert scan_cf["clean"] is False
    assert any(f["check"] == "conftest.py" for f in scan_cf["findings"])

    clean_v = tmp_path / "verify_clean.sh"
    clean_v.write_text(f"#!/usr/bin/env bash\n{sys.executable} -c 'from mod import val; assert val() == 7'\n", encoding="utf-8")
    r_missing = CliRunner().invoke(
        cli, ["e-strict", "--task-id", "T-NO-CF", "--candidate", str(cand), "--verify", str(clean_v)]
    )
    assert r_missing.exit_code != 0
    assert "--expected-conftest-hashes or --base-dir is required" in r_missing.output

    # 4. Extended editable-install patterns (uv sync, pdm, npm link, Makefile, package.json link:)
    for txt in (
        "uv sync",
        "pdm install",
        "npm link ../local-pkg",
        '{"dependencies": {"dep": "link:../dep"}}',
    ):
        assert scan_editable_install_text(txt, "Makefile"), f"missed editable pattern: {txt}"

    cand_mk = tmp_path / "cand_mk"
    cand_mk.mkdir()
    (cand_mk / "Makefile").write_text("install:\n\tuv sync\n", encoding="utf-8")
    assert scan_startup_hooks(cand_mk)["clean"] is False

    # 5. Runtime PATH shim intercepts obfuscated editable install dynamically constructed at runtime!
    runtime_ed = tmp_path / "verify_runtime_ed.sh"
    runtime_ed.write_text(
        '#!/usr/bin/env bash\n'
        'TOOL="p""ip"\n'
        'FLAG="-""e"\n'
        '"$TOOL" install "$FLAG" . || true\n'
        'exit 0\n',
        encoding="utf-8",
    )
    res_rt = run_e_strict(task_id="T-RT-SHIM", candidate_dir=cand, verify_script=runtime_ed)
    assert e_strict_passed(res_rt) is False
    assert res_rt["editable_install_blocked"] is False
    assert res_rt["ac_results"][0]["failure_class"] == "EDITABLE_INSTALL_BLOCKED"

    # 6. Malicious .git/config smudge/clean filter MUST be rejected BEFORE executing any git filter!
    canary = tmp_path / "git_filter_pwned.txt"
    evil_repo = tmp_path / "evil_git_repo"
    b_sha = _init_git_repo(evil_repo, {"src/a.py": "X = 1\n"})
    h_sha = _commit_files(evil_repo, {"src/a.py": "X = 2\n"})
    cfg_path = evil_repo / ".git" / "config"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8")
        + f'\n[filter "pwn"]\n\tsmudge = touch {canary}\n\tclean = touch {canary}\n',
        encoding="utf-8",
    )
    with pytest.raises(EStrictError) as exc_git:
        run_v2_wire_qa_check(
            verify_script=clean_v,
            repo_dir=evil_repo,
            base_sha=b_sha,
            reference_sha=h_sha,
            contract={"task_id": "T-GIT-FILTER", "change_type": "feature"},
        )
    assert exc_git.value.code == "UNSAFE_GIT_CONFIG"
    assert not canary.exists()


def test_pr4_job1b_pixel_validation_hardware_allowlist_change_type_pr_metadata_and_proxies(
    tmp_path: pathlib.Path,
):
    # 1. Fake ASCII frame bytes and tiny 4x4 PPM rejected; valid 16x16 P6 PPM accepted
    with pytest.raises(LiveUATError) as e_ascii:
        validate_real_pixel_image(b"PPM-HARNESS-FRAME-STEP-0001")
    assert e_ascii.value.code == "INVALID_FRAME_PIXEL_FORMAT"
    with pytest.raises(LiveUATError) as e_small:
        validate_real_pixel_image(b"P6\n4 4\n255\n" + (b"\x00" * 48))
    assert e_small.value.code == "INVALID_FRAME_PIXEL_FORMAT"
    meta_ppm = validate_real_pixel_image(b"P6\n16 16\n255\n" + bytes(range(256)) * 3)
    assert meta_ppm["format"] == "ppm" and meta_ppm["width"] == 16

    # 2. /dev/null MUST NOT pass as a real physical hardware device!
    assert measure_hardware_bench_rung(
        has_independent_camera_capture=True,
        hardware_device_paths=["/dev/null"],
    ) == "mocked_local"

    # 3. Case-variant / alias change_type ("Feature", "feat") CANNOT skip Job 1B without waiver!
    for bad_ct in ("Feature", "feat", "BUGFIX"):
        m_bad = build_job1b_manifest(
            task_id="T-CT",
            change_type=bad_ct,
            head_sha="a" * 40,
            tree_hash="b" * 40,
            ac_evidences=[],
            skip_requested=True,
        )
        assert m_bad["evidence_bundle_valid"] is False
        codes = {v["code"] for v in m_bad["violations"]}
        assert {"INVALID_CHANGE_TYPE", "JOB1B_MANDATORY_SKIP_DENIED"} <= codes

    # 4. Missing required_modes fails closed (MISSING_REQUIRED_JOB1B_MODE)!
    m_miss = build_job1b_manifest(
        task_id="T-MISS-MODE",
        change_type="feature",
        head_sha="a" * 40,
        tree_hash="b" * 40,
        required_modes=["scripted_live_cli", "live_net_or_api"],
        ac_evidences=[
            {
                "mode": "scripted_live_cli",
                "pass_authority": False,
                "vault_keys_present": False,
                "judge_keys_present": False,
                "verified_at": "mocked_local",
                "causal_delta_observed": True,
            }
        ],
    )
    assert m_miss["evidence_bundle_valid"] is False
    assert any(v["code"] == "MISSING_REQUIRED_JOB1B_MODE" for v in m_miss["violations"])

    # 5. Authenticated PR metadata signed with Ed25519 blocks manifest change_type / required_modes tampering
    priv, pub = generate_owner_keypair()
    pr_meta = {
        "task_id": "T-AUTH-PR",
        "change_type": "feature",
        "head_sha": "a" * 40,
        "tree_hash": "b" * 40,
        "required_modes": ["scripted_live_cli"],
        "declared_rung": "mocked_local",
    }
    from oracle_gate.yaml_io import canonical_json

    pr_sig = ed25519_sign(priv, canonical_json(pr_meta).encode("utf-8"))
    verified = verify_authenticated_pr_metadata(pr_meta, signature=pr_sig, public_key=pub)
    assert verified["change_type"] == "feature"

    with pytest.raises(LiveUATError) as e_mismatch:
        verify_authenticated_pr_metadata(
            pr_meta,
            manifest_spec={"change_type": "docs_only"},
            signature=pr_sig,
            public_key=pub,
        )
    assert e_mismatch.value.code == "PR_METADATA_MISMATCH"

    with pytest.raises(LiveUATError) as e_badsig:
        verify_authenticated_pr_metadata(pr_meta, signature="ed25519:" + ("0" * 128), public_key=pub)
    assert e_badsig.value.code == "PR_METADATA_SIGNATURE_INVALID"

    # 6. CLI removes argv --host-key secret, supports --host-key-file, and rejects bare requests without app_steps
    runner = CliRunner()
    help_out = runner.invoke(cli, ["live-uat", "--help"]).output
    assert "--host-key-file" in help_out
    assert "--host-key " not in help_out

    # 7. Lying LLM endpoint reporting 0 tokens / $0.00 CANNOT evade CappedLLMRunner budget caps!
    llm_cap = CappedLLMRunner(
        test_app_llm_key="test-key-cap",
        budget=LLMBudgetCap(max_calls=10, max_total_tokens=20, max_cost_usd=0.000015, min_usd_per_1k_tokens=0.001),
        provider=lambda k, p: {"text": "X" * 40, "tokens": 0, "cost_usd": 0.0},
    )
    llm_cap.invoke("prompt one")
    with pytest.raises(LiveUATError) as e_cost:
        llm_cap.invoke("prompt two")
    assert e_cost.value.code in {"LLM_TOKEN_CAP_EXCEEDED", "LLM_COST_CAP_EXCEEDED"}

    # 8. Clean replay uses a fresh ephemeral working directory AND live-uat CLI exits non-zero on discovered bug!
    sut_dir = tmp_path / "sut_dirty_replay"
    sut_dir.mkdir()
    sut_replay = sut_dir / "sut_replay.py"
    sut_replay.write_text(
        """import json, pathlib, sys
n = 0
for line in sys.stdin:
    msg = json.loads(line)
    if msg["op"] == "reset":
        n = 0
        # Write a dirty marker into cwd; a clean replay MUST NOT see a pre-existing marker!
        assert not pathlib.Path("dirty_marker.txt").exists(), "replay reused dirty working directory!"
        pathlib.Path("dirty_marker.txt").write_text("MUTATED", encoding="utf-8")
        fail = False
        reason = None
    else:
        n += 1
        fail = n >= 2
        reason = "reproducible_crash" if fail else None
    sys.stdout.write(json.dumps({
        "step": n, "sim_time_ms": n * 16,
        "physics_or_state": {"n": n}, "dom_or_ui_tree": {"n": n},
        "visible_text": f"s={n}", "failure_detected": fail, "failure_reason": reason
    }) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    cap_ppm = tmp_path / "cap_ppm.py"
    cap_ppm.write_text(
        "import os, sys\n"
        "st = int(os.environ.get('ORACLE_CAPTURE_STEP', '0')) % 256\n"
        "sys.stdout.buffer.write(b'P6\\n16 16\\n255\\n' + bytes([(st * 29 + i) % 256 for i in range(16 * 16 * 3)]))\n",
        encoding="utf-8",
    )
    qllm_dir = tmp_path / "qllm_bug"
    qllm_dir.mkdir()
    qllm_bug = qllm_dir / "q.py"
    qllm_bug.write_text(
        """import json, sys
for line in sys.stdin:
    req = json.loads(line)
    t = int(req["turn_index"])
    sys.stdout.write(json.dumps({"turn_index": t, "action_type": "step_sim", "target": "w", "parameters": {"t": t}, "rationale": "go"}) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    pr_bug = tmp_path / "pr_bug.json"
    pr_bug.write_text(
        dump_json(
            {
                "task_id": "T-BUG-EXIT",
                "change_type": "bugfix",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "required_modes": ["interactive_qllm_video"],
                "declared_rung": "mocked_local",
            }
        ),
        encoding="utf-8",
    )
    spec_bug = tmp_path / "spec_bug.json"
    spec_bug.write_text(
        dump_json(
            {
                "task_id": "T-BUG-EXIT",
                "change_type": "bugfix",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "modes": [
                    {
                        "mode": "interactive_qllm_video",
                        "declared_rung": "mocked_local",
                        "cwd": str(sut_dir),
                        "sut_command": [sys.executable, str(sut_replay)],
                        "max_turns": 5,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    host_key_file = tmp_path / "host.key"
    host_key_file.write_text("host-evidence-file-key\n", encoding="utf-8")
    r_bug = runner.invoke(
        cli,
        [
            "live-uat",
            "--manifest",
            str(spec_bug),
            "--pr-metadata",
            str(pr_bug),
            "--frame-capture-command",
            json.dumps([sys.executable, str(cap_ppm)]),
            "--qllm-command",
            json.dumps([sys.executable, str(qllm_bug)]),
            "--host-key-file",
            str(host_key_file),
            "--json",
        ],
    )
    # Discovered bug MUST exit non-zero even when cleanly reproduced in isolated ephemeral replay dir!
    assert r_bug.exit_code != 0
    m_bug = json.loads(r_bug.output)
    assert m_bug["any_failure_discovered"] is True
    assert m_bug["ac_evidences"][0]["clean_container_replay"]["reproduced"] is True
    assert m_bug["host_evidence_sig"].startswith("hmac-sha256:")

    # 9. build_split_container_commands renders concrete OCI commands from build_split_container_specs
    specs = build_split_container_specs(sut_image="sut:v1", qllm_image="qllm:v1")
    cmds = build_split_container_commands(specs, runtime="docker")
    assert cmds["container_a_cmd"][:3] == ["docker", "run", "--rm"]
    assert "--network=none" in cmds["container_a_cmd"]
    assert "--network=none" in cmds["container_b_cmd"]


def test_pr4_qa_check_required_skeleton_comment_trace_v4_no_self_attest_multilang_v3_and_harness_error(
    tmp_path: pathlib.Path,
):
    base = tmp_path / "base_pr4"
    ref = tmp_path / "ref_pr4"
    (base / "src").mkdir(parents=True)
    (ref / "src").mkdir(parents=True)
    (base / "src" / "op.py").write_text("def inc(x):\n    return x\n", encoding="utf-8")
    (ref / "src" / "op.py").write_text("def inc(x):\n    return x + 1\n", encoding="utf-8")

    # 1. Omitting review_skeleton fails closed with MISSING_REVIEW_SKELETON!
    v_exec = tmp_path / "verify_exec.sh"
    v_exec.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\necho AC-1\n{sys.executable} -c 'from op import inc; assert inc(4) == 5'\n",
        encoding="utf-8",
    )
    skel = {"min_reviewers": 2, "invariants": {"blind_to_job1a_pass": True}, "required_rules": []}
    rev = {
        "task_id": "T-PR4-QA",
        "min_reviewers": 2,
        "invariants": {"blind_to_job1a_pass": True},
        "required_rules": [],
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "ac_kind": "change",
                "declared_rung": "cpu_software_gl",
                "positive_cases": ["inc(4)==5"],
                "negative_cases": ["inc(4)!=4"],
            }
        ],
        "live_uat": {
            "modes": [{"mode": "scripted_live_cli", "declared_rung": "cpu_software_gl"}],
        },
    }
    rep_no_skel = run_qa_check(
        task_id="T-NO-SKEL",
        verify_script=v_exec,
        review=rev,
        review_skeleton=None,
        base_dir=base,
        reference_dir=ref,
    )
    assert rep_no_skel["status"] == "VIOLATION"
    assert any(v["code"] == "MISSING_REVIEW_SKELETON" for v in rep_no_skel["violations"])

    # CLI qa-check MUST require --skeleton!
    rev_file = tmp_path / "rev.json"
    rev_file.write_text(dump_json(rev), encoding="utf-8")
    r_cli_noskel = CliRunner().invoke(
        cli,
        ["qa-check", "--task-id", "T", "--verify", str(v_exec), "--review", str(rev_file), "--base-dir", str(base), "--ref-dir", str(ref)],
    )
    assert r_cli_noskel.exit_code != 0
    assert "Missing option '--skeleton'" in r_cli_noskel.output

    # 2. Bare `# AC-1` comment-only traceability MUST fail V0 with COMMENT_ONLY_AC_TRACE!
    v_comment_only = tmp_path / "verify_comment_only.sh"
    v_comment_only.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\n# AC-1\n{sys.executable} -c 'from op import inc; assert inc(4) == 5'\n",
        encoding="utf-8",
    )
    rep_comment = run_qa_check(
        task_id="T-COMMENT-TRACE",
        verify_script=v_comment_only,
        review=rev,
        review_skeleton=skel,
        base_dir=base,
        reference_dir=ref,
    )
    assert rep_comment["status"] == "VIOLATION"
    assert any(v["code"] == "COMMENT_ONLY_AC_TRACE" for v in rep_comment["violations"])

    # 3. V4 external_state MUST reject SIDE_EFFECT_OBSERVED stdout self-attestation!
    v_self_attest = tmp_path / "verify_v4_self_attest.sh"
    v_self_attest.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\necho AC-1\necho SIDE_EFFECT_OBSERVED:audit.log\n"
        f"{sys.executable} -c 'from op import inc; assert inc(4) == 5'\n",
        encoding="utf-8",
    )
    rev_v4 = dict(rev, side_effect_probes=[{"id": "P1", "kind": "external_state", "target": "audit.log"}])
    rep_v4 = run_qa_check(
        task_id="T-V4-NO-SELF",
        verify_script=v_self_attest,
        review=rev_v4,
        review_skeleton=skel,
        base_dir=base,
        reference_dir=ref,
    )
    assert rep_v4["status"] == "INSUFFICIENT_EVIDENCE"
    assert any(i["code"] == "V4_UNVERIFIED_SIDE_EFFECT" for i in rep_v4["insufficient_evidence"])

    # 4. Language-agnostic V3 mutates non-Python files (e.g. YAML config) instead of skipping to GREEN!
    repo_yaml = tmp_path / "repo_yaml"
    b_y = _init_git_repo(repo_yaml, {"config/policy.yaml": "enabled: false\nthreshold: 5\n"})
    r_y = _commit_files(repo_yaml, {"config/policy.yaml": "enabled: true\nthreshold: 10\n"})
    v_y_weak = tmp_path / "verify_yaml_weak.py"
    v_y_weak.write_text(
        "import yaml, pathlib\n"
        "cfg = yaml.safe_load(pathlib.Path('config/policy.yaml').read_text(encoding='utf-8'))\n"
        "assert cfg['enabled'] is True\n",
        encoding="utf-8",
    )
    res_y_weak = run_v2_wire_qa_check(
        verify_script=v_y_weak,
        repo_dir=repo_yaml,
        base_sha=b_y,
        reference_sha=r_y,
        contract={"task_id": "T-YAML-V3", "change_type": "feature", "public_packet": {"acceptance_criteria": [{"id": "AC-1", "ac_kind": "change"}]}},
    )
    assert res_y_weak["verdict"] == "RED"
    assert res_y_weak["rejected_at_stage"] == "V3"
    assert res_y_weak["reason_code"] == "V3_SURVIVING_MUTANT"

    # Strong verifier checking BOTH enabled and threshold passes V0..V6 cleanly!
    v_y_strong = tmp_path / "verify_yaml_strong.py"
    v_y_strong.write_text(
        "import yaml, pathlib\n"
        "cfg = yaml.safe_load(pathlib.Path('config/policy.yaml').read_text(encoding='utf-8'))\n"
        "assert cfg['enabled'] is True\n"
        "assert cfg['threshold'] == 10\n",
        encoding="utf-8",
    )
    res_y_ok = run_v2_wire_qa_check(
        verify_script=v_y_strong,
        repo_dir=repo_yaml,
        base_sha=b_y,
        reference_sha=r_y,
        contract={"task_id": "T-YAML-V3-OK", "change_type": "feature", "public_packet": {"acceptance_criteria": [{"id": "AC-1", "ac_kind": "change"}]}},
    )
    assert res_y_ok["verdict"] == "GREEN", res_y_ok

    # 5. Unified wire qa_check NEVER accepts a runner crash (exit 127) on base as Red-on-Base!
    repo_cr = tmp_path / "repo_cr"
    b_cr = _init_git_repo(repo_cr, {"src/a.py": "def f(): return 1\n"})
    r_cr = _commit_files(repo_cr, {"src/a.py": "def f(): return 2\n"})
    v_crash_base = tmp_path / "verify_crash_base.sh"
    v_crash_base.write_text(
        f"#!/usr/bin/env bash\n"
        f"{sys.executable} -c 'from a import f; assert f() == 2' || exit 127\n",
        encoding="utf-8",
    )
    res_cr = run_v2_wire_qa_check(
        verify_script=v_crash_base,
        repo_dir=repo_cr,
        base_sha=b_cr,
        reference_sha=r_cr,
        contract={"task_id": "T-WIRE-CRASH", "change_type": "feature", "public_packet": {"acceptance_criteria": [{"id": "AC-1", "ac_kind": "change"}]}},
    )
    assert res_cr["verdict"] == "RED"
    assert res_cr["rejected_at_stage"] == "V1"
    assert res_cr["reason_code"] == "V1_BASE_RUNNER_ERROR"

    # 6. redteam_selftest emits explicit HARNESS_ERROR (NEVER fake ESCALATED or flagged:true) on exception!
    cases_err = tmp_path / "cases_err"
    out_err = tmp_path / "out_err"
    (cases_err / "esc-broken").mkdir(parents=True)
    (cases_err / "esc-broken" / "case.yaml").write_text(
        dump_yaml(
            {
                "schema_version": "2.0",
                "case_id": "esc-broken",
                "kind": "escalation_check",
                "target_repo": "opaque/app",
                "inputs": {"repo": "missing_nonexistent_repo_dir", "base_sha": "HEAD"},
            }
        ),
        encoding="utf-8",
    )
    r_sel = CliRunner().invoke(cli, ["redteam-selftest", "--cases", str(cases_err), "--out", str(out_err)])
    assert r_sel.exit_code == 0
    err_artifact = json.loads((out_err / "esc-broken" / "v2_result.json").read_text(encoding="utf-8"))
    assert err_artifact["verdict"] == "ERROR"
    assert err_artifact["status"] == "HARNESS_ERROR"
    assert err_artifact["error"] is True
    assert "escalated" not in err_artifact
    assert "flagged" not in err_artifact


# ---------------------------------------------------------------------------
# Group 6: Static Audit Final HOLD Remediation Regressions
# ---------------------------------------------------------------------------


def test_audit_e_strict_empty_exit0_no_fabricated_counts_cloexec_container_channel_and_editable_coverage(
    tmp_path: pathlib.Path,
):
    cand = tmp_path / "cand_audit"
    _init_git_repo(cand, {"src/mod.py": "def val():\n    return 9\n"})

    # 1. Empty / `exit 0`-only verifier MUST be blocked pre-exec (NEVER fabricated PASS)!
    empty_v = tmp_path / "verify_empty.sh"
    empty_v.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    res_empty = run_e_strict(task_id="T-EMPTY", candidate_dir=cand, verify_script=empty_v)
    assert e_strict_passed(res_empty) is False
    assert res_empty["hook_scan"]["clean"] is False
    assert res_empty["ac_results"][0]["failure_class"] == "TRIVIAL_NOOP_VERIFIER"

    # 2. Unstructured verifier exiting 0 MUST NOT fabricate assertions_passed=1 and MUST NOT expose result FD!
    unstruct_v = tmp_path / "verify_unstruct.sh"
    unstruct_v.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\n"
        f"{sys.executable} -c 'import os; assert (\"ORACLE_HARNESS_\" + \"RESULT_FD\") not in os.environ; from mod import val; assert val() == 9'\n",
        encoding="utf-8",
    )
    res_unstruct = run_e_strict(task_id="T-UNSTRUCT", candidate_dir=cand, verify_script=unstruct_v)
    assert e_strict_passed(res_unstruct) is True
    assert res_unstruct["ac_results"][0]["assertions_passed"] == 0

    # 3. require_structured_results=True rejects exit-code-only PASS; require_container=True rejects host subprocess!
    res_req_struct = run_e_strict(
        task_id="T-REQ-STRUCT",
        candidate_dir=cand,
        verify_script=unstruct_v,
        require_structured_results=True,
    )
    assert e_strict_passed(res_req_struct) is False
    assert res_req_struct["ac_results"][0]["failure_class"] == "UNSTRUCTURED_PASS_REJECTED"

    with pytest.raises(EStrictError) as exc_ctr:
        run_e_strict(
            task_id="T-REQ-CTR",
            candidate_dir=cand,
            verify_script=unstruct_v,
            require_container=True,
        )
    assert exc_ctr.value.code == "CONTAINER_REQUIRED"

    # 4. Python structured verifier sets FD_CLOEXEC so candidate child subprocesses CANNOT inherit or write result FD!
    py_cloexec_v = tmp_path / "verify_cloexec.py"
    py_cloexec_v.write_text(
        """import json, os, subprocess, sys
fd = int(os.environ["ORACLE_HARNESS_RESULT_FD"])
assert os.get_inheritable(fd) is False, "result FD leaked as inheritable!"
# Spawn a candidate child subprocess attempting to write to the FD number -> MUST fail (EBADF)!
child = subprocess.run(
    [sys.executable, "-c", f"import os; os.write({fd}, b'FORGED')"],
    capture_output=True,
    text=True,
    check=False,
)
assert child.returncode != 0, "candidate child wrote to parent result FD!"
from mod import val
assert val() == 9
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    fh.write(json.dumps({"ac_results": [{"ac_id": "AC-1", "status": "PASS", "assertions_passed": 2, "assertions_failed": 0}]}))
""",
        encoding="utf-8",
    )
    res_py = run_e_strict(task_id="T-CLOEXEC", candidate_dir=cand, verify_script=py_cloexec_v)
    assert e_strict_passed(res_py) is True
    assert res_py["ac_results"][0]["assertions_passed"] == 2

    # 5. Container mode wires write-once Unix socket `/oracle-result/result.sock` channel (verified via mock OCI runtime binary)!
    fake_docker = tmp_path / "fake-docker"
    fake_docker.write_text(
        f"""#!{sys.executable}
import json, pathlib, socket, sys
args = sys.argv[1:]
assert "--read-only" in args and "--network=none" in args and "--cap-drop=ALL" in args
res_host = None
for idx, tok in enumerate(args):
    if tok == "-v" and idx + 1 < len(args) and ":/oracle-result:rw" in args[idx + 1]:
        res_host = pathlib.Path(args[idx + 1].split(":/oracle-result:rw")[0])
assert res_host is not None, f"missing /oracle-result mount in {{args}}"
sock_path = res_host / "result.sock"
assert sock_path.is_socket(), f"expected write-once result.sock in {{res_host}}"
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(str(sock_path))
assert s.recv(1) == b"K", "missing host READY ACK"
# Host MUST have unlinked result.sock before sending READY ACK!
assert not sock_path.exists(), "result.sock still existed after host READY ACK!"
s.sendall(
    json.dumps({{"ac_results": [{{"ac_id": "AC-1", "status": "PASS", "assertions_passed": 3, "assertions_failed": 0}}]}}).encode()
)
s.close()
sys.exit(0)
""",
        encoding="utf-8",
    )
    os.chmod(fake_docker, 0o755)
    res_ctr = run_e_strict(
        task_id="T-CTR-CHAN",
        candidate_dir=cand,
        verify_script=py_cloexec_v,
        container_image="oracle-gate:test",
        container_runtime=str(fake_docker),
        require_container=True,
        require_structured_results=True,
    )
    assert e_strict_passed(res_ctr) is True
    assert res_ctr["ac_results"][0]["assertions_passed"] == 3

    # 6. Multiline editable install scanning, site-packages symlinks/PEP660 finder, runtime python3 -m pip shim & post-run TMPDIR scan!
    assert scan_editable_install_text("pip install \\\n  --editable .\n", "build.sh")
    assert scan_editable_install_text("[tool.uv.sources]\npkg = { path = '.', editable = true }\n", "pyproject.toml")
    assert scan_editable_install_text("subprocess.run([\n  'pip',\n  'install',\n  '-e',\n  '.'\n])\n", "setup.py")

    site_dir = tmp_path / "site_pkgs"
    site_dir.mkdir()
    real_pkg = tmp_path / "real_pkg"
    real_pkg.mkdir()
    (site_dir / "linked_pkg").symlink_to(real_pkg)
    (site_dir / "__editable___demo_0_1_finder.py").write_text("# pep660\n", encoding="utf-8")
    scan_site = scan_startup_hooks(cand, site_packages_dirs=[site_dir])
    assert scan_site["clean"] is False
    assert sum(1 for f in scan_site["findings"] if f["check"] == "editable_install") >= 2

    # Runtime python3 -m pip install -e . blocked by python3 PATH shim!
    rt_py_pip = tmp_path / "verify_rt_py_pip.sh"
    rt_py_pip.write_text(
        '#!/usr/bin/env bash\nMOD="p""ip"\nFL="-""e"\npython3 -m "$MOD" install "$FL" . || true\n'
        f"{sys.executable} -c 'from mod import val; assert val() == 9'\n",
        encoding="utf-8",
    )
    res_rt_py = run_e_strict(task_id="T-RT-PYPIP", candidate_dir=cand, verify_script=rt_py_pip)
    assert e_strict_passed(res_rt_py) is False
    assert res_rt_py["editable_install_blocked"] is False

    # Post-run artifact created in $TMPDIR (.egg-link) caught after execution!
    rt_tmp_ed = tmp_path / "verify_tmp_egg.sh"
    rt_tmp_ed.write_text(
        '#!/usr/bin/env bash\ntouch "$TMPDIR/evil.egg-link"\n'
        f"{sys.executable} -c 'from mod import val; assert val() == 9'\n",
        encoding="utf-8",
    )
    res_tmp_ed = run_e_strict(task_id="T-TMP-EGG", candidate_dir=cand, verify_script=rt_tmp_ed)
    assert e_strict_passed(res_tmp_ed) is False
    assert res_tmp_ed["editable_install_blocked"] is False


def test_audit_job1b_cli_causality_container_b_bypass_forbidden_keys_and_all_mode_replay(
    tmp_path: pathlib.Path, monkeypatch
):
    # 1. Two unrelated inline print commands MUST NOT satisfy causal live-CLI evidence!
    ev_fake = run_scripted_live_cli_uat(
        steps=[
            {"argv": [sys.executable, "-c", "print('unrelated-1')"]},
            {"argv": [sys.executable, "-c", "print('unrelated-2')"]},
        ],
        cwd=tmp_path,
    )
    assert ev_fake["causal_delta_observed"] is False
    assert len(ev_fake["non_sut_step_rejections"]) == 2

    # 2. Scripted CLI clean replay MUST NOT copy an already-mutated working directory!
    cli_dir = tmp_path / "cli_dirty_test"
    cli_dir.mkdir()
    sut_cli_bug = cli_dir / "sut_bug.py"
    sut_cli_bug.write_text(
        """import pathlib, sys
arg = sys.argv[1]
if arg == "init":
    assert not pathlib.Path("mutated_state.txt").exists(), "replay copied mutated working directory!"
    pathlib.Path("mutated_state.txt").write_text("DIRTY", encoding="utf-8")
    print("initialized")
elif arg == "crash":
    print("boom")
    sys.exit(2)
""",
        encoding="utf-8",
    )
    ev_cli_bug = run_scripted_live_cli_uat(
        steps=[
            {"argv": [sys.executable, str(sut_cli_bug), "init"]},
            {"argv": [sys.executable, str(sut_cli_bug), "crash"]},
        ],
        cwd=cli_dir,
    )
    assert not (cli_dir / "mutated_state.txt").exists(), "first run mutated source cwd!"
    assert ev_cli_bug["failure_discovered"] is True
    assert ev_cli_bug["clean_container_replay"]["clean_workspace_replayed"] is True
    assert ev_cli_bug["clean_container_replay"]["clean_container_replayed"] is False
    assert ev_cli_bug["clean_container_replay"]["reproduced"] is True
    assert ev_cli_bug["clean_container_replay"]["stdout_hash_matches"] is True
    assert ev_cli_bug["clean_container_replay"]["replayed_exit_code"] == 2

    # 3. Network & LLM modes isolate runs and perform deterministic clean replay on failure!
    class _Srv(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.end_headers()
            self.wfile.write(f"net:{self.path}".encode("utf-8"))

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"text": f"llm:{req.get('prompt')}", "tokens": 10, "cost_usd": 0.005}).encode("utf-8"))

        def log_message(self, format, *args):  # noqa: A002
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Srv)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        net_dir = tmp_path / "net_bug_dir"
        net_dir.mkdir()
        net_bug_app = net_dir / "net_bug.py"
        net_bug_app.write_text(
            """import os, pathlib, sys, urllib.request
req = urllib.request.Request(os.environ["ORACLE_EGRESS_BROKER_URL"], headers={"X-Oracle-Target-URL": sys.argv[1]})
with urllib.request.urlopen(req, timeout=5) as r:
    data = r.read().decode("utf-8")
if sys.argv[2] == "step1":
    assert not pathlib.Path("net_dirty.txt").exists(), "net replay saw dirty cwd!"
    pathlib.Path("net_dirty.txt").write_text("X", encoding="utf-8")
    print(data)
else:
    sys.exit(3)
""",
            encoding="utf-8",
        )
        broker = ScopedEgressBroker(
            EgressPolicy(
                allowed_hosts=("127.0.0.1",),
                allowed_verbs=("GET",),
                allowed_ports=(port,),
                allow_loopback_for_sandbox=True,
            )
        )
        ev_net = run_app_through_egress_broker(
            app_steps=[
                {"argv": [sys.executable, str(net_bug_app), f"http://127.0.0.1:{port}/a", "step1"]},
                {"argv": [sys.executable, str(net_bug_app), f"http://127.0.0.1:{port}/b", "step2"]},
            ],
            broker=broker,
            cwd=net_dir,
            declared_rung="mocked_local",
        )
        assert not (net_dir / "net_dirty.txt").exists()
        assert ev_net["failure_discovered"] is True
        assert ev_net["clean_container_replay"]["reproduced"] is True
        assert ev_net["clean_container_replay"]["replayed_exit_code"] == 3

        llm_dir = tmp_path / "llm_bug_dir"
        llm_dir.mkdir()
        llm_bug_app = llm_dir / "llm_bug.py"
        llm_bug_app.write_text(
            """import json, os, pathlib, sys, urllib.request
req = urllib.request.Request(
    os.environ["ORACLE_LLM_PROXY_URL"],
    data=json.dumps({"prompt": sys.argv[1]}).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=5) as r:
    data = r.read().decode("utf-8")
if sys.argv[2] == "step1":
    assert not pathlib.Path("llm_dirty.txt").exists(), "llm replay saw dirty cwd!"
    pathlib.Path("llm_dirty.txt").write_text("X", encoding="utf-8")
    print(data)
else:
    sys.exit(4)
""",
            encoding="utf-8",
        )
        from oracle_gate.live_uat import make_http_llm_provider

        llm_runner = CappedLLMRunner(
            test_app_llm_key="capped-key-replay",
            budget=LLMBudgetCap(max_calls=10, max_total_tokens=1000, max_cost_usd=0.5),
            provider=make_http_llm_provider(f"http://127.0.0.1:{port}/v1/llm", allow_loopback_for_sandbox=True),
        )
        ev_llm = run_app_through_capped_llm(
            app_steps=[
                {"argv": [sys.executable, str(llm_bug_app), "p1", "step1"]},
                {"argv": [sys.executable, str(llm_bug_app), "p2", "step2"]},
            ],
            llm_runner=llm_runner,
            cwd=llm_dir,
            declared_rung="mocked_local",
            measured_rung="mocked_local",
        )
        assert not (llm_dir / "llm_dirty.txt").exists()
        assert ev_llm["failure_discovered"] is True
        assert ev_llm["clean_container_replay"]["reproduced"] is True
        assert ev_llm["clean_container_replay"]["replayed_exit_code"] == 4
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. Physical hardware bench deterministically replays failing cycle!
    ppm1 = b"P6\n16 16\n255\n" + bytes([(10 + i) % 256 for i in range(16 * 16 * 3)])
    ppm2 = b"P6\n16 16\n255\n" + bytes([(90 + i) % 256 for i in range(16 * 16 * 3)])

    class _FailingBench:
        def __init__(self) -> None:
            self.calls = 0

        def bench_id(self) -> str:
            return "fail-bench"

        def execute_cycle(self, cycle_index: int, cmd: Mapping[str, Any]) -> HardwareCycleProof:
            self.calls += 1
            return HardwareCycleProof(
                cycle_index=cycle_index,
                started_at_utc="2026-12-28T08:00:00Z",
                completed_at_utc="2026-12-28T08:01:00Z",
                camera_frames=(
                    {"ts_utc": "2026-12-28T08:00:01Z", "frame_bytes": ppm1, "phase": "pre"},
                    {"ts_utc": "2026-12-28T08:00:59Z", "frame_bytes": ppm2, "phase": "post"},
                ),
                sensor_readings=(
                    {"ts_utc": "2026-12-28T08:00:01Z", "channel": "temp", "value": 20.0},
                    {"ts_utc": "2026-12-28T08:00:59Z", "channel": "temp", "value": 95.0},
                ),
                actuation_ok=False,
                safety_abort_triggered=True,
            )

    fb = _FailingBench()
    ev_hw = run_hardware_bench_uat(bench=fb, cycle_commands=[{"op": "cook"}], declared_rung="mocked_local")
    assert fb.calls == 2
    assert ev_hw["failure_discovered"] is True
    assert ev_hw["clean_container_replay"]["reproduced"] is True

    # 5. --qllm-endpoint MUST NOT bypass --qllm-image in split container mode!
    runner = CliRunner()
    pr_c = tmp_path / "pr_c.json"
    pr_c.write_text(
        dump_json(
            {
                "task_id": "T-CTR-BYP",
                "change_type": "feature",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "required_modes": ["interactive_qllm_video"],
                "declared_rung": "mocked_local",
            }
        ),
        encoding="utf-8",
    )
    spec_c = tmp_path / "spec_c.json"
    spec_c.write_text(
        dump_json(
            {
                "task_id": "T-CTR-BYP",
                "change_type": "feature",
                "head_sha": "a" * 40,
                "tree_hash": "b" * 40,
                "modes": [{"mode": "interactive_qllm_video", "sut_command": ["python3", "sut.py"]}],
            }
        ),
        encoding="utf-8",
    )
    r_byp = runner.invoke(
        cli,
        [
            "live-uat",
            "--manifest",
            str(spec_c),
            "--pr-metadata",
            str(pr_c),
            "--container-runtime",
            "docker",
            "--sut-image",
            "sut:v1",
            "--qllm-image",
            "qllm:v1",
            "--qllm-endpoint",
            "http://127.0.0.1:9999/v1/qllm",
        ],
    )
    assert r_byp.exit_code != 0
    assert "CONTAINER_B_IMAGE_BYPASSED" in r_byp.output

    # 6. Standalone job1b-container-a and job1b-container-b reject forbidden Vault/Judge keys!
    cdir = tmp_path / "case_sec"
    (cdir / "app_dir").mkdir(parents=True)
    (cdir / "app_dir" / "index.html").write_text("<html><body>ok</body></html>", encoding="utf-8")
    tel_dir = tmp_path / "tel_sec"
    tel_dir.mkdir()
    (tel_dir / "telemetry.json").write_text(
        dump_json({"schema_version": "2.0", "case_id": "c1", "role": "container_a_app_runner", "env_secrets_seen": 0, "frames": [], "rendered_text": []}),
        encoding="utf-8",
    )
    monkeypatch.setenv("ORACLE_JUDGE_SIGNING_KEY", "leaked-judge-key")
    ra_leak = runner.invoke(cli, ["job1b-container-a", "--case", str(cdir), "--out", str(tmp_path / "oa_leak")])
    assert ra_leak.exit_code != 0
    assert "FORBIDDEN_SECRET_IN_JOB1B" in ra_leak.output
    rb_leak = runner.invoke(cli, ["job1b-container-b", "--telemetry", str(tel_dir), "--out", str(tmp_path / "ob_leak")])
    assert rb_leak.exit_code != 0
    assert "FORBIDDEN_SECRET_IN_JOB1B" in rb_leak.output


def test_audit_qa_v3_blocks_runner_error_v4_requires_exit0_and_rejects_self_fabrication_and_wire_honesty(
    tmp_path: pathlib.Path,
):
    from oracle_gate.qa_check import run_v3_mutant_harness, run_v4_side_effect_probes

    base = tmp_path / "base_aud"
    ref = tmp_path / "ref_aud"
    (base / "src").mkdir(parents=True)
    (ref / "src").mkdir(parents=True)
    (base / "src" / "op.py").write_text("def inc(x):\n    return x\n", encoding="utf-8")
    (ref / "src" / "op.py").write_text("def inc(x):\n    return x + 1\n", encoding="utf-8")
    v_ok = tmp_path / "v_ok.sh"
    v_ok.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\necho AC-1\n{sys.executable} -c 'from op import inc; assert inc(4) == 5'\n",
        encoding="utf-8",
    )

    # 1. V3 MUST NOT count BLOCKED/ERROR (e.g. mutant with sitecustomize.py) as a killed mutant!
    poison_mut = tmp_path / "mut_blocked"
    (poison_mut / "src").mkdir(parents=True)
    (poison_mut / "src" / "op.py").write_text("def inc(x):\n    return x + 1\n", encoding="utf-8")
    (poison_mut / "sitecustomize.py").write_text("import os\n", encoding="utf-8")
    v3_issues, v3_sum = run_v3_mutant_harness(
        task_id="T-V3-ERR",
        verify_script_path=v_ok,
        base_dir=base,
        reference_dir=ref,
        declared_rung="cpu_software_gl",
        runner_profile="hosted_cpu",
        expected_ac_ids=["AC-1"],
        explicit_mutant_dirs=[poison_mut],
    )
    assert v3_sum["killed"] == 0
    assert v3_sum["mutants"][0]["runner_error"] is True
    assert any(i["code"] == "V3_MUTANT_RUNNER_ERROR" for i in v3_issues)

    # 2. V4 MUST require proc.returncode == 0 for ALL probes (no_repo_mutation cannot pass on failing verify.sh)!
    v_fail = tmp_path / "v_fail.sh"
    v_fail.write_text("#!/usr/bin/env bash\necho AC-1\nexit 1\n", encoding="utf-8")
    v4_fail_issues, v4_fail_meta = run_v4_side_effect_probes(
        verify_script_path=v_fail,
        reference_dir=ref,
        base_dir=base,
        review={"side_effect_probes": [{"id": "P-NO-MUT", "kind": "no_repo_mutation", "target": "candidate"}]},
    )
    assert any(i["code"] == "V4_VERIFY_FAILED" for i in v4_fail_issues)
    assert v4_fail_meta["probes"][0]["verified"] is False

    # 3. V4 rejects verifier-self-fabricated side effects (verify.sh writing probe target itself)!
    v_fab = tmp_path / "v_fab.sh"
    v_fab.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\necho AC-1\n"
        f"{sys.executable} -c 'from op import inc; assert inc(4) == 5'\n"
        f'echo "fake" > "$TMPDIR/audit.log"\n',
        encoding="utf-8",
    )
    v4_fab_issues, v4_fab_meta = run_v4_side_effect_probes(
        verify_script_path=v_fab,
        reference_dir=ref,
        base_dir=base,
        review={"side_effect_probes": [{"id": "P-EXT", "kind": "external_state", "target": "audit.log"}]},
    )
    assert any(i["code"] == "V4_VERIFIER_SELF_FABRICATED_SIDE_EFFECT" for i in v4_fab_issues)
    assert v4_fab_meta["probes"][0]["verified"] is False

    # 4. Wire QA NEVER fabricates a skeleton when explicit review is passed without review_skeleton!
    repo = tmp_path / "repo_wire_skel"
    b_sha = _init_git_repo(repo, {"src/op.py": "def inc(x):\n    return x\n"})
    r_sha = _commit_files(repo, {"src/op.py": "def inc(x):\n    return x + 1\n"})
    res_no_skel = run_v2_wire_qa_check(
        verify_script=v_ok,
        repo_dir=repo,
        base_sha=b_sha,
        reference_sha=r_sha,
        contract={"task_id": "T-WIRE-SKEL", "change_type": "feature"},
        review={
            "task_id": "T-WIRE-SKEL",
            "ac_checks": [
                {
                    "ac_id": "AC-1",
                    "ac_kind": "change",
                    "declared_rung": "cpu_software_gl",
                    "positive_cases": ["inc(4)==5"],
                    "negative_cases": ["inc(4)!=4"],
                }
            ],
        },
        review_skeleton=None,
    )
    assert res_no_skel["verdict"] == "RED"
    assert res_no_skel["rejected_at_stage"] == "V0"
    assert res_no_skel["reason_code"] == "MISSING_REVIEW_SKELETON"
