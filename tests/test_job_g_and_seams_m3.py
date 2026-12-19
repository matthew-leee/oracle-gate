"""M3 Wave 2 tests: runtime seams, Job G steps, build-first Red Proof."""

from __future__ import annotations

import copy
import http.client
import http.server
import json
import os
import pathlib
import shutil
import subprocess
import threading
import urllib.parse
from datetime import datetime, timezone

import pytest
from click.testing import CliRunner

from oracle_gate.archive_stage import export_sterile_archive
from oracle_gate.cli import cli
from oracle_gate.contract_validator import validate_contract
from oracle_gate.docker_runtime import SecretIsolationError, SutBuildError, UnpinnedImageError
from oracle_gate.hypothesis_grader import grade_contract_holdouts
from oracle_gate.job_g import (
    _archive_parts,
    compute_regressions_sha,
    run_job_g_pipeline,
    run_job_g_step1_build,
    run_job_g_step2a_prepare_oracle,
    run_job_g_step2b_grade,
    run_job_g_step3_verdict,
)
from oracle_gate.ledger import acquire_lease, reserve_grading_attempt
from oracle_gate.postgres_views import (
    InMemoryRoleSeparatedPostgres,
    RoleSeparatedCredentials,
    snapshot_oracle_views,
)
from oracle_gate.seams import (
    CliSeam,
    HttpSeam,
    LocalHttpSeam,
    LocalSubprocessCliSeam,
    SeamContext,
    SeamError,
    classify_observation,
    create_seam_invoker,
)
from oracle_gate.uds_twin import DigitalTwinServer, TwinUdsClient
from oracle_gate.validate_contract_runner import (
    render_grade_workflow,
    render_validate_contract_workflow,
    run_build_first_validate_contract,
)
from oracle_gate.yaml_io import dump_json, dump_yaml, load_yaml_file, load_yaml_text, sha256_bytes
from support import (
    GitRepo,
    base_config,
    build_contract,
    contract_state,
    static_gate_repo,
    write_contract_files,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOY_CLI = ROOT / "toys" / "toy-cli"
TOY_HTTP = ROOT / "toys" / "toy-http"
DIGEST = "sha256:" + "a" * 64
IMAGE_ID = "sha256:" + "b" * 64
HEAD_A = "a" * 40
BASE_A = "b" * 40
OTHER_SHA = "c" * 40
T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _toy_config(name: str, samples: int = 3) -> dict:
    config = copy.deepcopy(load_yaml_file(ROOT / "toys" / name / "oracle.config.yaml"))
    for lane in ("standard", "high-risk"):
        config["budgets"]["by_lane"][lane]["property_samples_regression"] = samples
        config["budgets"]["by_lane"][lane]["property_samples_ephemeral"] = samples
    return config


def _ok_builder(workspace_dir=None, config=None, **kwargs):
    return {"cli": DIGEST, "api": DIGEST}


def _attempt_state(contract=None):
    contract = contract or build_contract()
    state = contract_state(contract)
    lease = acquire_lease(state, run_id=1, head_sha=HEAD_A, now=T0)
    reservation = reserve_grading_attempt(
        state, contract=contract, config=base_config(), run_id=1,
        fencing_token=lease["fencing_token"], graded_base_sha=BASE_A,
        head_sha=HEAD_A, content_id="e" * 64, now=T0,
    )
    handoff = {
        "attempt_id": reservation["attempt_id"],
        "run_id": 1,
        "fencing_token": lease["fencing_token"],
        "head_sha": HEAD_A,
        "graded_base_sha": BASE_A,
        "head_tree_sha": "f" * 40,
        "content_id": "e" * 64,
        "regressions_sha": "a" * 64,
        "engine_lock_sha": "b" * 64,
        "contract_sha256": state.get("contract_sha256"),
    }
    return contract, state, lease["fencing_token"], reservation["attempt_id"], handoff


def _pass_raw(state, *, verdict="PASS", failures=None):
    return {
        "task_id": "TASK-2026-042",
        "lane": "standard",
        "change_type": "feature",
        "verdict": verdict,
        "graded_head_sha": HEAD_A,
        "summary": {"total_cases": 1, "passed": 1 if verdict == "PASS" else 0,
                    "failed": 0 if verdict == "PASS" else 1, "errored": 0},
        "failures": failures or [],
        "cases": [{"id": "CASE-A01", "ac_id": "AC-1", "category": "threshold_breach",
                   "invariant": "trip_unhealthy", "seam": "api",
                   "status": verdict, "failure_class": None if verdict == "PASS" else "SUT_CRASH_SIGNAL"}],
        "contract_sha256": state.get("contract_sha256"),
        "warnings": [],
        "ac_status_map": {"AC-1": verdict, "AC-2": verdict},
    }


# ---------------------------------------------------------------------------
# classify_observation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "observation,kwargs,expected_failure,expected_healthy",
    [
        ({"exit_code": 126}, {}, "HARNESS_OR_STARTUP_FAILURE", False),
        ({"exit_code": 127}, {}, "HARNESS_OR_STARTUP_FAILURE", False),
        ({"exit_code": 137}, {}, "SUT_CRASH_SIGNAL", False),
        ({"exit_code": 139}, {}, "SUT_CRASH_SIGNAL", False),
        ({"exit_code": 143}, {}, "SUT_CRASH_SIGNAL", False),
        ({"exit_code": -11}, {}, "SUT_CRASH_SIGNAL", False),
        ({"exit_code": 1, "stderr": "ModuleNotFoundError: No module named 'x'"}, {}, "HARNESS_OR_STARTUP_FAILURE", False),
        ({"exit_code": 1, "stderr": "SyntaxError: bad"}, {}, "HARNESS_OR_STARTUP_FAILURE", False),
        ({"timeout": True}, {}, "CASE_TIMEOUT", False),
        ({"exit_code": 124}, {}, "CASE_TIMEOUT", False),
        ({"http_status": 500, "sut_healthy": True}, {"crash_is_defect": True}, "BEHAVIORAL_ASSERTION_FAILURE", True),
        ({"http_status": 500, "sut_healthy": True}, {"crash_is_defect": False}, "HARNESS_OR_STARTUP_FAILURE", True),
        ({"http_status": 500, "sut_healthy": False}, {"crash_is_defect": True}, "HARNESS_OR_STARTUP_FAILURE", False),
        ({"http_status": 404, "sut_healthy": True}, {"red_proof_mode": "missing_capability", "ac_kind": "change", "change_type": "feature"}, "MISSING_CAPABILITY", True),
        ({"exit_code": 1, "stderr": "Traceback (most recent call last):\nValueError: boom", "sut_healthy": True}, {"crash_is_defect": True}, "BEHAVIORAL_ASSERTION_FAILURE", True),
        ({"exit_code": 1, "stderr": "Traceback (most recent call last):\nValueError: boom", "sut_healthy": True}, {"crash_is_defect": False}, "HARNESS_OR_STARTUP_FAILURE", True),
        ({"exit_code": 0, "stdout": {"text": "not-json"}, "sut_healthy": True}, {"expect_json": True}, "SUT_NON_JSON_OUTPUT", True),
    ],
)
def test_classify_observation_matrix(observation, kwargs, expected_failure, expected_healthy):
    result = classify_observation(observation, **kwargs)
    assert result["failure_class"] == expected_failure
    # Non-JSON on a started process keeps the caller's healthy signal when given.
    if expected_failure == "SUT_NON_JSON_OUTPUT":
        assert result["sut_healthy"] is True
    else:
        assert result["sut_healthy"] is expected_healthy
    assert result["result"] == expected_failure or expected_failure is None


def test_classify_observation_clean_404_without_missing_mode():
    result = classify_observation({"http_status": 404, "sut_healthy": True})
    assert result["failure_class"] is None
    assert result["sut_healthy"] is True


# ---------------------------------------------------------------------------
# CLI seam
# ---------------------------------------------------------------------------


def _cli_seam(workspace):
    return LocalSubprocessCliSeam(SeamContext(_toy_config("toy-cli"), workspace_dir=workspace))


def test_cli_seam_local_dedup_and_json():
    seam = _cli_seam(TOY_CLI)
    obs = seam.invoke({"argv": ["evaluate", "--samples", "40", "--errors", "30", "--qty", "40", "--price-cents", "1250"]}, {})
    assert obs["exit_code"] == 0
    assert obs["failure_class"] is None if "failure_class" in obs else True
    assert obs["stdout"]["json"]["healthy"] is False
    assert obs["stdout"]["json"]["fee_cents"] == 2500
    assert obs["command"].count("evaluate") == 1


def test_cli_seam_virtual_clock_variants():
    seam = _cli_seam(TOY_CLI)
    base = {"argv": ["evaluate", "--samples", "4", "--errors", "4", "--qty", "2", "--price-cents", "800"]}
    obs = seam.invoke(base, {"virtual_clock_env": {"VIRTUAL_CLOCK_ISO": "2026-09-09T01:02:03Z"}, "replay_mode_args": ["--clock"]})
    assert obs["stdout"]["json"]["evaluated_at"] == "2026-09-09T01:02:03Z"
    assert "--clock" in obs["command"]
    # String env name from seam config plus a clock value in the payload.
    obs2 = seam.invoke({**base, "clock": "2026-10-10T04:05:06Z"}, {"replay_mode_args": ["--clock"]})
    assert obs2["stdout"]["json"]["evaluated_at"] == "2026-10-10T04:05:06Z"


def test_cli_seam_dataset_ref_and_traversal_rejected():
    seam = _cli_seam(TOY_CLI)
    obs = seam.invoke({"argv": ["evaluate"]}, {"dataset_ref": "sample_batch.csv"})
    assert obs["exit_code"] == 0
    assert obs["stdout"]["json"]["rows_processed"] == 3
    assert obs["stdout"]["json"]["fee_cents"] == 1075
    traversal = seam.invoke({"argv": ["evaluate"]}, {"dataset_ref": "../secret.csv"})
    assert traversal.get("failure_class") == "HARNESS_OR_STARTUP_FAILURE"
    assert traversal["sut_healthy"] is False


def test_cli_seam_startup_and_runtime_crash_classification():
    boot = LocalSubprocessCliSeam(SeamContext(seam_config={"name": "x", "type": "cli", "service": "x",
                                                            "container_cmd": ["python3", "-c", "import definitely_missing_xyz"]},
                                              workspace_dir="."))
    obs = boot.invoke({"argv": []}, {})
    assert obs["exit_code"] != 0
    assert obs["failure_class"] == "HARNESS_OR_STARTUP_FAILURE"
    assert obs["sut_healthy"] is False

    crash_cfg = {"name": "x", "type": "cli", "service": "x",
                 "container_cmd": ["python3", "-c", "raise ValueError('boom')"]}
    crash_seam = LocalSubprocessCliSeam(SeamContext(seam_config=crash_cfg, workspace_dir="."))
    live = crash_seam.invoke({"argv": []}, {"crash_is_defect": True})
    assert live["failure_class"] == "BEHAVIORAL_ASSERTION_FAILURE"
    assert live["sut_healthy"] is True
    not_defect = crash_seam.invoke({"argv": []}, {"crash_is_defect": False})
    assert not_defect["failure_class"] == "HARNESS_OR_STARTUP_FAILURE"


class FakeDockerExecutor:
    def __init__(self):
        self.commands = []

    def run(self, cmd, *, env=None, timeout=None, cwd=None, input=None):
        self.commands.append(list(cmd))
        stdout = json.dumps({"healthy": False, "error_ratio": 0.75, "fee_cents": 2500,
                             "evaluated_at": "2026-01-01T00:00:00Z", "rows_processed": 1})
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout + "\n", stderr="")


class FakeTwinClient:
    def __init__(self):
        self.activated = None
        self.resets = 0

    def activate_scenario(self, registry_scenario, params=None, response_overrides=None):
        self.activated = registry_scenario
        return {"registry_scenario": registry_scenario}

    def reset(self):
        self.resets += 1
        return {"status": "reset"}

    def get_calls(self):
        return {"twin_name": "twin-broker", "counts": {"get_status": 2}, "calls": []}


def test_cli_seam_docker_mode_command_shape():
    fake = FakeDockerExecutor()
    seam = CliSeam(SeamContext(_toy_config("toy-cli"), service_image_id=IMAGE_ID, executor=fake, workspace_dir=TOY_CLI))
    obs = seam.invoke({"argv": ["evaluate", "--samples", "40", "--errors", "30", "--qty", "40", "--price-cents", "1250"]}, {})
    assert obs["exit_code"] == 0
    assert obs["stdout"]["json"]["healthy"] is False
    cmd = fake.commands[0]
    joined = " ".join(cmd)
    assert "--network=none" in cmd
    assert "--no-healthcheck" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert any(str(c).endswith(":/oracle-in:ro") for c in cmd)
    assert any(str(c).endswith(":/oracle-out:rw") for c in cmd)
    assert "docker.sock" not in joined and "/run/oracle-uds" not in joined
    idx = cmd.index(IMAGE_ID)
    assert cmd[idx + 1:] .count("evaluate") == 1


def test_cli_seam_docker_mode_with_twin_uses_sut_net():
    fake = FakeDockerExecutor()
    twin = FakeTwinClient()
    seam = CliSeam(SeamContext(_toy_config("toy-cli"), service_image_id=IMAGE_ID, executor=fake,
                               workspace_dir=TOY_CLI, twin_clients={"twin-broker": twin}))
    obs = seam.invoke(
        {"argv": ["evaluate", "--samples", "40", "--errors", "30", "--qty", "40", "--price-cents", "1250"],
         "twin_scenario": {"twin": "twin-broker", "registry_scenario": "default"}}, {})
    assert "--network=sut-net" in fake.commands[0]
    assert twin.activated == "default"
    assert twin.resets >= 1
    assert obs["twin_results"][0]["calls"] == 2
    assert "twin-broker" in obs["twin_call_logs"]


def test_unsupported_seam_types_fail_closed():
    with pytest.raises(SeamError) as caught:
        create_seam_invoker({"runtime_seams": [{"name": "web", "type": "browser", "service": "web"}]})
    assert caught.value.code == "UNSUPPORTED_CAPABILITY"
    with pytest.raises(SeamError) as caught2:
        LocalSubprocessCliSeam(SeamContext(seam_config={"name": "lib", "type": "library", "service": "lib"}))
    assert caught2.value.code == "UNSUPPORTED_CAPABILITY"


# ---------------------------------------------------------------------------
# HTTP seam helpers
# ---------------------------------------------------------------------------


def _serve(handler_cls):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.02), daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, thread, f"http://{host}:{port}"


def _stop(server, thread):
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


class _FiveHundredHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/healthz":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        if self.path == "/v1/evaluate":
            self._send(500, {"error": "boom"})
        else:
            self._send(404, {"error": "not found"})


def test_http_seam_local_toy_server_and_readiness_failure(tmp_path):
    invoker = create_seam_invoker(_toy_config("toy-http"), workspace_dir=TOY_HTTP)
    try:
        obs = invoker("api", {"method": "POST", "path": "/v1/evaluate",
                              "body": {"samples": 40, "errors": 30, "qty": 27}}, {})
        assert obs["response"]["status"] == 200
        assert obs["response"]["json"]["healthy"] is False
        assert obs["response"]["json"]["fee_cents"] == 135
        assert obs["sut_healthy"] is True
    finally:
        invoker.close()

    bad = LocalHttpSeam(SeamContext(seam_config={
        "name": "api", "type": "http", "service": "api",
        "container_cmd": ["python3", "-c", "import sys; sys.exit(3)"],
        "readiness": {"path": "/healthz", "expect_status": 200, "timeout_seconds": 3},
    }, workspace_dir=tmp_path))
    with pytest.raises(SeamError) as caught:
        bad.prepare()
    assert caught.value.code in {"SUT_READINESS_FAILED", "SUT_STARTUP_TIMEOUT", "SUT_CRASH_SIGNAL"}


def test_http_seam_500_live_vs_unhealthy_and_404_missing():
    server, thread, url = _serve(_FiveHundredHandler)
    try:
        cfg = _toy_config("toy-http")
        seam = LocalHttpSeam(SeamContext(cfg, seam_name="api", base_url=url, workspace_dir=TOY_HTTP))
        try:
            live = seam.invoke({"method": "POST", "path": "/v1/evaluate", "body": {"samples": 40, "errors": 30, "qty": 1}},
                               {"crash_is_defect": True})
            assert live["http_status"] == 500
            assert live["failure_class"] == "BEHAVIORAL_ASSERTION_FAILURE"
            assert live["sut_healthy"] is True
            not_defect = seam.invoke({"method": "POST", "path": "/v1/evaluate", "body": {"samples": 40, "errors": 30, "qty": 1}},
                                     {"crash_is_defect": False})
            assert not_defect["failure_class"] == "HARNESS_OR_STARTUP_FAILURE"
            missing = seam.invoke({"method": "POST", "path": "/v1/new-capability", "body": {}},
                                  {"red_proof_mode": "missing_capability", "ac_kind": "change", "change_type": "feature"})
            assert missing["failure_class"] == "MISSING_CAPABILITY"
            plain404 = seam.invoke({"method": "POST", "path": "/v1/new-capability", "body": {}}, {})
            assert plain404.get("failure_class") is None
            assert plain404["response"]["status"] == 404
        finally:
            seam.close()
    finally:
        _stop(server, thread)


def _twin_model():
    return {
        "twin_name": "twin-broker",
        "vendor_schema": "vendor.json",
        "control_transport": "uds",
        "data_port": 9001,
        "endpoints": [
            {"id": "get_status", "method": "GET", "path": "/v1/status",
             "success_status": 200, "default_response": {"status": "ok", "count": 1}},
        ],
        "scenarios": {"default": {}, "flaky": {"params": {"fail_count": 0}}},
        "drift_probe": {"enabled": False},
    }


def _vendor_schema():
    return {"type": "object", "properties": {"status": {"type": "string"}, "count": {"type": "integer"}},
            "additionalProperties": True}


def _twin_caller_handler(twin_url: str, sock: pathlib.Path):
    parsed = urllib.parse.urlsplit(twin_url)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/healthz":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
            try:
                conn.request("GET", "/v1/status")
                resp = conn.getresponse()
                resp.read()
                twin_status = resp.status
            finally:
                conn.close()
            scenario = TwinUdsClient(sock).health().get("active_scenario")
            self._send(200, {"id": "E1", "healthy": False, "fee_cents": 135,
                             "scenario": scenario, "twin_status": twin_status})

    return Handler


def _pg_backend():
    backend = InMemoryRoleSeparatedPostgres(
        RoleSeparatedCredentials.generate(),
        views={
            "oracle_views.v_evaluations_readonly": {
                "definition": "SELECT evaluation_id, state FROM evaluations",
                "columns": ["evaluation_id", "state"],
                "rows": [{"evaluation_id": "E1", "state": "UNHEALTHY"},
                         {"evaluation_id": "E2", "state": "HEALTHY"}],
            }
        },
    )
    return backend, snapshot_oracle_views(backend)


def test_http_seam_twin_uds_live_and_tcp_isolation(tmp_path):
    sock = tmp_path / "twin.sock"
    with DigitalTwinServer(_twin_model(), vendor_schema=_vendor_schema(), uds_path=sock,
                           data_host="127.0.0.1", data_port=0) as twin_server:
        server, thread, url = _serve(_twin_caller_handler(twin_server.base_url, sock))
        try:
            # TCP data plane must not expose the UDS control paths.
            conn = http.client.HTTPConnection("127.0.0.1", twin_server.data_port, timeout=5)
            try:
                conn.request("GET", "/_oracle/health")
                resp = conn.getresponse()
                assert resp.status == 404
                resp.read()
            finally:
                conn.close()
            cfg = _toy_config("toy-http")
            seam = LocalHttpSeam(SeamContext(
                cfg, seam_name="api", base_url=url, workspace_dir=TOY_HTTP,
                twin_clients={"twin-broker": TwinUdsClient(sock)},
            ))
            try:
                obs = seam.invoke(
                    {"method": "POST", "path": "/v1/evaluate", "body": {"samples": 40, "errors": 30, "qty": 27}},
                    {"twin_scenario": [{"twin": "twin-broker", "registry_scenario": "flaky"}],
                     "twin_assertions": [{"twin": "twin-broker", "endpoint_id": "get_status", "min_calls": 1, "max_calls": 1}]},
                )
                assert obs["response"]["json"]["scenario"] == "flaky"
                assert obs["response"]["json"]["twin_status"] == 200
                assert obs["twin_results"][0]["calls"] == 1
                # Reset after the case clears counts and restores the default scenario.
                calls = TwinUdsClient(sock).get_calls()
                assert calls["counts"]["get_status"] == 0
                assert TwinUdsClient(sock).health()["active_scenario"] == "default"
            finally:
                seam.close()
        finally:
            _stop(server, thread)


def test_http_seam_db_views_and_tamper_detection(tmp_path):
    backend, snapshots = _pg_backend()
    server, thread, url = _serve(_FiveHundredHandler)
    # Reuse a handler that returns a deterministic id on POST success.
    _stop(server, thread)

    class IdHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"status": "ok"} if self.path == "/healthz" else {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self._send(200, {"id": "E1", "healthy": False, "fee_cents": 135})

    server, thread, url = _serve(IdHandler)
    try:
        cfg = _toy_config("toy-http")
        seam = LocalHttpSeam(SeamContext(
            cfg, seam_name="api", base_url=url, workspace_dir=TOY_HTTP,
            postgres_backend=backend, view_snapshots=snapshots,
        ))
        assertion = [{"service": "db", "view": "oracle_views.v_evaluations_readonly",
                      "where": {"evaluation_id": {"eq": "$response.json.$.id"}},
                      "expect_rows": [{"state": {"eq": "UNHEALTHY"}}]}]
        try:
            obs = seam.invoke({"method": "POST", "path": "/v1/evaluate", "body": {"samples": 40, "errors": 30, "qty": 27}},
                              {"db_views": assertion})
            assert obs["db_view_results"][0]["passed"] is True
            assert not obs.get("db_view_tampered")
            backend.tamper_view("oracle_views.v_evaluations_readonly",
                                "SELECT evaluation_id, 'HEALTHY' AS state FROM evaluations")
            tampered = seam.invoke({"method": "POST", "path": "/v1/evaluate", "body": {"samples": 40, "errors": 30, "qty": 27}},
                                   {"db_views": assertion})
            assert tampered["db_view_tampered"] is True
            assert tampered["failure_class"] == "DB_VIEW_TAMPERED"
        finally:
            seam.close()
    finally:
        _stop(server, thread)


# ---------------------------------------------------------------------------
# Job G Step 1
# ---------------------------------------------------------------------------


def test_step1_zero_secrets_build_failure_and_timeout(tmp_path):
    with pytest.raises(SecretIsolationError):
        run_job_g_step1_build(TOY_CLI, _toy_config("toy-cli"), env={"GITHUB_TOKEN": "x"}, builder=_ok_builder)

    def failing(workspace_dir=None, config=None, **kwargs):
        raise SutBuildError("SUT_BUILD_FAILED", "compile boom", service_name="cli")

    failed = run_job_g_step1_build(TOY_CLI, _toy_config("toy-cli"), env={"PATH": "/usr/bin"}, builder=failing)
    assert failed["passed"] is False
    assert failed["failure_class"] == "SUT_BUILD_FAILED"
    assert failed["chargeable"] is True

    def timing_out(workspace_dir=None, config=None, **kwargs):
        raise subprocess.TimeoutExpired("docker build", 1)

    timed = run_job_g_step1_build(TOY_CLI, _toy_config("toy-cli"), env={"PATH": "/usr/bin"}, builder=timing_out)
    assert timed["failure_class"] == "SUT_BUILD_TIMEOUT"
    assert timed["chargeable"] is True

    ok = run_job_g_step1_build(TOY_CLI, _toy_config("toy-cli"), env={"PATH": "/usr/bin"}, builder=_ok_builder)
    assert ok["passed"] is True
    assert ok["built_images"]["cli"] == DIGEST
    assert ok["cache_scope_slug"].startswith("sut-")


def test_step1_verified_archive_extraction(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    repo.write("Dockerfile", "FROM scratch\n")
    repo.write("src/app.txt", "hello\n")
    head = repo.commit("base")
    archive = tmp_path / "sut-source.tar.zst"
    info = export_sterile_archive(repo.path, head, archive)
    seen = {}

    def builder(workspace_dir=None, config=None, **kwargs):
        seen["workspace"] = pathlib.Path(workspace_dir)
        return {"cli": DIGEST}

    result = run_job_g_step1_build(
        config={"services": [{"name": "cli"}]},
        env={"PATH": "/usr/bin"},
        sut_archive=archive, sut_archive_sha256=info["sha256"],
        work_dir=tmp_path / "work", builder=builder,
    )
    assert result["passed"] is True
    assert (seen["workspace"] / "src" / "app.txt").read_text() == "hello\n"
    mismatch = run_job_g_step1_build(
        env={"PATH": "/usr/bin"}, sut_archive=archive, sut_archive_sha256="0" * 64,
        work_dir=tmp_path / "work2", builder=_ok_builder,
    )
    assert mismatch["passed"] is False
    assert mismatch["failure_class"] == "SUT_BUILD_FAILED"


# ---------------------------------------------------------------------------
# Job G Step 2a
# ---------------------------------------------------------------------------


def _valid_lock():
    return {
        "schema_version": "1.0",
        "engine_repo": "owner/oracle-gate",
        "status": "promoted",
        "pinned_sha": "a" * 40,
        "pinned_image_digest": "sha256:" + "b" * 64,
        "promoted_by": "repo-owner",
    }


class IidFakeExecutor:
    def __init__(self):
        self.commands = []

    def run(self, cmd, *, env=None, timeout=None, cwd=None):
        self.commands.append(list(cmd))
        if "--iidfile" in cmd:
            pathlib.Path(cmd[cmd.index("--iidfile") + 1]).write_text(DIGEST + "\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def test_step2a_engine_lock_pins_regressions_and_iidfile(tmp_path):
    oracle_dir = tmp_path / "oracle"
    oracle_dir.mkdir()
    lock_bytes = dump_yaml(_valid_lock()).encode()
    (oracle_dir / "engine.lock").write_bytes(lock_bytes)
    lock_sha = sha256_bytes(lock_bytes)
    regr_dir = tmp_path / "regressions"
    regr_dir.mkdir()
    (regr_dir / "reg.yaml").write_text(dump_yaml([{
        "id": "REG-1", "ac_id": "AC-1", "category": "cat", "invariant": "inv", "seam": "cli",
        "input": {"argv": ["evaluate"]}, "expect": {"exit_code": {"eq": 0}},
    }]))
    pinned = f"python:3.12-slim@{'sha256:' + 'c' * 64}"
    result = run_job_g_step2a_prepare_oracle(
        oracle_dir,
        expected_engine_lock_sha=lock_sha,
        expected_regressions_sha=compute_regressions_sha(regr_dir),
        regressions_dir=regr_dir,
        trusted_images=[{"name": "grader", "image_ref": pinned}],
    )
    assert result["passed"] is True, result
    assert result["trusted_images"]["grader"] == "sha256:" + "c" * 64
    assert len(result["regressions"]) == 1

    mismatch = run_job_g_step2a_prepare_oracle(oracle_dir, expected_engine_lock_sha="0" * 64)
    assert mismatch["passed"] is False
    assert mismatch["code"] == "ORACLE_VERSION_MISMATCH"

    unpinned = run_job_g_step2a_prepare_oracle(trusted_images=[{"name": "grader", "image_ref": "python:3.12-slim"}])
    assert unpinned["passed"] is False
    assert unpinned["code"] == "UNPINNED_IMAGE"

    dockerfile = tmp_path / "Dockerfile.grader"
    dockerfile.write_text(f"FROM {pinned} AS base\n")
    built = run_job_g_step2a_prepare_oracle(
        trusted_images=[{"name": "grader", "dockerfile": str(dockerfile), "context": str(tmp_path)}],
        executor=IidFakeExecutor(), iid_dir=tmp_path / "iid",
    )
    assert built["passed"] is True, built
    assert built["trusted_images"]["grader"] == DIGEST
    assert "--no-cache" in built["commands"][0]
    assert "--iidfile" in built["commands"][0]


# ---------------------------------------------------------------------------
# Job G Step 2b + Step 3 + pipeline
# ---------------------------------------------------------------------------


class FakeOrchestrator:
    def __init__(self):
        self.created = []
        self.removed = []

    def create_internal_network(self, name="sut-net"):
        self.created.append(name)
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")

    def remove_network(self, name="sut-net"):
        self.removed.append(name)
        return subprocess.CompletedProcess([], 0, stdout="", stderr="")


def test_step2b_zero_secrets_grade_and_network_lifecycle(tmp_path):
    with pytest.raises(SecretIsolationError):
        run_job_g_step2b_grade(_toy_contract(), _toy_config("toy-cli"), workspace_dir=TOY_CLI,
                               env={"MY_SECRET_VALUE": "x"})
    fake_orch = FakeOrchestrator()
    result = run_job_g_step2b_grade(
        _toy_contract(), _toy_config("toy-cli"), workspace_dir=TOY_CLI,
        env={"PATH": os.environ.get("PATH", "/usr/bin")},
        private_out_dir=tmp_path / "private", orchestrator=fake_orch,
    )
    assert result["verdict"] == "PASS", result.get("failures")
    assert result["whitebox_hygiene"]["status"] == "NOT_RUN"
    assert pathlib.Path(result["private_raw_path"]).is_file()
    assert fake_orch.created == ["sut-net"]
    assert fake_orch.removed == ["sut-net"]


def _toy_contract():
    return load_yaml_file(TOY_CLI / "contracts" / "sample_contract.yaml")


def _step3_call(tmp_path, *, verdict="PASS", failures=None, pr_lookup=None, main_lookup=None, infra=False, token_override=None, **extra):
    contract, state, token, _attempt, handoff = _attempt_state()
    result = run_job_g_step3_verdict(
        contract, base_config(),
        state=state, state_path=tmp_path / "state.yaml",
        raw_bundle=_pass_raw(state, verdict=verdict, failures=failures),
        handoff=handoff,
        fencing_token=token_override if token_override is not None else token,
        contract_sha256=state.get("contract_sha256"),
        pr_lookup=pr_lookup,
        main_sha_lookup=main_lookup,
        infra_outage=infra,
        private_out_dir=tmp_path / "case",
        **extra,
    )
    return result, state


def test_step3_pass_settles_charges_and_releases(tmp_path):
    result, state = _step3_call(
        tmp_path,
        pr_lookup=lambda *a: {"state": "open", "head": {"sha": HEAD_A}},
        main_lookup=lambda *a: BASE_A,
    )
    assert result["passed"] is True
    assert result["settlement"]["outcome"] == "charged"
    assert state["retries_used"] == 1
    assert result["lease_released"] is True
    assert state["lease"] is None
    assert result["public_grade_payload"]["verdict"] == "PASS"
    assert result["external_id"].startswith("TASK-2026-042:")
    manifest = result["private_bundle"]
    assert manifest["retention_days"] == 14
    assert all(link["retention_days"] == 14 for link in manifest["artifact_links"])
    assert (tmp_path / "case" / "case-file.md").is_file()


def test_step3_toctou_discards_pass_and_refunds(tmp_path):
    superseded, state = _step3_call(
        tmp_path / "a",
        pr_lookup=lambda *a: {"state": "open", "head": {"sha": OTHER_SHA}},
        main_lookup=lambda *a: BASE_A,
    )
    assert superseded["passed"] is False
    assert superseded["status"] == "SUPERSEDED_BY_NEW_PUSH"
    assert superseded["computed_verdict"] == "PASS"
    assert superseded["settlement"]["outcome"] == "refunded"
    assert superseded["settlement"]["reason"] == "SUPERSEDED_BY_NEW_PUSH"
    assert superseded["public_grade_payload"]["verdict"] == "FAIL"
    assert state["retries_used"] == 0
    assert superseded["lease_released"] is True

    stale, state2 = _step3_call(
        tmp_path / "b",
        pr_lookup=lambda *a: {"state": "open", "head": {"sha": HEAD_A}},
        main_lookup=lambda *a: OTHER_SHA,
    )
    assert stale["status"] == "STALE_BASE_REBASE_REQUIRED"
    assert stale["settlement"]["outcome"] == "refunded"
    assert state2["retries_used"] == 0
    assert stale["lease_released"] is True


def test_step3_infra_refund_vs_crash_charge_and_fencing(tmp_path):
    crash_failure = [{"ac_id": "AC-1", "category": "threshold_breach", "invariant": "trip_unhealthy",
                      "seam": "api", "failure_class": "SUT_CRASH_SIGNAL", "source": "concrete"}]
    infra, state = _step3_call(tmp_path / "infra", verdict="FAIL", failures=crash_failure, infra=True)
    assert infra["settlement"]["outcome"] == "refunded"
    assert state["retries_used"] == 0

    charged, state2 = _step3_call(tmp_path / "charged", verdict="FAIL", failures=crash_failure)
    assert charged["settlement"]["outcome"] == "charged"
    assert state2["retries_used"] == 1

    fenced, state3 = _step3_call(tmp_path / "fenced", token_override=999)
    assert fenced["settlement"]["code"] == "FENCING_TOKEN_MISMATCH"
    assert fenced["lease_released"] is False
    assert state3["lease"] is not None


def test_step3_zero_leak_sanitizer_and_case_file(tmp_path):
    secret = "ZXQ-SECRET-TOKEN-98765"
    failures = [{"ac_id": "AC-1", "category": "threshold_breach", "invariant": "trip_unhealthy",
                 "seam": "api", "failure_class": "BEHAVIORAL_ASSERTION_FAILURE", "source": "concrete"}]
    contract, state, token, _attempt, handoff = _attempt_state()
    raw = _pass_raw(state, verdict="FAIL", failures=failures)
    raw["cases"][0]["input"] = {"argv": ["evaluate", "--token", secret]}
    raw["cases"][0]["observation"] = {"stderr": f"echoed {secret}", "stdout": {"text": secret}}
    result = run_job_g_step3_verdict(
        contract, base_config(), state=state, raw_bundle=raw, handoff=handoff,
        contract_sha256=state.get("contract_sha256"), private_out_dir=tmp_path / "case",
    )
    public_text = dump_json(result["public_grade_payload"])
    assert secret.encode() not in public_text.encode()
    assert result["public_grade_payload"]["verdict"] == "FAIL"
    assert result["case_file"]["verdict_banner"]["verdict"] == "FAIL"
    assert (tmp_path / "case" / "case-file.json").is_file()
    # Private bundle keeps raw evidence for the 14-day case file.
    assert secret in (tmp_path / "case" / "raw-results.json").read_text()


def test_pipeline_step1_failure_flows_to_step3_and_releases(tmp_path):
    contract = _toy_contract()
    contract_bytes = (TOY_CLI / "contracts" / "sample_contract.yaml").read_bytes()
    state = contract_state(contract)
    state["contract_sha256"] = sha256_bytes(contract_bytes)
    lease = acquire_lease(state, run_id=1, head_sha=HEAD_A, now=T0)
    reservation = reserve_grading_attempt(
        state, contract=contract, config=_toy_config("toy-cli"), run_id=1,
        fencing_token=lease["fencing_token"], graded_base_sha=BASE_A, head_sha=HEAD_A,
        content_id="e" * 64, now=T0,
    )
    handoff = {
        "attempt_id": reservation["attempt_id"], "run_id": 1,
        "fencing_token": lease["fencing_token"], "head_sha": HEAD_A,
        "graded_base_sha": BASE_A, "head_tree_sha": "f" * 40,
        "contract_sha256": state["contract_sha256"], "content_id": "e" * 64,
        "regressions_sha": "", "engine_lock_sha": "",
    }

    def failing_builder(workspace_dir=None, config=None, **kwargs):
        raise SutBuildError("SUT_BUILD_FAILED", "boom", service_name="cli")

    result = run_job_g_pipeline(
        contract, _toy_config("toy-cli"),
        handoff=handoff, state=state, state_path=tmp_path / "state.yaml",
        work_dir=tmp_path / "work", workspace_dir=TOY_CLI, builder=failing_builder,
        env={"PATH": "/usr/bin"}, private_out_dir=tmp_path / "case",
    )
    assert result["passed"] is False
    assert result["step1"]["failure_class"] == "SUT_BUILD_FAILED"
    assert result["step3"]["public_grade_payload"]["failures"][0]["failure_class"] == "SUT_BUILD_FAILED"
    assert result["step3"]["settlement"]["outcome"] == "charged"
    assert state["retries_used"] == 1
    assert result["lease_released"] is True
    assert state["lease"] is None
    assert (tmp_path / "case" / "case-file.md").is_file()


# ---------------------------------------------------------------------------
# Build-first Red Proof
# ---------------------------------------------------------------------------


def _buggy_cli_workspace(tmp_path):
    dest = tmp_path / "buggy-cli"
    shutil.copytree(TOY_CLI, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    cli_path = dest / "src" / "toy_cli" / "cli.py"
    text = cli_path.read_text()
    text = text.replace("healthy = error_ratio <= ERROR_RATIO_THRESHOLD", "healthy = True")
    cli_path.write_text(text)
    return dest


def _red_proof_run(tmp_path, workspace, contract=None, **kwargs):
    contract = contract or _toy_contract()
    bytes_value = (TOY_CLI / "contracts" / "sample_contract.yaml").read_bytes() if contract is _toy_contract() else dump_yaml(contract).encode()
    return run_build_first_validate_contract(
        contract, _toy_config("toy-cli", samples=2),
        contract_bytes=bytes_value, workspace_dir=workspace,
        builder=_ok_builder, env={"PATH": os.environ.get("PATH", "/usr/bin")}, **kwargs,
    )


def test_red_proof_buggy_main_passes_and_fixed_main_vacuous(tmp_path):
    buggy = _buggy_cli_workspace(tmp_path)
    result = _red_proof_run(tmp_path, buggy)
    assert result["passed"] is True, result["violations"]
    ac1 = [o for o in result["observations"] if o["ac_id"] == "AC-1"]
    assert any(o["result"] == "BEHAVIORAL_ASSERTION_FAILURE" for o in ac1)

    fixed = _red_proof_run(tmp_path / "fixed", TOY_CLI)
    assert fixed["passed"] is False
    assert "CONTRACT_VACUOUS" in [v["code"] for v in fixed["violations"]]


def test_red_proof_broken_preserve_and_all_preserve_bugfix(tmp_path):
    buggy = _buggy_cli_workspace(tmp_path)
    contract = _toy_contract()
    for case in contract["private_oracle_a"]["concrete_cases"]:
        if case["id"] == "CASE-A02":
            case["expect"]["stdout.json.$.healthy"] = {"eq": False}
    broken = run_build_first_validate_contract(
        contract, _toy_config("toy-cli", samples=2),
        contract_bytes=dump_yaml(contract).encode(), workspace_dir=buggy,
        builder=_ok_builder, env={"PATH": "/usr/bin"},
    )
    assert broken["passed"] is False
    assert "RED_PROOF_PRESERVE_FAILURE" in [v["code"] for v in broken["violations"]]

    contract2 = _toy_contract()
    contract2["public_packet"]["acceptance_criteria"][0]["ac_kind"] = "preserve"
    all_preserve = run_build_first_validate_contract(
        contract2, _toy_config("toy-cli", samples=2),
        contract_bytes=dump_yaml(contract2).encode(), workspace_dir=buggy,
        builder=_ok_builder, env={"PATH": "/usr/bin"}, opaque_hashes=True,
    )
    assert all_preserve["passed"] is False
    assert "CONTRACT_VACUOUS" in [v["code"] for v in all_preserve["violations"]]


def test_red_proof_boot_crash_rejected(tmp_path):
    buggy = _buggy_cli_workspace(tmp_path)
    cli_path = buggy / "src" / "toy_cli" / "cli.py"
    cli_path.write_text("import definitely_missing_module_xyz\n" + cli_path.read_text())
    result = _red_proof_run(tmp_path, buggy)
    assert result["passed"] is False
    assert "HARNESS_OR_STARTUP_FAILURE" in [v["code"] for v in result["violations"]]


def _single_change_contract(*, crash_is_defect=True):
    return build_contract(ac_kinds=("change",), crash_is_defect=crash_is_defect)


def test_red_proof_live_http500_and_cli_crash_accepted_when_defect(tmp_path):
    contract = _single_change_contract()

    def invoke500(seam_name, payload, meta):
        return {"response": {"status": 500, "json": {"error": "boom"}, "headers": {}, "text": "boom"},
                "http_status": 500, "sut_healthy": True,
                "failure_class": "BEHAVIORAL_ASSERTION_FAILURE" if meta.get("crash_is_defect") else "HARNESS_OR_STARTUP_FAILURE"}

    result = run_build_first_validate_contract(
        contract, base_config(), contract_bytes=dump_yaml(contract).encode(),
        workspace_dir=tmp_path, builder=_ok_builder, invoke_seam=invoke500, env={"PATH": "/usr/bin"},
    )
    assert result["passed"] is True, result["violations"]
    assert result["observations"][0]["http_status"] == 500

    def invoke_cli_crash(seam_name, payload, meta):
        return {"exit_code": 1, "stdout": {"text": "", "exit_code": 1},
                "stderr": "Traceback (most recent call last):\nValueError: boom\n",
                "sut_healthy": True, "cli_runtime_exception": True,
                "failure_class": "BEHAVIORAL_ASSERTION_FAILURE" if meta.get("crash_is_defect") else "HARNESS_OR_STARTUP_FAILURE"}

    result2 = run_build_first_validate_contract(
        contract, base_config(), contract_bytes=dump_yaml(contract).encode(),
        workspace_dir=tmp_path, builder=_ok_builder, invoke_seam=invoke_cli_crash, env={"PATH": "/usr/bin"},
    )
    assert result2["passed"] is True, result2["violations"]


def test_red_proof_bootstrap_and_docs_only_exemptions(tmp_path):
    bootstrap = build_contract(change_type="bootstrap", ac_kinds=("change", "preserve"))

    def invoke_pass(seam_name, payload, meta):
        return {"response": {"status": 200, "json": {"healthy": True}, "headers": {}, "text": "{}"},
                "sut_healthy": True}

    result = run_build_first_validate_contract(
        bootstrap, base_config(), contract_bytes=dump_yaml(bootstrap).encode(),
        workspace_dir=tmp_path, builder=_ok_builder, invoke_seam=invoke_pass, env={"PATH": "/usr/bin"},
    )
    assert result["passed"] is True, result["violations"]
    assert result["bootstrap_exempt"] is True

    docs = build_contract(lane="fast", change_type="docs_only", ac_kinds=(), include_smoke=False)
    called = {"value": False}

    def invoke_never(*args):
        called["value"] = True
        raise AssertionError("docs-only must not grade")

    result2 = run_build_first_validate_contract(
        docs, base_config(), contract_bytes=dump_yaml(docs).encode(),
        workspace_dir=tmp_path, builder=_ok_builder, invoke_seam=invoke_never, env={"PATH": "/usr/bin"},
    )
    assert result2["passed"] is True, result2["violations"]
    assert called["value"] is False
    assert result2["observations"] == []


def test_grade_factory_twin_and_db_views_together(tmp_path):
    sock = tmp_path / "twin.sock"
    backend, snapshots = _pg_backend()
    contract = build_contract(ac_kinds=("change",))
    case = contract["private_oracle_a"]["concrete_cases"][0]
    case["input"] = {"method": "POST", "path": "/v1/evaluate", "body": {"samples": 40, "errors": 30, "qty": 27}}
    case["expect"] = {
        "response.status": {"eq": 200},
        "response.json.$.healthy": {"eq": False},
        "twin_assertions": [{"twin": "twin-broker", "endpoint_id": "get_status", "min_calls": 1, "max_calls": 1}],
        "db_views": [{"service": "db", "view": "oracle_views.v_evaluations_readonly",
                      "where": {"evaluation_id": {"eq": "$response.json.$.id"}},
                      "expect_rows": [{"state": {"eq": "UNHEALTHY"}}]}],
    }
    case["twin_scenario"] = [{"twin": "twin-broker", "registry_scenario": "default"}]

    with DigitalTwinServer(_twin_model(), vendor_schema=_vendor_schema(), uds_path=sock,
                           data_host="127.0.0.1", data_port=0) as twin_server:
        server, thread, url = _serve(_twin_caller_handler(twin_server.base_url, sock))
        try:
            def run_grade():
                invoker = create_seam_invoker(
                    base_config(), contract=contract, workspace_dir=tmp_path,
                    base_url=url, local=True, twin_clients={"twin-broker": TwinUdsClient(sock)},
                    postgres_backend=backend, view_snapshots=snapshots,
                )
                try:
                    return grade_contract_holdouts(contract, "a" * 64, config=base_config(), invoke_seam=invoker)
                finally:
                    invoker.close()

            passed = run_grade()
            assert passed["verdict"] == "PASS", passed["cases"]
            backend.tamper_view("oracle_views.v_evaluations_readonly",
                                "SELECT evaluation_id, 'HEALTHY' AS state FROM evaluations")
            failed = run_grade()
            assert failed["verdict"] == "FAIL"
            assert failed["cases"][0]["failure_class"] == "DB_VIEW_TAMPERED"
        finally:
            _stop(server, thread)


# ---------------------------------------------------------------------------
# Workflow renderers
# ---------------------------------------------------------------------------


def _step_by_id(steps, step_id):
    return next(s for s in steps if s.get("id") == step_id)


def test_validate_contract_workflow_rendering_security():
    text_a = render_validate_contract_workflow()
    data_a = load_yaml_text(text_a)
    job = data_a["jobs"]["validate-contract"]
    assert "env" not in job or not job.get("env")
    steps = job["steps"]
    step1 = _step_by_id(steps, "step1_build")
    assert "ORACLE_JUDGE" not in json.dumps(step1)
    assert "GITHUB_TOKEN" not in json.dumps(step1)
    assert "checkout" not in json.dumps(step1)
    assert "ORACLE_JUDGE" not in text_a
    step2a = _step_by_id(steps, "step2a_prepare")
    assert "--no-cache" in step2a["run"] and "--iidfile" in step2a["run"]
    checkout = next(s for s in steps if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False
    step2b = _step_by_id(steps, "step2b_grade")
    assert "--internal" in step2b["run"] and "sut-net" in step2b["run"]
    assert "/run/oracle-uds" in step2b["run"]
    assert "run-red-proof" in step2b["run"]
    assert "secrets." not in json.dumps(step1) and "secrets." not in json.dumps(step2b)
    # Batch 2: hook-free bare fetch, sterile export, env-carried inputs.
    assert "|| true" not in text_a
    assert "TARGET_REPO_URL" not in text_a
    assert "git archive" not in text_a
    for step in steps:
        assert "permissions" not in step
        if step.get("run"):
            assert "${{ inputs." not in step["run"]
    fetch_a = _step_by_id(steps, "fetch_target_main")
    assert fetch_a["env"]["TARGET_REPO"] == "${{ inputs.target_repo }}"
    for flag in ("core.hooksPath=/dev/null", "core.fsmonitor=false", "core.symlinks=false", "protocol.file.allow=never"):
        assert flag in fetch_a["run"]
    assert "sut-main-bare" in fetch_a["run"]
    assert "export_sterile_archive" in fetch_a["run"]
    assert "ls-tree" in fetch_a["run"]
    checkout_steps = [s for s in steps if str(s.get("uses", "")).startswith("actions/checkout")]
    assert {s["with"]["ref"] for s in checkout_steps} == {"main", "regressions"}
    assert all(s["with"]["persist-credentials"] is False for s in checkout_steps)
    assert "sut-net-${{ github.run_id }}-${{ github.run_attempt }}" in step2b["run"]
    uses_list = [str(s.get("uses", "")) for s in steps]
    assert "actions/setup-python@v5" in uses_list
    assert uses_list.index("actions/setup-python@v5") < [s.get("id") for s in steps].index("step1_build")
    assert "oracle-gate" in text_a

    text_b = render_validate_contract_workflow(topology="B")
    data_b = load_yaml_text(text_b)
    steps_b = data_b["jobs"]["validate-contract"]["steps"]
    for step in steps_b:
        assert "permissions" not in step
    mint = _step_by_id(steps_b, "target_token")
    assert "ORACLE_JUDGE_APP_ID" in json.dumps(mint)
    assert "ORACLE_JUDGE_PRIVATE_KEY" in json.dumps(mint)
    assert "contents" in json.dumps(mint) and "read" in json.dumps(mint)
    fetch_b = _step_by_id(steps_b, "fetch_target_main")
    assert fetch_b["env"]["TARGET_REPO"] == "${{ inputs.target_repo }}"
    assert "sut-main-bare" in fetch_b["run"]
    assert "core.hooksPath=/dev/null" in fetch_b["run"]
    assert "|| true" not in text_b
    for step in steps_b[1:]:
        if step.get("id") not in {"target_token", "fetch_target_main"}:
            assert "ORACLE_JUDGE" not in json.dumps(step)


def test_grade_workflow_rendering_security():
    text = render_grade_workflow()
    data = load_yaml_text(text)
    assert data["concurrency"]["group"] == "grade-${{ inputs.target_repo }}-pr-${{ inputs.pr_number }}"
    assert data["concurrency"]["cancel-in-progress"] is False
    job_r = data["jobs"]["resolve-and-stage"]
    job_g = data["jobs"]["build-and-grade"]
    assert job_g["needs"] == ["resolve-and-stage"]
    assert job_g["if"] == "needs.resolve-and-stage.outputs.skip_job_g != 'true'"
    assert "env" not in job_g
    for key in ("oracle_repo_sha", "regressions_sha", "contract_sha256", "engine_lock_sha", "fencing_token", "skip_job_g"):
        assert key in job_r["outputs"]
    assert "persist-credentials: false" in text
    uploads = [s for s in job_r["steps"] + job_g["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact")]
    by_name = {s["with"]["name"]: s for s in uploads}
    assert by_name["sut-source"]["with"]["retention-days"] == 1
    assert by_name["private-case-file"]["with"]["retention-days"] == 14
    cleanup_r = next(s for s in job_r["steps"] if "release-lease" in str(s.get("run", "")))
    assert cleanup_r["if"] == "always() && (job.status != 'success' || steps.job_r.outputs.skip_job_g == 'true')"
    assert "--only-if-no-handoff" in cleanup_r["run"]
    cleanup_g = job_g["steps"][-1]
    assert cleanup_g["if"] == "always()"
    assert "oracle-gate release-lease" in cleanup_g["run"]
    assert "--only-if-no-handoff" not in cleanup_g["run"]
    step1 = _step_by_id(job_g["steps"], "step1_build")
    assert "secrets." not in json.dumps(step1)
    assert "checkout" not in json.dumps(step1)
    step3 = _step_by_id(job_g["steps"], "step3_verdict")
    assert "ORACLE_JUDGE_APP" in json.dumps(step3.get("env", {}))
    # Batch 2: clean write permissions, full output surface, artifact order.
    assert data["permissions"]["contents"] == "write"
    assert job_r["permissions"]["contents"] == "write"
    assert job_g["permissions"]["contents"] == "write"
    expected_outputs = {
        "oracle_repo_sha", "regressions_sha", "contract_sha256", "engine_lock_sha",
        "fencing_token", "lease_fencing_token", "skip_job_g", "attempt_id", "run_id",
        "head_sha", "base_sha", "head_tree_sha", "content_id", "sut_archive_sha256",
        "rc_archive_sha256", "external_id",
    }
    assert set(job_r["outputs"]) == expected_outputs
    assert len(job_r["outputs"]) == 16
    assert "ephemeral_seed" not in job_r["outputs"]
    assert "--help" not in text
    assert "ORACLE_JUDGE_APP_TOKEN" not in text
    assert "ORACLE_JUDGE_PRIVATE_KEY" in text
    assert "|| true" not in text
    all_steps = job_r["steps"] + job_g["steps"]
    for step in all_steps:
        if step.get("run"):
            assert "${{ inputs." not in step["run"]
    uploads_r = {s["with"]["name"]: s for s in job_r["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact")}
    assert uploads_r["sut-source"]["with"]["retention-days"] == 1
    assert uploads_r["rc-source"]["with"]["retention-days"] == 1
    assert uploads_r["job-r-handoff"]["with"]["retention-days"] == 1
    g_names = [s.get("name", "") for s in job_g["steps"]]
    g_ids = [s.get("id") for s in job_g["steps"]]
    step1_idx = g_ids.index("step1_build")
    assert any(str(s.get("uses", "")).startswith("actions/download-artifact") for s in job_g["steps"][:step1_idx])
    dl_names = [s["with"]["name"] for s in job_g["steps"][:step1_idx] if str(s.get("uses", "")).startswith("actions/download-artifact")]
    assert "sut-source" in dl_names and "rc-source" in dl_names and "job-r-handoff" in dl_names
    rc_dl = next(s for s in job_g["steps"] if s.get("with", {}).get("name") == "rc-source")
    assert "rc_archive_sha256" in str(rc_dl.get("if", ""))
    step1_g = _step_by_id(job_g["steps"], "step1_build")
    assert step1_g.get("continue-on-error") is True
    uses_g = [str(s.get("uses", "")) for s in job_g["steps"]]
    assert "actions/setup-python@v5" in uses_g
    assert uses_g.index("actions/setup-python@v5") < step1_idx
    step2b_g = _step_by_id(job_g["steps"], "step2b_grade")
    assert step2b_g["if"] == "steps.step1_build.outcome == 'success'"
    assert "sut-net-${{ github.run_id }}-${{ github.run_attempt }}" in step2b_g["run"]
    assert step3["if"] == "always()"
    for flag in ("--pr-state", "--pr-head-sha", "--current-main-sha"):
        assert flag in step3["run"]
    assert "--fencing-token" in cleanup_g["run"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_job_r_release_and_render(tmp_path):
    repo, base = static_gate_repo(tmp_path / "repo")
    repo.write("src/core.py", "VALUE = 2\n")
    repo.write("tests/test_core.py", "from src.core import VALUE\n\ndef test_value():\n    assert VALUE == 2\n")
    repo.write("tests/test_more.py", "from src.core import VALUE\n\ndef test_more():\n    assert VALUE == 2\n")
    head = repo.commit("head")
    contract = build_contract()
    contract_path, state_path, _state = write_contract_files(tmp_path / "meta", contract)
    out_handoff = tmp_path / "handoff.json"
    runner = CliRunner()
    result = runner.invoke(cli, [
        "job-r", "--repo-dir", str(repo.path), "--contract", str(contract_path),
        "--state", str(state_path), "--pr-number", "12", "--head-sha", head,
        "--run-id", "1", "--work-dir", str(tmp_path / "work"), "--out", str(out_handoff),
        "--regressions-sha", "a" * 40, "--engine-lock-sha", "b" * 40,
    ])
    assert result.exit_code == 0, result.output
    handoff = json.loads(out_handoff.read_text())
    assert handoff["passed"] is True
    assert handoff["status"] == "HANDOFF_TO_JOB_G"
    assert isinstance(handoff.get("base_config"), dict) and handoff["base_config"]
    assert (tmp_path / "work" / "sut-source.tar.zst").is_file()

    # release-lease retained-for-handoff, then unconditional release.
    retained = runner.invoke(cli, [
        "release-lease", "--state", str(state_path), "--only-if-no-handoff",
        "--fencing-token", str(handoff["fencing_token"]),
        "--job-status", "success", "--skip-job-g=false",
    ])
    assert retained.exit_code == 0, retained.output
    assert "released: False" in retained.output
    released = runner.invoke(cli, ["release-lease", "--state", str(state_path), "--fencing-token", str(handoff["fencing_token"])])
    assert released.exit_code == 0, released.output
    assert "released: True" in released.output

    rendered = runner.invoke(cli, ["render-workflow", "validate-contract"])
    assert rendered.exit_code == 0
    load_yaml_text(rendered.output)
    grade_out = tmp_path / "grade.yml"
    rendered2 = runner.invoke(cli, ["render-workflow", "grade", "--out", str(grade_out)])
    assert rendered2.exit_code == 0
    load_yaml_text(grade_out.read_text())


def test_cli_run_red_proof_and_job_g_verdict(tmp_path, monkeypatch):
    from oracle_gate.docker_runtime import find_forbidden_secret_vars

    for key in find_forbidden_secret_vars(os.environ):
        monkeypatch.delenv(key, raising=False)
    buggy = _buggy_cli_workspace(tmp_path)
    result_path = tmp_path / "rp.json"
    runner = CliRunner()
    result = runner.invoke(cli, [
        "run-red-proof", "--contract", str(TOY_CLI / "contracts" / "sample_contract.yaml"),
        "--config", str(TOY_CLI / "oracle.config.yaml"), "--repo-dir", str(buggy),
        "--local", "--out", str(result_path),
    ])
    # Full toy property budgets (32) make this slower; the exit code is the
    # production signal and the JSON carries the verdict.
    assert result.exit_code == 0, result.output + str(getattr(result, "exception", ""))
    payload = json.loads(result_path.read_text())
    assert payload["passed"] is True


def test_cli_job_g_verdict_step(tmp_path):
    contract, state, token, attempt, handoff = _attempt_state()
    state_path = tmp_path / "state.yaml"
    state_path.write_text(dump_yaml(state))
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(dump_yaml(contract))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(dump_yaml(base_config()))
    raw_path = tmp_path / "raw.yaml"
    raw_path.write_text(dump_yaml(_pass_raw(state)))
    out_path = tmp_path / "verdict.json"
    runner = CliRunner()
    result = runner.invoke(cli, [
        "job-g", "--step", "verdict", "--contract", str(contract_path), "--config", str(config_path),
        "--state", str(state_path), "--raw-results", str(raw_path),
        "--attempt-id", attempt, "--run-id", "1", "--fencing-token", str(token),
        "--head-sha", HEAD_A, "--base-sha", BASE_A, "--contract-sha256", state["contract_sha256"],
        "--pr-state", "open", "--pr-head-sha", HEAD_A, "--current-main-sha", BASE_A,
        "--private-out-dir", str(tmp_path / "case"), "--out", str(out_path),
    ])
    assert result.exit_code == 0, result.output + str(getattr(result, "exception", ""))
    payload = json.loads(out_path.read_text())
    assert payload["passed"] is True
    assert payload["lease_released"] is True
    help_result = runner.invoke(cli, ["twin-serve", "--help"])
    assert help_result.exit_code == 0
    assert "--uds-path" in help_result.output


def test_cli_existing_commands_still_present():
    runner = CliRunner()
    help_out = runner.invoke(cli, ["--help"])
    assert help_out.exit_code == 0
    for name in ("init", "validate-contract", "project-packet", "static-gate", "redteam-selftest"):
        # hidden selftest is absent from help text by design; check via --help of the command.
        if name == "redteam-selftest":
            assert runner.invoke(cli, [name, "--help"]).exit_code == 0
        else:
            assert name in help_out.output


# ---------------------------------------------------------------------------
# Batch 2 regression tests (independent security review follow-ups)
# ---------------------------------------------------------------------------

UT_IMAGE = "sha256:" + "d" * 64
RC_IMAGE = "sha256:" + "e" * 64
CLI_IMAGE = "sha256:" + "f" * 64


class _UnitFakeExecutor:
    def __init__(self, *, malformed=False):
        self.commands = []
        self.malformed = malformed

    def run(self, cmd, *, env=None, timeout=None, cwd=None):
        self.commands.append(list(cmd))
        junit_tokens = [str(c) for c in cmd if str(c).startswith("--junitxml=")]
        mounts = [str(c) for c in cmd if str(c).endswith(":/oracle-out:rw")]
        if junit_tokens and mounts:
            host_dir = mounts[0][: -len(":/oracle-out:rw")]
            fname = junit_tokens[0].split("=", 1)[1].rsplit("/", 1)[-1]
            target = pathlib.Path(host_dir) / fname
            if self.malformed:
                target.write_text("not xml <<<", encoding="utf-8")
            else:
                failed = RC_IMAGE in [str(c) for c in cmd]
                inner = '<failure message="boom">boom</failure>' if failed else ""
                target.write_text(
                    '<testsuites><testsuite name="t">'
                    f'<testcase classname="tests.test_more" name="test_added" file="tests/test_more.py">{inner}</testcase>'
                    "</testsuite></testsuites>",
                    encoding="utf-8",
                )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def _unit_setup(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    repo.write("src/core.py", "VALUE = 1\n")
    repo.write("tests/test_more.py", "def test_existing():\n    assert True\n")
    base = repo.commit("base")
    repo.write(
        "tests/test_more.py",
        "def test_existing():\n    assert True\n\n\ndef test_added():\n    assert True\n",
    )
    head = repo.commit("head")
    sut_ws = tmp_path / "sut-ws"
    (sut_ws / "tests").mkdir(parents=True)
    (sut_ws / "tests" / "test_more.py").write_text("def test_added():\n    assert True\n")
    rc_ws = tmp_path / "rc-ws"
    (rc_ws / "tests").mkdir(parents=True)
    (rc_ws / "tests" / "test_more.py").write_text("def test_added():\n    assert True\n")
    contract = {"task_id": "TASK-1", "lane": "standard", "change_type": "feature"}
    return repo, base, head, sut_ws, rc_ws, contract


def test_production_unit_tests_run_in_container_and_fail_closed(tmp_path):
    repo, base, head, sut_ws, rc_ws, contract = _unit_setup(tmp_path)
    config = _toy_config("toy-cli")
    fake = _UnitFakeExecutor()
    result = run_job_g_step2b_grade(
        contract, config, workspace_dir=sut_ws, rc_workspace_dir=rc_ws,
        repo_dir=repo.path, base_sha=base, head_sha=head,
        env={"PATH": os.environ.get("PATH", "/usr/bin")},
        private_out_dir=tmp_path / "private", executor=fake,
        service_image_ids={"cli": CLI_IMAGE, "unit_tests": UT_IMAGE, "rc-image": RC_IMAGE},
    )
    whitebox = result["whitebox_hygiene"]
    assert whitebox["passed"] is True, whitebox
    unit_cmds = [c for c in fake.commands if UT_IMAGE in c or RC_IMAGE in c]
    assert len(unit_cmds) == 2
    assert UT_IMAGE in unit_cmds[0] and RC_IMAGE in unit_cmds[1]
    for cmd in unit_cmds:
        assert "--network=none" in cmd
        assert "--read-only" in cmd
        assert "--no-healthcheck" in cmd
        assert "--security-opt=no-new-privileges:true" in cmd
        assert any(str(c).endswith(":/oracle-out:rw") for c in cmd)
        assert any(str(c).startswith("--junitxml=/oracle-out/oracle-") for c in cmd)
        assert any(str(c).startswith("--memory=") for c in cmd)
        assert any(str(c).startswith("--cpus=") for c in cmd)
        assert any(str(c).startswith("--pids-limit=") for c in cmd)
    assert not (sut_ws / ".oracle-junit").exists()

    fake2 = _UnitFakeExecutor()
    result2 = run_job_g_step2b_grade(
        contract, config, workspace_dir=sut_ws, rc_workspace_dir=rc_ws,
        repo_dir=repo.path, base_sha=base, head_sha=head,
        env={"PATH": os.environ.get("PATH", "/usr/bin")},
        private_out_dir=tmp_path / "private2", executor=fake2,
        service_image_ids={"cli": CLI_IMAGE},
    )
    wb2 = result2["whitebox_hygiene"]
    assert wb2["passed"] is False
    assert "UNIT_TEST_CONTAINER_REQUIRED" in wb2["failure_codes"]
    assert result2["verdict"] == "FAIL"
    assert not any(UT_IMAGE in c or RC_IMAGE in c for c in fake2.commands)

    fake3 = _UnitFakeExecutor(malformed=True)
    result3 = run_job_g_step2b_grade(
        contract, config, workspace_dir=sut_ws, rc_workspace_dir=rc_ws,
        repo_dir=repo.path, base_sha=base, head_sha=head,
        env={"PATH": os.environ.get("PATH", "/usr/bin")},
        private_out_dir=tmp_path / "private3", executor=fake3,
        service_image_ids={"cli": CLI_IMAGE, "unit_tests": UT_IMAGE, "rc-image": RC_IMAGE},
    )
    wb3 = result3["whitebox_hygiene"]
    assert wb3["passed"] is False
    assert "JUNIT_PARSE_ERROR" in wb3["failure_codes"]
    assert result3["verdict"] == "FAIL"


def test_step2a_secret_and_sut_charge_wiring(tmp_path):
    harness_failure = [{"ac_id": "AC-1", "category": "oracle_prepare", "invariant": "pinned",
                        "seam": "static", "failure_class": "HARNESS_OR_STARTUP_FAILURE", "source": "concrete"}]
    infra, state = _step3_call(
        tmp_path / "a", verdict="FAIL", failures=harness_failure,
        step2a_result={"passed": False, "code": "ORACLE_VERSION_MISMATCH",
                       "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
                       "reason": "INFRA_OUTAGE"},
    )
    assert infra["settlement"]["outcome"] == "refunded"
    assert infra["settlement"]["reason"] == "INFRA_OUTAGE"
    assert state["retries_used"] == 0

    secret, state2 = _step3_call(
        tmp_path / "b", verdict="FAIL", failures=harness_failure,
        step2a_result={"passed": False, "code": "SECRET_ISOLATION_VIOLATION",
                       "failure_class": "HARNESS_OR_STARTUP_FAILURE", "chargeable": False,
                       "reason": "INFRA_OUTAGE"},
    )
    assert secret["settlement"]["outcome"] == "refunded"
    assert state2["retries_used"] == 0

    timeout_failure = [dict(harness_failure[0], failure_class="SUT_BUILD_TIMEOUT", category="sut_build")]
    charged, state3 = _step3_call(tmp_path / "c", verdict="FAIL", failures=timeout_failure)
    assert charged["settlement"]["outcome"] == "charged"
    assert state3["retries_used"] == 1


def test_pipeline_step2a_mismatch_refunds(tmp_path):
    contract = _toy_contract()
    contract_bytes = (TOY_CLI / "contracts" / "sample_contract.yaml").read_bytes()
    state = contract_state(contract)
    state["contract_sha256"] = sha256_bytes(contract_bytes)
    lease = acquire_lease(state, run_id=1, head_sha=HEAD_A, now=T0)
    reservation = reserve_grading_attempt(
        state, contract=contract, config=_toy_config("toy-cli"), run_id=1,
        fencing_token=lease["fencing_token"], graded_base_sha=BASE_A,
        head_sha=HEAD_A, content_id="e" * 64, now=T0,
    )
    handoff = {
        "attempt_id": reservation["attempt_id"], "run_id": 1,
        "fencing_token": lease["fencing_token"], "head_sha": HEAD_A,
        "graded_base_sha": BASE_A, "head_tree_sha": "f" * 40,
        "contract_sha256": state["contract_sha256"], "content_id": "e" * 64,
        "regressions_sha": "", "engine_lock_sha": "",
    }
    oracle_dir = tmp_path / "oracle"
    oracle_dir.mkdir()
    (oracle_dir / "engine.lock").write_bytes(dump_yaml(_valid_lock()).encode())
    result = run_job_g_pipeline(
        contract, _toy_config("toy-cli"),
        handoff=handoff, state=state, state_path=tmp_path / "state.yaml",
        work_dir=tmp_path / "work", workspace_dir=TOY_CLI, builder=_ok_builder,
        oracle_repo_dir=oracle_dir, expected_engine_lock_sha="0" * 64,
        env={"PATH": "/usr/bin"}, private_out_dir=tmp_path / "case", local=True,
    )
    assert result["step2a"]["code"] == "ORACLE_VERSION_MISMATCH"
    assert result["step3"]["settlement"]["outcome"] == "refunded"
    assert result["step3"]["settlement"]["reason"] == "INFRA_OUTAGE"
    assert state["retries_used"] == 0
    assert result["lease_released"] is True


def test_presign_unavailable_fails_closed_refunded_never_green(tmp_path):
    missing_pr, state = _step3_call(
        tmp_path / "a", pr_lookup=lambda *a: None, main_lookup=lambda *a: BASE_A,
        require_presign_verify=True,
    )
    assert missing_pr["passed"] is False
    assert missing_pr["status"] == "PRESIGN_VERIFY_UNAVAILABLE"
    assert missing_pr["code"] == "PRESIGN_VERIFY_UNAVAILABLE"
    assert missing_pr["settlement"]["outcome"] == "refunded"
    assert missing_pr["settlement"]["reason"] == "INFRA_OUTAGE"
    assert missing_pr["public_grade_payload"]["verdict"] == "FAIL"
    assert state["retries_used"] == 0

    missing_main, state2 = _step3_call(
        tmp_path / "b",
        pr_lookup=lambda *a: {"state": "open", "head": {"sha": HEAD_A}},
        main_lookup=lambda *a: None, require_presign_verify=True,
    )
    assert missing_main["status"] == "PRESIGN_VERIFY_UNAVAILABLE"
    assert missing_main["settlement"]["outcome"] == "refunded"
    assert state2["retries_used"] == 0

    no_lookup, _state3 = _step3_call(tmp_path / "c", require_presign_verify=True)
    assert no_lookup["passed"] is False
    assert no_lookup["status"] == "PRESIGN_VERIFY_UNAVAILABLE"


class _RecordingExecutor:
    def __init__(self):
        self.commands = []

    def run(self, cmd, *, env=None, timeout=None, cwd=None):
        self.commands.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")


def test_seams_refuse_step1_twin_spoof_and_require_trusted_images(tmp_path):
    cfg = _toy_config("toy-http")
    fake = _RecordingExecutor()
    seam = HttpSeam(SeamContext(
        cfg, seam_name="api", workspace_dir=TOY_HTTP, executor=fake,
        service_image_ids={"api": DIGEST, "twin-spoof": IMAGE_ID},
    ))
    try:
        seam.prepare()
        flat = [str(c) for cmd in fake.commands for c in cmd]
        assert not any("/run/oracle-uds" in c for c in flat)
        assert IMAGE_ID not in flat
        assert DIGEST in flat
    finally:
        seam.close()

    fake2 = _RecordingExecutor()
    seam2 = HttpSeam(SeamContext(
        cfg, seam_name="api", workspace_dir=TOY_HTTP, executor=fake2,
        service_image_ids={"api": DIGEST}, trusted_images={"twin": IMAGE_ID},
    ))
    try:
        seam2.prepare()
        assert any("/run/oracle-uds" in str(c) and IMAGE_ID in [str(x) for x in cmd]
                   for cmd in fake2.commands for c in cmd)
    finally:
        seam2.close()

    seam3 = HttpSeam(SeamContext(
        cfg, seam_name="api", workspace_dir=TOY_HTTP, executor=_RecordingExecutor(),
        service_image_ids={"api": DIGEST}, trusted_images={"twin": "python:latest"},
    ))
    try:
        with pytest.raises(UnpinnedImageError):
            seam3.prepare()
    finally:
        seam3.close()


def test_seams_db_view_snapshot_captured_at_init_no_lazy_recapture(tmp_path):
    backend, _snapshots = _pg_backend()
    cfg = _toy_config("toy-http")
    seam = LocalHttpSeam(SeamContext(
        cfg, seam_name="api", workspace_dir=TOY_HTTP, postgres_backend=backend,
    ))
    assert seam.context.view_snapshots is not None
    assertion = [{"service": "db", "view": "oracle_views.v_evaluations_readonly",
                  "where": {"evaluation_id": {"eq": "E1"}},
                  "expect_rows": [{"state": {"eq": "UNHEALTHY"}}]}]
    backend.tamper_view("oracle_views.v_evaluations_readonly",
                        "SELECT evaluation_id, 'HEALTHY' AS state FROM evaluations")
    obs: dict = {}
    seam._evaluate_db_views(assertion, obs)
    assert obs.get("db_view_tampered") is True
    seam.context.view_snapshots = None
    obs2: dict = {}
    seam._evaluate_db_views(assertion, obs2)
    assert obs2.get("db_view_tampered") is True
    assert obs2["db_view_results"][0]["passed"] is False
    seam.close()


def test_superuser_truthy_string_fails_closed(tmp_path):
    from oracle_gate.capabilities import check_unsupported_capabilities

    cfg = base_config()
    cfg["runtime_seams"][0].setdefault("ephemeral_services", []).append(
        {"name": "db2", "sut_requires_superuser": "true"}
    )
    assert any(v["code"] == "UNSUPPORTED_CAPABILITY" for v in check_unsupported_capabilities(cfg))
    with pytest.raises(SeamError) as caught:
        create_seam_invoker(cfg, workspace_dir=tmp_path)
    assert caught.value.code == "UNSUPPORTED_CAPABILITY"


def test_job_g_refuses_head_workspace_config_and_scopes_archive_sha(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "oracle.config.yaml").write_text(
        dump_yaml({"marker": "evil", "services": [{"name": "evil"}]}), encoding="utf-8"
    )
    seen: dict = {}

    def builder(workspace_dir=None, config=None, **kwargs):
        seen["config"] = config
        return {"cli": DIGEST}

    trusted = {"marker": "trusted", "services": [{"name": "cli"}]}
    result = run_job_g_step1_build(
        ws, None, env={"PATH": "/usr/bin"}, builder=builder,
        handoff={"base_config": trusted},
    )
    assert result["passed"] is True, result
    assert result["config"]["marker"] == "trusted"
    assert seen["config"]["marker"] == "trusted"

    missing = run_job_g_step1_build(ws, None, env={"PATH": "/usr/bin"}, builder=builder)
    assert missing["passed"] is False
    assert missing["code"] == "MISSING_BASE_CONFIG"

    graded = run_job_g_step2b_grade({}, None, workspace_dir=ws, env={"PATH": "/usr/bin"})
    assert graded["verdict"] == "FAIL"
    assert graded["code"] == "MISSING_BASE_CONFIG"

    both = {"sut_archive_sha256": "a" * 64, "rc_archive_sha256": "b" * 64}
    assert _archive_parts(None, None, both, "sut_archive", "sut_source")[1] == "a" * 64
    assert _archive_parts(None, None, both, "rc_archive", "rc_source")[1] == "b" * 64
    only_sut = {"sut_archive_sha256": "a" * 64}
    assert _archive_parts(None, None, only_sut, "rc_archive", "rc_source")[1] is None


def test_bootstrap_day1_without_dockerfile_passes(tmp_path):
    bootstrap = build_contract(change_type="bootstrap", ac_kinds=("change", "preserve"))

    def bad_builder(**kwargs):
        raise AssertionError("bootstrap must skip the main build")

    def never_invoke(*args):
        raise AssertionError("bootstrap must skip the main Red Proof")

    result = run_build_first_validate_contract(
        bootstrap, base_config(), contract_bytes=dump_yaml(bootstrap).encode(),
        workspace_dir=tmp_path / "no-dockerfile-here", builder=bad_builder,
        invoke_seam=never_invoke, env={"PATH": "/usr/bin"},
    )
    assert result["passed"] is True, result["violations"]
    assert result["bootstrap_exempt"] is True
    assert result["step1"]["status"] == "SKIPPED"
    assert result["observations"] == []


def test_release_lease_cli_requires_fencing_token(tmp_path):
    _contract, state, token, _attempt, _handoff = _attempt_state()
    state_path = tmp_path / "state.yaml"
    state_path.write_text(dump_yaml(state), encoding="utf-8")
    runner = CliRunner()
    missing = runner.invoke(cli, ["release-lease", "--state", str(state_path)])
    assert missing.exit_code == 1
    ok = runner.invoke(cli, [
        "release-lease", "--state", str(state_path), "--fencing-token", str(token),
    ])
    assert ok.exit_code == 0, ok.output
    assert "released: True" in ok.output


# ---------------------------------------------------------------------------
# Round-2 audit fixes: workflow state lifecycle, infra refund, JUnit fail-closed
# ---------------------------------------------------------------------------


def test_grade_workflow_job_g_state_checkout_after_step2b():
    text = render_grade_workflow()
    data = load_yaml_text(text)
    job_r = data["jobs"]["resolve-and-stage"]
    job_g = data["jobs"]["build-and-grade"]
    # Job R operates on a real oracle-state checkout.
    r_checkouts = {
        s["with"]["path"]: s
        for s in job_r["steps"]
        if str(s.get("uses", "")).startswith("actions/checkout")
    }
    assert r_checkouts["oracle-repo"]["with"]["ref"] == "main"
    assert r_checkouts["oracle-repo"]["with"]["persist-credentials"] is False
    assert r_checkouts["oracle-state"]["with"]["ref"] == "state"
    assert r_checkouts["oracle-state"]["with"]["persist-credentials"] is False
    job_r_step = _step_by_id(job_r["steps"], "job_r")
    assert job_r_step["env"]["STATE_PATH"] == "oracle-state/state.yaml"
    assert job_r_step["env"]["CONTRACT_PATH"] == "oracle-repo/contract.yaml"
    assert '--contract "${CONTRACT_PATH}"' in job_r_step["run"]
    assert '--state "${STATE_PATH}"' in job_r_step["run"]
    auth_push = (
        'git -C oracle-state -c \'credential.helper=!f() { echo username=x-access-token; '
        'echo "password=$GITHUB_TOKEN"; }; f\' push origin HEAD:state'
    )
    cas_step = next(s for s in job_r["steps"] if "CAS lease update" in s.get("name", ""))
    assert auth_push in cas_step["run"]
    assert "diff --cached --quiet" in cas_step["run"]
    release_r = next(s for s in job_r["steps"] if "release-lease" in str(s.get("run", "")))
    assert "--only-if-no-handoff" in release_r["run"]
    assert '--state "${STATE_PATH}"' in release_r["run"]
    assert auth_push in release_r["run"]
    assert "diff --cached --quiet" in release_r["run"]

    steps = job_g["steps"]
    ids = [s.get("id") for s in steps]
    state_idx = next(
        i
        for i, s in enumerate(steps)
        if str(s.get("uses", "")).startswith("actions/checkout")
        and s.get("with", {}).get("ref") == "state"
        and s.get("with", {}).get("path") == "oracle-state"
    )
    assert ids.index("step2b_grade") < state_idx < ids.index("step3_verdict")
    state_step = steps[state_idx]
    assert state_step["if"] == "always()"
    assert state_step["with"]["persist-credentials"] is False
    assert state_step["with"]["token"] == "${{ github.token }}"
    # Step 1 and Step 2b stay isolated from oracle-state and from secrets.
    step1 = _step_by_id(steps, "step1_build")
    step2b = _step_by_id(steps, "step2b_grade")
    assert "oracle-state" not in json.dumps(step1)
    assert "oracle-state" not in json.dumps(step2b)
    assert "secrets." not in json.dumps(step1)
    assert "secrets." not in json.dumps(step2b)
    step3 = _step_by_id(steps, "step3_verdict")
    assert "--state oracle-state/state.yaml" in step3["run"]
    commit_step = next(
        s for s in steps if s.get("name") == "Commit state branch settlement update"
    )
    assert auth_push in commit_step["run"]
    assert "diff --cached --quiet" in commit_step["run"]
    assert "oracle-state/state.yaml" in commit_step["run"]
    release_g = steps[-1]
    assert "--state oracle-state/state.yaml" in release_g["run"]
    assert auth_push in release_g["run"]
    assert "diff --cached --quiet" in release_g["run"]
    # Zero unauthenticated pushes anywhere in the rendered workflow.
    assert "git -C oracle-state push origin" not in text
    assert "git push origin" not in text


def test_validate_contract_workflow_step1_config_and_step2b_paths():
    text = render_validate_contract_workflow()
    data = load_yaml_text(text)
    inputs = (data.get("on") or data.get(True))["workflow_dispatch"]["inputs"]
    assert inputs["contract_path"]["default"] == "contract.yaml"
    steps = data["jobs"]["validate-contract"]["steps"]
    step1 = _step_by_id(steps, "step1_build")
    assert step1.get("continue-on-error") is True
    assert "--config sut-main/oracle.config.yaml" in step1["run"]
    checkouts = {
        s["with"]["path"]: s
        for s in steps
        if str(s.get("uses", "")).startswith("actions/checkout")
    }
    assert checkouts["oracle-repo"]["with"]["ref"] == "main"
    assert checkouts["oracle-repo"]["with"]["persist-credentials"] is False
    assert checkouts["oracle-regressions"]["with"]["ref"] == "regressions"
    assert checkouts["oracle-regressions"]["with"]["persist-credentials"] is False
    assert checkouts["oracle-regressions"].get("continue-on-error") is True
    step2b = _step_by_id(steps, "step2b_grade")
    assert step2b["env"]["CONTRACT_PATH"] == "${{ inputs.contract_path }}"
    assert (
        'oracle-gate run-red-proof --contract "oracle-repo/${CONTRACT_PATH}" '
        "--config sut-main/oracle.config.yaml --workspace sut-main "
        "--regressions-dir oracle-regressions --out red-proof-result.json"
    ) in step2b["run"]
    help_out = CliRunner().invoke(cli, ["run-red-proof", "--help"])
    assert "--regressions-dir" in help_out.output


class _BoomExecutor:
    def __init__(self, exc):
        self.exc = exc
        self.commands = []

    def run(self, cmd, *, env=None, timeout=None, cwd=None):
        self.commands.append(list(cmd))
        raise self.exc


class _NoJunitExecutor:
    def __init__(self):
        self.commands = []

    def run(self, cmd, *, env=None, timeout=None, cwd=None):
        self.commands.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def test_unit_container_executor_infra_failure_tags_infra_outage():
    from oracle_gate.docker_runtime import DockerRuntimeError
    from oracle_gate.job_g import _run_unit_tests_container

    config = _toy_config("toy-cli")
    for exc in (OSError("docker daemon unreachable"), DockerRuntimeError("DOCKER_OUTAGE", "daemon down")):
        result = _run_unit_tests_container(UT_IMAGE, config, {"PATH": "/usr/bin"}, _BoomExecutor(exc))
        rows, passed, err, _cmd = result
        assert rows is None
        assert passed is False
        assert err == "INFRA_OUTAGE"
        assert result.code == "INFRA_OUTAGE"
        assert result.infra_error is True
        assert result.chargeable is False

    class _DaemonExitExecutor:
        def __init__(self, rc: int, stderr: str):
            self.rc = rc
            self.stderr = stderr

        def run(self, cmd, *, env=None, timeout=None, cwd=None):
            return subprocess.CompletedProcess(cmd, self.rc, stdout="", stderr=self.stderr)

    for rc, stderr in (
        (125, "docker: Error response from daemon: oci runtime error"),
        (1, "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?"),
    ):
        result = _run_unit_tests_container(UT_IMAGE, config, {"PATH": "/usr/bin"}, _DaemonExitExecutor(rc, stderr))
        assert result.infra_error is True
        assert result.chargeable is False
        assert result.code == "INFRA_OUTAGE"


def test_unit_container_and_local_missing_junit_fails_closed(tmp_path):
    from oracle_gate.job_g import _run_unit_tests_container, _run_unit_tests_local

    config = _toy_config("toy-cli")
    rows, passed, err, _cmd = _run_unit_tests_container(
        UT_IMAGE, config, {"PATH": "/usr/bin"}, _NoJunitExecutor()
    )
    assert (rows, passed, err) == (None, False, "JUNIT_XML_MISSING")

    local_config = {"unit_tests": {"command": ["python3", "-c", "import sys; sys.exit(0)"]}}
    rows_l, passed_l, err_l = _run_unit_tests_local(
        tmp_path, local_config, {"PATH": os.environ.get("PATH", "/usr/bin")}
    )
    assert (rows_l, passed_l, err_l) == (None, False, "JUNIT_XML_MISSING")


def test_step2b_unit_infra_failure_refunds_at_step3(tmp_path):
    repo, base, head, sut_ws, rc_ws, contract = _unit_setup(tmp_path)
    config = _toy_config("toy-cli")
    result = run_job_g_step2b_grade(
        contract, config, workspace_dir=sut_ws, rc_workspace_dir=rc_ws,
        repo_dir=repo.path, base_sha=base, head_sha=head,
        env={"PATH": os.environ.get("PATH", "/usr/bin")},
        private_out_dir=tmp_path / "private-infra",
        executor=_BoomExecutor(OSError("docker daemon unreachable")),
        service_image_ids={"cli": CLI_IMAGE, "unit_tests": UT_IMAGE, "rc-image": RC_IMAGE},
    )
    whitebox = result["whitebox_hygiene"]
    assert whitebox["passed"] is False
    assert whitebox["infra_error"] is True
    assert whitebox["chargeable"] is False
    assert "INFRA_OUTAGE" in whitebox["failure_codes"]
    assert result["infra_error"] is True
    assert result["code"] == "INFRA_OUTAGE"
    assert result["chargeable"] is False
    assert result["verdict"] == "FAIL"

    s_contract, state, token, _attempt, handoff = _attempt_state()
    step3 = run_job_g_step3_verdict(
        s_contract, base_config(),
        state=state, state_path=tmp_path / "state-infra.yaml",
        raw_bundle=result["raw_result_bundle"],
        step2b_result=result,
        handoff=handoff,
        fencing_token=token,
        contract_sha256=state.get("contract_sha256"),
        private_out_dir=tmp_path / "case-infra",
    )
    assert step3["settlement"]["outcome"] == "refunded"
    assert step3["settlement"]["reason"] == "INFRA_OUTAGE"
    assert state["retries_used"] == 0


def test_step2b_missing_junit_xml_fails_closed_not_vacuous_pass(tmp_path):
    repo, base, head, sut_ws, rc_ws, contract = _unit_setup(tmp_path)
    config = _toy_config("toy-cli")
    result = run_job_g_step2b_grade(
        contract, config, workspace_dir=sut_ws, rc_workspace_dir=rc_ws,
        repo_dir=repo.path, base_sha=base, head_sha=head,
        env={"PATH": os.environ.get("PATH", "/usr/bin")},
        private_out_dir=tmp_path / "private-nojunit",
        executor=_NoJunitExecutor(),
        service_image_ids={"cli": CLI_IMAGE, "unit_tests": UT_IMAGE, "rc-image": RC_IMAGE},
    )
    whitebox = result["whitebox_hygiene"]
    assert whitebox["passed"] is False
    assert "JUNIT_XML_MISSING" in whitebox["failure_codes"]
    assert "HEAD_UNIT_TESTS_FAILED" in whitebox["failure_codes"]
    assert result["verdict"] == "FAIL"


def test_cli_job_r_api_fixture_reclaim_records_fail_verdict(tmp_path):
    repo, base = static_gate_repo(tmp_path / "repo")
    repo.write("src/core.py", "VALUE = 2\n")
    repo.write("tests/test_core.py", "from src.core import VALUE\n\ndef test_value():\n    assert VALUE == 2\n")
    repo.write("tests/test_more.py", "from src.core import VALUE\n\ndef test_more():\n    assert VALUE == 2\n")
    head = repo.commit("head")
    contract = build_contract()
    contract_path, state_path, state = write_contract_files(tmp_path / "meta", contract)
    old_head = "1" * 40
    lease = acquire_lease(state, run_id=1, head_sha=old_head, now=T0)
    reserve_grading_attempt(
        state, contract=contract, config=base_config(), run_id=1,
        fencing_token=lease["fencing_token"], graded_base_sha=base,
        head_sha=old_head, content_id="e" * 64, now=T0,
    )
    state_path.write_text(dump_yaml(state), encoding="utf-8")
    fixture = {
        f"/repos/{contract['target_repo']}/commits/{old_head}/check-runs": {
            "total_count": 1,
            "check_runs": [
                {
                    "name": "oracle-grade",
                    "status": "completed",
                    "conclusion": "failure",
                    "completed_at": "2026-01-01T01:00:00Z",
                    "app": {"id": 7},
                }
            ],
        }
    }
    fixture_path = tmp_path / "api-fixture.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(cli, [
        "job-r", "--repo-dir", str(repo.path), "--contract", str(contract_path),
        "--state", str(state_path), "--pr-number", "12", "--head-sha", head,
        "--run-id", "2", "--work-dir", str(tmp_path / "work"),
        "--out", str(tmp_path / "handoff.json"),
        "--api-fixture", str(fixture_path),
        "--regressions-sha", "a" * 40, "--engine-lock-sha", "b" * 40,
    ])
    assert result.exit_code == 0, result.output + str(getattr(result, "exception", ""))
    persisted = load_yaml_file(state_path)
    first_event = persisted["ledger_events"][0]
    assert first_event["verdict"] == "FAIL"
    assert first_event["status"] == "charged"
    assert first_event["reason"] == "RECLAIMED_VERDICT_POSTED"
    assert persisted["last_verdict"] == "FAIL"
    assert persisted["retries_used"] == 1
