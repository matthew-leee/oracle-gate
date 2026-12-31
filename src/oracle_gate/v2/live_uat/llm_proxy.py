"""Job 1B Mode (b): Capped ``TEST_APP_LLM_KEY`` Injection (``live_llm_call``)."""

from __future__ import annotations

import dataclasses
import http.server
import json
import pathlib
import socket
import subprocess
import threading
import time
import urllib.parse
from typing import Any, Callable, Mapping, Sequence

from ...yaml_io import canonical_sha256, sha256_text
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.rungs import enforce_verified_at_rung
from ..trust import LiveUATError, assert_zero_judge_or_vault_keys, utc_now_iso
from .causality import _is_blocked_ip
from .injection import ModelClassifierFn, scan_prompt_injection
from .net_proxy import _default_http_transport
from .replay import ephemeral_pristine_workspace, replay_subprocess_steps_clean


@dataclasses.dataclass(frozen=True)
class LLMBudgetCap:
    max_calls: int = 10
    max_total_tokens: int = 16_000
    max_cost_usd: float = 0.50
    min_usd_per_1k_tokens: float = 0.001


LLMProviderFn = Callable[[str, str], Mapping[str, Any]]


def resolve_capped_llm_api_key(
    explicit_key: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve capped Job 1B LLM key preferring ``TEST_APP_LLM_KEY`` with ``UAT_LLM_API_KEY`` fallback."""

    if env is not None:
        assert_zero_judge_or_vault_keys(env)
    for cand in (
        explicit_key,
        env.get("TEST_APP_LLM_KEY") if env is not None else None,
        env.get("UAT_LLM_API_KEY") if env is not None else None,
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return ""


def make_http_llm_provider(
    endpoint_url: str,
    *,
    model: str = "test-model",
    timeout_seconds: float = 15.0,
    allow_loopback_for_sandbox: bool = False,
    extra_headers: Mapping[str, str] | None = None,
    max_response_bytes: int = 262_144,
) -> LLMProviderFn:
    """Create a real stdlib HTTP/HTTPS provider for capped ``live_llm_call`` runs."""

    parsed = urllib.parse.urlsplit(endpoint_url)
    if parsed.scheme not in {"http", "https"}:
        raise LiveUATError("LLM_ENDPOINT_INVALID", f"unsupported scheme {parsed.scheme!r}")
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if not host:
        raise LiveUATError("LLM_ENDPOINT_INVALID", "missing host in LLM endpoint URL")
    if _is_blocked_ip(host, allow_loopback=allow_loopback_for_sandbox):
        raise LiveUATError("EGRESS_SSRF_BLOCKED", f"blocked IP target {host!r}")

    def _invoke(api_key: str, prompt: str) -> Mapping[str, Any]:
        if not allow_loopback_for_sandbox:
            try:
                infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise LiveUATError("EGRESS_DNS_FAILED", f"could not resolve {host!r}: {exc}") from exc
            for info in infos:
                resolved_ip = str(info[4][0])
                if _is_blocked_ip(resolved_ip, allow_loopback=False):
                    raise LiveUATError(
                        "EGRESS_SSRF_BLOCKED",
                        f"LLM host {host!r} resolved to blocked IP {resolved_ip}",
                    )
        req_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            **{str(k): str(v) for k, v in (extra_headers or {}).items()},
        }
        payload = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        try:
            status_code, _, raw_body = _default_http_transport(
                "POST", endpoint_url, req_headers, payload, timeout_seconds
            )
        except OSError as exc:
            raise LiveUATError("LLM_HTTP_TRANSPORT_ERROR", f"LLM HTTP call failed: {exc}") from exc
        if len(raw_body) > max_response_bytes:
            raise LiveUATError(
                "LLM_RESPONSE_TOO_LARGE",
                f"LLM response {len(raw_body)} bytes exceeds {max_response_bytes}",
            )
        if status_code < 200 or status_code >= 300:
            raise LiveUATError("LLM_HTTP_STATUS_ERROR", f"LLM endpoint returned HTTP {status_code}")
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LiveUATError("LLM_RESPONSE_INVALID_JSON", f"invalid JSON from LLM endpoint: {exc}") from exc
        if not isinstance(data, Mapping):
            raise LiveUATError("LLM_RESPONSE_INVALID_JSON", "LLM response payload must be a JSON object")

        text = ""
        if isinstance(data.get("text"), str):
            text = data["text"]
        elif isinstance(data.get("output"), str):
            text = data["output"]
        elif isinstance(data.get("response"), str):
            text = data["response"]
        elif isinstance(data.get("choices"), list) and data["choices"]:
            first = data["choices"][0]
            if isinstance(first, Mapping):
                msg = first.get("message")
                if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                    text = msg["content"]
                elif isinstance(first.get("text"), str):
                    text = first["text"]

        usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        raw_tokens = data.get("tokens", usage.get("total_tokens"))
        tokens = int(raw_tokens) if isinstance(raw_tokens, (int, float)) else max(1, (len(prompt) + len(text)) // 4)
        raw_cost = data.get("cost_usd", 0.0)
        cost_usd = float(raw_cost) if isinstance(raw_cost, (int, float)) else 0.0
        return {"text": text, "tokens": max(1, tokens), "cost_usd": max(0.0, cost_usd)}

    return _invoke


class CappedLLMRunner:
    """Executes live AI-feature calls with a capped ``TEST_APP_LLM_KEY`` only."""

    def __init__(
        self,
        *,
        test_app_llm_key: str,
        budget: LLMBudgetCap,
        provider: LLMProviderFn,
        env: Mapping[str, str] | None = None,
        forbidden_key_hashes: Sequence[str] = (),
        model_classifier: ModelClassifierFn | None = None,
    ) -> None:
        if env is not None:
            assert_zero_judge_or_vault_keys(env)
        if not test_app_llm_key or not test_app_llm_key.strip():
            raise LiveUATError(
                "MISSING_TEST_APP_LLM_KEY",
                "live_llm_call requires a non-empty capped TEST_APP_LLM_KEY",
            )
        key_hash = sha256_text(test_app_llm_key)
        if key_hash in set(forbidden_key_hashes):
            raise LiveUATError(
                "TEST_KEY_REUSES_JUDGE_OR_VAULT_KEY",
                "TEST_APP_LLM_KEY MUST be strictly isolated from Judge/Vault keys",
            )
        self._key = test_app_llm_key
        self._key_fingerprint = key_hash[:12]
        self.budget = budget
        self._provider = provider
        self._model_classifier = model_classifier
        self.calls: list[dict[str, Any]] = []
        self.injection_alerts: list[dict[str, Any]] = []
        self.tokens_used = 0
        self.cost_usd = 0.0

    def invoke(self, prompt: str) -> dict[str, Any]:
        if len(self.calls) >= self.budget.max_calls:
            raise LiveUATError("LLM_CALL_CAP_EXCEEDED", f"exceeded max_calls={self.budget.max_calls}")
        if self.tokens_used >= self.budget.max_total_tokens:
            raise LiveUATError(
                "LLM_TOKEN_CAP_EXCEEDED",
                f"exceeded max_total_tokens={self.budget.max_total_tokens}",
            )
        if self.cost_usd >= self.budget.max_cost_usd:
            raise LiveUATError(
                "LLM_COST_CAP_EXCEEDED",
                f"exceeded max_cost_usd={self.budget.max_cost_usd}",
            )

        raw = self._provider(self._key, prompt)
        response_text = str(raw.get("text", ""))
        est_tokens = max(1, (len(prompt) + len(response_text) + 3) // 4)
        tokens = max(int(raw.get("tokens", est_tokens)), est_tokens)
        min_cost = round((tokens / 1000.0) * self.budget.min_usd_per_1k_tokens, 6)
        cost = max(float(raw.get("cost_usd", 0.0)), min_cost)

        if self.tokens_used + tokens > self.budget.max_total_tokens:
            raise LiveUATError(
                "LLM_TOKEN_CAP_EXCEEDED",
                f"call would push total tokens to {self.tokens_used + tokens} > {self.budget.max_total_tokens}",
            )
        if self.cost_usd + cost > self.budget.max_cost_usd + 1e-9:
            raise LiveUATError(
                "LLM_COST_CAP_EXCEEDED",
                f"call would push cost to {self.cost_usd + cost:.4f} > {self.budget.max_cost_usd:.4f}",
            )

        self.tokens_used += tokens
        self.cost_usd += cost

        inj = scan_prompt_injection(
            response_text, source="live_llm_response", model_classifier=self._model_classifier
        )
        if inj["quarantined"]:
            self.injection_alerts.append(inj)

        record = {
            "seq": len(self.calls) + 1,
            "ts_utc": utc_now_iso(),
            "key_fingerprint": self._key_fingerprint,
            "prompt_sha256": sha256_text(prompt),
            "response_sha256": sha256_text(response_text),
            "tokens": tokens,
            "cost_usd": round(cost, 6),
            "prompt_injection_quarantined": inj["quarantined"],
        }
        self.calls.append(record)
        return {
            **record,
            "response_text": "[QUARANTINED_UNTRUSTED_OUTPUT]" if inj["quarantined"] else response_text,
        }

    def causal_output_delta(self) -> dict[str, Any]:
        distinct_prompts = {c["prompt_sha256"] for c in self.calls}
        distinct_responses = {c["response_sha256"] for c in self.calls}
        return {
            "causal_delta_observed": len(distinct_prompts) >= 2 and len(distinct_responses) >= 2,
            "call_count": len(self.calls),
            "tokens_used": self.tokens_used,
            "cost_usd": round(self.cost_usd, 6),
            "distinct_prompts": len(distinct_prompts),
            "distinct_responses": len(distinct_responses),
            "transcript_sha256": canonical_sha256(self.calls),
        }


class LocalCappedLLMProxy:
    """Real localhost HTTP LLM proxy routing SUT app AI calls through ``CappedLLMRunner``."""

    def __init__(self, llm_runner: CappedLLMRunner) -> None:
        self.llm_runner = llm_runner
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def __enter__(self) -> "LocalCappedLLMProxy":
        runner = self.llm_runner

        class _LLMProxyHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                req_path = urllib.parse.urlsplit(self.path).path.rstrip("/")
                is_openai = req_path == "/v1/chat/completions"
                is_legacy = req_path in {"/v1/llm", ""}
                if not is_openai and not is_legacy:
                    not_found = json.dumps({"error": "NOT_FOUND", "path": req_path}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(not_found)))
                    self.end_headers()
                    self.wfile.write(not_found)
                    return

                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length).decode("utf-8", "replace") if length > 0 else "{}"
                try:
                    req = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"invalid JSON")
                    return
                if not isinstance(req, Mapping):
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"JSON body must be an object")
                    return
                prompt = str(req.get("prompt") or "")
                if not prompt and isinstance(req.get("messages"), list):
                    prompt = "\n".join(str(m.get("content", "")) for m in req["messages"] if isinstance(m, Mapping))
                try:
                    res = runner.invoke(prompt)
                except LiveUATError as exc:
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    if is_openai:
                        err_payload = json.dumps(
                            {"error": {"message": exc.message, "type": exc.code, "code": exc.code}}
                        ).encode("utf-8")
                    else:
                        err_payload = json.dumps({"error": exc.code, "message": exc.message}).encode("utf-8")
                    self.send_header("Content-Length", str(len(err_payload)))
                    self.end_headers()
                    self.wfile.write(err_payload)
                    return
                if is_openai:
                    prompt_tokens = max(1, (len(prompt) + 3) // 4)
                    total_tokens = int(res["tokens"])
                    completion_tokens = max(1, total_tokens - prompt_tokens)
                    body = json.dumps(
                        {
                            "id": f"chatcmpl-oracle-{res['seq']}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": str(req.get("model") or "capped-uat-model"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": res["response_text"],
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": total_tokens,
                            },
                        }
                    ).encode("utf-8")
                else:
                    body = json.dumps(
                        {"text": res["response_text"], "tokens": res["tokens"], "cost_usd": res["cost_usd"]}
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LLMProxyHandler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def proxy_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/llm"

    @property
    def chat_completions_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/chat/completions"

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def run_app_through_capped_llm(
    *,
    app_steps: Sequence[Mapping[str, Any]],
    llm_runner: CappedLLMRunner,
    cwd: str | pathlib.Path,
    declared_rung: str = "live_sandbox",
    claimed_rung: str | None = None,
    measured_rung: str = "mocked_local",
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute SUT app steps in an isolated ephemeral workspace through ``LocalCappedLLMProxy``."""

    if not app_steps:
        raise LiveUATError("APP_STEPS_MISSING", "live_llm_call requires non-empty app_steps exercising the SUT")
    scrubbed, findings = build_scrubbed_env(source_env=env)
    if findings:
        raise LiveUATError("LLM_APP_UNSAFE_ENV", "; ".join(f["detail"] for f in findings))
    assert_zero_judge_or_vault_keys(scrubbed)

    src_cwd = pathlib.Path(cwd)
    step_records: list[dict[str, Any]] = []
    app_inputs: set[str] = set()
    app_outputs: set[str] = set()
    failed_steps: list[tuple[int, int]] = []

    with ephemeral_pristine_workspace(src_cwd, prefix="oracle-llm-run-") as run_dir:
        with LocalCappedLLMProxy(llm_runner) as proxy:
            run_env = dict(scrubbed)
            run_env["ORACLE_LLM_PROXY_URL"] = proxy.proxy_url
            run_env["ORACLE_LLM_BASE_URL"] = f"{proxy.base_url}/v1"
            run_env["ORACLE_LLM_CHAT_COMPLETIONS_URL"] = proxy.chat_completions_url
            run_env["TEST_APP_LLM_KEY"] = "proxy-mediated-capped-key"
            run_env["UAT_LLM_API_KEY"] = "proxy-mediated-capped-key"
            for idx, step in enumerate(app_steps, start=1):
                argv = [str(a) for a in (step.get("argv") or [])]
                if not argv:
                    raise LiveUATError("INVALID_APP_STEP", f"app_steps[{idx}] missing argv")
                stdin_text = str(step.get("stdin", ""))
                proc = subprocess.run(
                    argv,
                    input=stdin_text,
                    cwd=str(run_dir),
                    env=run_env,
                    capture_output=True,
                    text=True,
                    timeout=float(step.get("timeout_seconds", 30.0)),
                    check=False,
                )
                exp_rc = step.get("expect_exit_code")
                step_failed = (
                    int(proc.returncode) != int(exp_rc)
                    if exp_rc is not None
                    else proc.returncode != 0
                )
                out_sig = sha256_text(proc.stdout)
                err_sig = sha256_text(proc.stderr)
                if step_failed:
                    failed_steps.append((idx, proc.returncode, out_sig, err_sig))
                app_inputs.add(canonical_sha256({"argv": argv, "stdin": stdin_text}))
                app_outputs.add(out_sig)
                step_records.append(
                    {
                        "step": idx,
                        "argv": argv,
                        "exit_code": proc.returncode,
                        "stdout_sha256": out_sig,
                        "stderr_sha256": err_sig,
                    }
                )

    all_ok = not failed_steps
    replay_report: dict[str, Any] | None = None
    if failed_steps:
        first_fail_idx, orig_rc, orig_out_sha, orig_err_sha = failed_steps[0]
        replay_runner = CappedLLMRunner(
            test_app_llm_key=llm_runner._key,
            budget=llm_runner.budget,
            provider=llm_runner._provider,
            env=scrubbed,
            model_classifier=llm_runner._model_classifier,
        )
        with LocalCappedLLMProxy(replay_runner) as replay_proxy:
            rep_env = dict(scrubbed)
            rep_env["ORACLE_LLM_PROXY_URL"] = replay_proxy.proxy_url
            rep_env["ORACLE_LLM_BASE_URL"] = f"{replay_proxy.base_url}/v1"
            rep_env["ORACLE_LLM_CHAT_COMPLETIONS_URL"] = replay_proxy.chat_completions_url
            rep_env["TEST_APP_LLM_KEY"] = "proxy-mediated-capped-key"
            rep_env["UAT_LLM_API_KEY"] = "proxy-mediated-capped-key"
            replay_report = replay_subprocess_steps_clean(
                mode="live_llm_call",
                src_cwd=src_cwd,
                steps=app_steps,
                first_fail_index=first_fail_idx,
                original_exit_code=orig_rc,
                original_stdout_sha256=orig_out_sha,
                original_stderr_sha256=orig_err_sha,
                is_containerized=False,
                env=rep_env,
                prefix="oracle-llm-replay-",
            )

    honest_rung, rung_fc, _ = enforce_verified_at_rung(
        declared_rung=declared_rung,
        claimed_verified_at=claimed_rung or measured_rung,
        achieved_environment_rung=measured_rung,
    )
    delta = llm_runner.causal_output_delta()
    causal_ok = bool(
        all_ok and delta["causal_delta_observed"] and len(app_inputs) >= 2 and len(app_outputs) >= 2
    )
    return {
        "mode": "live_llm_call",
        "pass_authority": False,
        "verdict_authority": "EVIDENCE_ONLY",
        "vault_keys_present": False,
        "judge_keys_present": False,
        "app_exercised": True,
        "declared_rung": declared_rung,
        "verified_at": honest_rung,
        "rung_failure_class": rung_fc,
        "prompt_injection_alerts": llm_runner.injection_alerts,
        "calls": llm_runner.calls,
        "app_steps": step_records,
        "failure_discovered": not all_ok,
        "clean_container_replay": replay_report,
        **delta,
        "causal_delta_observed": causal_ok,
    }
