"""Job 1B Mode (a): Phase B Scoped Egress Broker + Wire Log Capture (``live_net_or_api``)."""

from __future__ import annotations

import dataclasses
import hashlib
import http.client
import http.server
import json
import pathlib
import select
import socket
import subprocess
import threading
import time
import urllib.parse
from typing import Any, Callable, Mapping, Sequence

from ...yaml_io import canonical_sha256, sha256_bytes, sha256_text
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.rungs import enforce_verified_at_rung
from ..trust import LiveUATError, assert_zero_judge_or_vault_keys, utc_now_iso
from .causality import _is_blocked_ip, measure_network_endpoint_rung
from .injection import ModelClassifierFn, scan_prompt_injection
from .replay import ephemeral_pristine_workspace, replay_subprocess_steps_clean


@dataclasses.dataclass(frozen=True)
class EgressPolicy:
    """Strict allowlist policy for Phase B scoped internet/API egress."""

    allowed_hosts: tuple[str, ...]
    allowed_verbs: tuple[str, ...] = ("GET", "POST")
    allowed_ports: tuple[int, ...] = (80, 443)
    max_requests: int = 20
    max_response_bytes: int = 262_144
    timeout_seconds: float = 10.0
    allow_loopback_for_sandbox: bool = False
    inject_auth_header: str | None = None
    inject_auth_scheme: str = "Bearer"
    inject_auth_hosts: tuple[str, ...] = ()


WireTransportFn = Callable[
    [str, str, dict[str, str], bytes | None, float],
    tuple[int, dict[str, str], bytes],
]

SENSITIVE_HEADER_NAMES: frozenset[str] = frozenset(
    {"authorization", "proxy-authorization", "x-api-key", "cookie", "set-cookie"}
)


def _host_allowed(host: str, allowed_hosts: Sequence[str]) -> bool:
    norm = host.lower().rstrip(".")
    for pattern in allowed_hosts:
        cand = pattern.lower().rstrip(".")
        if cand.startswith("*."):
            suffix = cand[1:]
            if norm.endswith(suffix) and len(norm) > len(suffix):
                return True
        elif norm == cand:
            return True
    return False


def _redact_headers(
    headers: Mapping[str, str],
    *,
    extra_sensitive: Sequence[str] = (),
) -> dict[str, str]:
    sensitive = SENSITIVE_HEADER_NAMES | {h.lower() for h in extra_sensitive if h}
    out: dict[str, str] = {}
    for k, v in sorted(headers.items()):
        if k.lower() in sensitive:
            out[k] = f"<REDACTED sha256={sha256_text(v)[:12]}>"
        else:
            out[k] = v
    return out


def _parse_connect_authority(authority: str) -> tuple[str, int]:
    raw = (authority or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        raise LiveUATError("EGRESS_CONNECT_MALFORMED", f"invalid CONNECT target {authority!r}")
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1 or end + 2 > len(raw) or raw[end + 1] != ":":
            raise LiveUATError("EGRESS_CONNECT_MALFORMED", f"invalid IPv6 CONNECT target {authority!r}")
        host = raw[1:end]
        port_str = raw[end + 2 :]
    else:
        if ":" not in raw:
            raise LiveUATError("EGRESS_CONNECT_MALFORMED", f"CONNECT target missing port: {authority!r}")
        host, port_str = raw.rsplit(":", 1)
    if not host or not port_str.isdigit():
        raise LiveUATError("EGRESS_CONNECT_MALFORMED", f"invalid CONNECT host:port {authority!r}")
    port = int(port_str)
    if port < 1 or port > 65535:
        raise LiveUATError("EGRESS_CONNECT_MALFORMED", f"invalid CONNECT port {port}")
    return host, port


def _default_http_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw_body = resp.read()
        resp_headers = {k: v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw_body
    finally:
        conn.close()


class ScopedEgressBroker:
    """Phase B scoped egress broker capturing wire transcripts and enforcing quotas."""

    def __init__(
        self,
        policy: EgressPolicy,
        *,
        transport: WireTransportFn | None = None,
        env: Mapping[str, str] | None = None,
        model_classifier: ModelClassifierFn | None = None,
        sandbox_api_key: str | None = None,
        forbidden_key_hashes: Sequence[str] = (),
    ) -> None:
        if env is not None:
            assert_zero_judge_or_vault_keys(env)
        self.policy = policy
        self._transport = transport or _default_http_transport
        self._model_classifier = model_classifier
        self._sandbox_api_key: str | None = None
        self._extra_sensitive_headers: tuple[str, ...] = ()
        if policy.inject_auth_header is not None:
            hdr_name = str(policy.inject_auth_header).strip()
            if not hdr_name or any(c in hdr_name for c in ("\r", "\n", ":", " ", "\t")):
                raise LiveUATError(
                    "EGRESS_INVALID_AUTH_HEADER",
                    f"invalid inject_auth_header name {policy.inject_auth_header!r}",
                )
            if not sandbox_api_key or not sandbox_api_key.strip():
                raise LiveUATError(
                    "MISSING_LIVE_TEST_SANDBOX_KEY",
                    "live_net_or_api policy requested inject_auth_header without LIVE_TEST_SANDBOX_KEY",
                )
            if sha256_text(sandbox_api_key) in set(forbidden_key_hashes):
                raise LiveUATError(
                    "SANDBOX_KEY_REUSES_JUDGE_OR_VAULT_KEY",
                    "LIVE_TEST_SANDBOX_KEY MUST be strictly isolated from Judge/Vault keys",
                )
            self._sandbox_api_key = sandbox_api_key.strip()
            self._extra_sensitive_headers = (hdr_name,)
        self._lock = threading.Lock()
        self.wire_log: list[dict[str, Any]] = []
        self.injection_alerts: list[dict[str, Any]] = []
        self._total_bytes = 0

    def _validate_target_host_port(self, host: str, port: int, *, resolve_dns: bool) -> str:
        if not host or not _host_allowed(host, self.policy.allowed_hosts):
            raise LiveUATError("EGRESS_HOST_DENIED", f"host {host!r} not in Phase B allowlist")
        if port not in self.policy.allowed_ports:
            raise LiveUATError("EGRESS_PORT_DENIED", f"port {port} not in allowlist")
        if _is_blocked_ip(host, allow_loopback=self.policy.allow_loopback_for_sandbox):
            raise LiveUATError("EGRESS_SSRF_BLOCKED", f"blocked IP target {host!r}")

        connect_ip = host
        if resolve_dns and not self.policy.allow_loopback_for_sandbox:
            try:
                infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise LiveUATError("EGRESS_DNS_FAILED", f"could not resolve {host!r}: {exc}") from exc
            if not infos:
                raise LiveUATError("EGRESS_DNS_FAILED", f"no DNS records for {host!r}")
            for info in infos:
                resolved_ip = str(info[4][0])
                if _is_blocked_ip(resolved_ip, allow_loopback=False):
                    raise LiveUATError(
                        "EGRESS_SSRF_BLOCKED",
                        f"host {host!r} resolved to blocked private/metadata IP {resolved_ip}",
                    )
            connect_ip = str(infos[0][4][0])
        return connect_ip

    def authorize_connect(self, host: str, port: int) -> tuple[str, int]:
        """Validate a CONNECT tunnel target against allowlists, SSRF blocks, and call quota."""

        with self._lock:
            if len(self.wire_log) >= self.policy.max_requests:
                raise LiveUATError(
                    "EGRESS_QUOTA_EXCEEDED",
                    f"request count reached max_requests={self.policy.max_requests}",
                )
        connect_ip = self._validate_target_host_port(host, port, resolve_dns=True)
        return connect_ip, port

    def record_connect_tunnel(
        self,
        *,
        host: str,
        port: int,
        req_headers: Mapping[str, str],
        upstream_bytes: int,
        upstream_sha256: str,
        downstream_bytes: int,
        downstream_sha256: str,
        latency_ms: int,
        quota_truncated: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._total_bytes += downstream_bytes
            entry = {
                "seq": len(self.wire_log) + 1,
                "ts_utc": utc_now_iso(),
                "method": "CONNECT",
                "url": f"https://{host}:{port}",
                "host": host,
                "port": port,
                "tunnel": True,
                "request_headers": _redact_headers(
                    req_headers, extra_sensitive=self._extra_sensitive_headers
                ),
                "request_bytes": int(upstream_bytes),
                "request_body_sha256": upstream_sha256,
                "status_code": 200,
                "response_headers": {},
                "response_bytes": int(downstream_bytes),
                "response_body_sha256": downstream_sha256,
                "latency_ms": max(0, int(latency_ms)),
                "quota_truncated": bool(quota_truncated),
                "prompt_injection_quarantined": False,
            }
            self.wire_log.append(entry)
            return entry

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        body: bytes | str | None = None,
    ) -> dict[str, Any]:
        verb = method.upper().strip()
        if verb not in {v.upper() for v in self.policy.allowed_verbs}:
            raise LiveUATError("EGRESS_VERB_DENIED", f"HTTP verb {verb!r} not in allowlist")
        with self._lock:
            if len(self.wire_log) >= self.policy.max_requests:
                raise LiveUATError(
                    "EGRESS_QUOTA_EXCEEDED",
                    f"request count reached max_requests={self.policy.max_requests}",
                )

        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in {"http", "https"}:
            raise LiveUATError("EGRESS_SCHEME_DENIED", f"unsupported scheme {parsed.scheme!r}")
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._validate_target_host_port(
            host, port, resolve_dns=(self._transport is _default_http_transport)
        )

        raw_req_body = body.encode("utf-8") if isinstance(body, str) else body
        req_headers = dict(headers or {})
        if self.policy.inject_auth_header and self._sandbox_api_key:
            auth_hosts = self.policy.inject_auth_hosts or self.policy.allowed_hosts
            if _host_allowed(host, auth_hosts):
                scheme = self.policy.inject_auth_scheme.strip()
                header_val = f"{scheme} {self._sandbox_api_key}" if scheme else self._sandbox_api_key
                req_headers[self.policy.inject_auth_header] = header_val
        t0 = time.monotonic()
        status_code, resp_headers, raw_resp_body = self._transport(
            verb, url, req_headers, raw_req_body, self.policy.timeout_seconds
        )
        latency_ms = max(0, int((time.monotonic() - t0) * 1000))

        if len(raw_resp_body) > self.policy.max_response_bytes:
            raise LiveUATError(
                "EGRESS_RESPONSE_TOO_LARGE",
                f"response {len(raw_resp_body)} bytes exceeds cap {self.policy.max_response_bytes}",
            )

        resp_text = raw_resp_body.decode("utf-8", errors="replace")
        inj = scan_prompt_injection(
            {"body": resp_text, "headers": resp_headers},
            source=f"wire:{verb}:{host}",
            model_classifier=self._model_classifier,
        )

        with self._lock:
            self._total_bytes += len(raw_resp_body)
            if inj["quarantined"]:
                self.injection_alerts.append(inj)

            entry = {
                "seq": len(self.wire_log) + 1,
                "ts_utc": utc_now_iso(),
                "method": verb,
                "url": url,
                "host": host,
                "port": port,
                "request_headers": _redact_headers(
                    req_headers, extra_sensitive=self._extra_sensitive_headers
                ),
                "request_body_sha256": sha256_bytes(raw_req_body or b""),
                "status_code": int(status_code),
                "response_headers": _redact_headers(
                    resp_headers, extra_sensitive=self._extra_sensitive_headers
                ),
                "response_bytes": len(raw_resp_body),
                "response_body_sha256": sha256_bytes(raw_resp_body),
                "latency_ms": latency_ms,
                "prompt_injection_quarantined": inj["quarantined"],
            }
            self.wire_log.append(entry)
        return {
            **entry,
            "body_text": "[QUARANTINED_UNTRUSTED_OUTPUT]" if inj["quarantined"] else resp_text,
        }

    def measured_rung(self) -> str:
        urls = [str(e.get("url", "")) for e in self.wire_log]
        return measure_network_endpoint_rung(
            urls,
            allow_loopback=self.policy.allow_loopback_for_sandbox,
            custom_transport=self._transport is not _default_http_transport,
        )

    def causal_wire_delta(self) -> dict[str, Any]:
        distinct_reqs = {(e["method"], e["url"], e["request_body_sha256"]) for e in self.wire_log}
        distinct_resps = {(e["status_code"], e["response_body_sha256"]) for e in self.wire_log}
        return {
            "causal_delta_observed": len(distinct_reqs) >= 2 and len(distinct_resps) >= 2,
            "request_count": len(self.wire_log),
            "distinct_request_hashes": len(distinct_reqs),
            "distinct_response_hashes": len(distinct_resps),
            "wire_transcript_sha256": canonical_sha256(self.wire_log),
        }


class LocalEgressBrokerProxy:
    """Real localhost HTTP proxy routing actual SUT app traffic through ``ScopedEgressBroker``."""

    def __init__(self, broker: ScopedEgressBroker) -> None:
        self.broker = broker
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def __enter__(self) -> "LocalEgressBrokerProxy":
        broker = self.broker

        class _ProxyHandler(http.server.BaseHTTPRequestHandler):
            def _handle(self, method: str) -> None:
                target_url = self.headers.get("X-Oracle-Target-URL") or self.path
                if not target_url.startswith(("http://", "https://")):
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"proxy requires absolute target URL or X-Oracle-Target-URL header")
                    return
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length) if length > 0 else None
                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in {"host", "proxy-connection", "x-oracle-target-url", "content-length"}
                }
                try:
                    res = broker.request(method, target_url, headers=fwd_headers, body=body)
                except LiveUATError as exc:
                    self.send_response(403)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": exc.code, "message": exc.message}).encode("utf-8"))
                    return
                payload = str(res.get("body_text", "")).encode("utf-8")
                self.send_response(int(res["status_code"]))
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_CONNECT(self) -> None:  # noqa: N802
                self.close_connection = True
                try:
                    host, port = _parse_connect_authority(self.path)
                    connect_ip, connect_port = broker.authorize_connect(host, port)
                except LiveUATError as exc:
                    status = 400 if exc.code == "EGRESS_CONNECT_MALFORMED" else 403
                    err_body = json.dumps({"error": exc.code, "message": exc.message}).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return

                t0 = time.monotonic()
                try:
                    upstream = socket.create_connection(
                        (connect_ip, connect_port), timeout=broker.policy.timeout_seconds
                    )
                except OSError as exc:
                    err_body = json.dumps(
                        {"error": "EGRESS_CONNECT_UPSTREAM_FAILED", "message": str(exc)}
                    ).encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return

                up_hash = hashlib.sha256()
                down_hash = hashlib.sha256()
                up_bytes = 0
                down_bytes = 0
                quota_truncated = False
                max_bytes = max(1, int(broker.policy.max_response_bytes))
                client_sock = self.connection
                req_hdrs = {k: v for k, v in self.headers.items()}
                try:
                    client_sock.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    client_sock.setblocking(False)
                    upstream.setblocking(False)
                    sockets_open = [client_sock, upstream]
                    last_activity = time.monotonic()
                    idle_limit = float(broker.policy.timeout_seconds)
                    while sockets_open:
                        if (time.monotonic() - last_activity) > idle_limit:
                            break
                        readable, _, errored = select.select(sockets_open, [], sockets_open, 0.2)
                        if errored:
                            break
                        if not readable:
                            continue
                        last_activity = time.monotonic()
                        for src in readable:
                            if src is client_sock:
                                try:
                                    data = client_sock.recv(8192)
                                except OSError:
                                    data = b""
                                if not data:
                                    sockets_open.remove(client_sock)
                                    try:
                                        upstream.shutdown(socket.SHUT_WR)
                                    except OSError:
                                        pass
                                    continue
                                if up_bytes + len(data) > max_bytes:
                                    data = data[: max(0, max_bytes - up_bytes)]
                                    quota_truncated = True
                                if data:
                                    up_hash.update(data)
                                    up_bytes += len(data)
                                    upstream.sendall(data)
                                if quota_truncated:
                                    sockets_open.clear()
                                    break
                            else:
                                try:
                                    data = upstream.recv(8192)
                                except OSError:
                                    data = b""
                                if not data:
                                    sockets_open.remove(upstream)
                                    try:
                                        client_sock.shutdown(socket.SHUT_WR)
                                    except OSError:
                                        pass
                                    continue
                                if down_bytes + len(data) > max_bytes:
                                    data = data[: max(0, max_bytes - down_bytes)]
                                    quota_truncated = True
                                if data:
                                    down_hash.update(data)
                                    down_bytes += len(data)
                                    client_sock.sendall(data)
                                if quota_truncated:
                                    sockets_open.clear()
                                    break
                except OSError:
                    pass
                finally:
                    try:
                        upstream.close()
                    except OSError:
                        pass
                    latency_ms = max(0, int((time.monotonic() - t0) * 1000))
                    broker.record_connect_tunnel(
                        host=host,
                        port=port,
                        req_headers=req_hdrs,
                        upstream_bytes=up_bytes,
                        upstream_sha256=up_hash.hexdigest(),
                        downstream_bytes=down_bytes,
                        downstream_sha256=down_hash.hexdigest(),
                        latency_ms=latency_ms,
                        quota_truncated=quota_truncated,
                    )

            def do_GET(self) -> None:  # noqa: N802
                self._handle("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._handle("POST")

            def do_PUT(self) -> None:  # noqa: N802
                self._handle("PUT")

            def do_DELETE(self) -> None:  # noqa: N802
                self._handle("DELETE")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def proxy_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def run_app_through_egress_broker(
    *,
    app_steps: Sequence[Mapping[str, Any]],
    broker: ScopedEgressBroker,
    cwd: str | pathlib.Path,
    declared_rung: str = "live_sandbox",
    claimed_rung: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute SUT app steps in an isolated ephemeral workspace through ``LocalEgressBrokerProxy``."""

    if not app_steps:
        raise LiveUATError("APP_STEPS_MISSING", "live_net_or_api requires non-empty app_steps exercising the SUT")
    scrubbed, findings = build_scrubbed_env(source_env=env)
    if findings:
        raise LiveUATError("EGRESS_APP_UNSAFE_ENV", "; ".join(f["detail"] for f in findings))
    assert_zero_judge_or_vault_keys(scrubbed)

    src_cwd = pathlib.Path(cwd)
    step_records: list[dict[str, Any]] = []
    app_outputs: set[str] = set()
    app_inputs: set[str] = set()
    failed_steps: list[tuple[int, int]] = []

    with ephemeral_pristine_workspace(src_cwd, prefix="oracle-net-run-") as run_dir:
        with LocalEgressBrokerProxy(broker) as proxy:
            run_env = dict(scrubbed)
            run_env.pop("LIVE_TEST_SANDBOX_KEY", None)
            run_env["HTTP_PROXY"] = proxy.proxy_url
            run_env["HTTPS_PROXY"] = proxy.proxy_url
            run_env["ORACLE_EGRESS_BROKER_URL"] = proxy.proxy_url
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
        replay_broker = ScopedEgressBroker(
            broker.policy,
            transport=broker._transport,
            env=scrubbed,
            model_classifier=broker._model_classifier,
            sandbox_api_key=broker._sandbox_api_key,
        )
        with LocalEgressBrokerProxy(replay_broker) as replay_proxy:
            rep_env = dict(scrubbed)
            rep_env.pop("LIVE_TEST_SANDBOX_KEY", None)
            rep_env["HTTP_PROXY"] = replay_proxy.proxy_url
            rep_env["HTTPS_PROXY"] = replay_proxy.proxy_url
            rep_env["ORACLE_EGRESS_BROKER_URL"] = replay_proxy.proxy_url
            replay_report = replay_subprocess_steps_clean(
                mode="live_net_or_api",
                src_cwd=src_cwd,
                steps=app_steps,
                first_fail_index=first_fail_idx,
                original_exit_code=orig_rc,
                original_stdout_sha256=orig_out_sha,
                original_stderr_sha256=orig_err_sha,
                is_containerized=False,
                env=rep_env,
                prefix="oracle-net-replay-",
            )

    measured_rung = broker.measured_rung()
    honest_rung, rung_fc, _ = enforce_verified_at_rung(
        declared_rung=declared_rung,
        claimed_verified_at=claimed_rung or measured_rung,
        achieved_environment_rung=measured_rung,
    )
    delta = broker.causal_wire_delta()
    causal_ok = bool(
        all_ok and delta["causal_delta_observed"] and len(app_inputs) >= 2 and len(app_outputs) >= 2
    )
    return {
        "mode": "live_net_or_api",
        "pass_authority": False,
        "verdict_authority": "EVIDENCE_ONLY",
        "vault_keys_present": False,
        "judge_keys_present": False,
        "app_exercised": True,
        "declared_rung": declared_rung,
        "verified_at": honest_rung,
        "rung_failure_class": rung_fc,
        "prompt_injection_alerts": broker.injection_alerts,
        "wire_log": broker.wire_log,
        "app_steps": step_records,
        "failure_discovered": not all_ok,
        "clean_container_replay": replay_report,
        **delta,
        "causal_delta_observed": causal_ok,
    }
