"""Job 1B Mode (c): Split Container A (SUT) + Container B CaMeL Q-LLM Explorer."""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import pathlib
import re
import select
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.parse
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from ...v2_schemas import MAX_QLLM_TURNS, validate_v2_schema
from ...yaml_io import canonical_json, canonical_sha256, sha256_bytes
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.rungs import enforce_verified_at_rung
from ..trust import LiveUATError, assert_zero_judge_or_vault_keys
from .causality import (
    FrameCaptureFn,
    _is_blocked_ip,
    is_loopback_or_private_host,
    load_contained_frame_bytes,
    measure_interactive_rung,
    validate_real_pixel_image,
)
from .injection import (
    ModelClassifierFn,
    sanitize_untrusted_payload_for_qllm,
    sanitize_untrusted_text_for_qllm,
    scan_prompt_injection,
)
from .net_proxy import _default_http_transport
from .replay import copy_pristine_workspace

DEFAULT_ALLOWED_QLLM_ACTIONS: tuple[str, ...] = (
    "click",
    "type_text",
    "key_press",
    "pointer_move",
    "step_sim",
    "set_control",
    "select_option",
    "scroll",
    "wait_tick",
    "assert_observation",
    "stop",
)


@dataclasses.dataclass(frozen=True)
class ContainerObservation:
    """One deterministic observation emitted by Container A + harness frame capture."""

    step: int
    sim_time_ms: int
    render_hash: str
    physics_or_state: dict[str, Any]
    dom_or_ui_tree: dict[str, Any]
    visible_text: str = ""
    failure_detected: bool = False
    failure_reason: str | None = None
    frame_artifact_ref: str | None = None
    frame_bytes_len: int = 0
    frame_captured_by_harness: bool = False
    harness_verified_frame: bool = False

    def state_vector_hash(self) -> str:
        return canonical_sha256(self.physics_or_state)

    def dom_hash(self) -> str:
        return canonical_sha256(self.dom_or_ui_tree)

    def composite_state_hash(self) -> str:
        return canonical_sha256(
            {
                "render_hash": self.render_hash,
                "state_hash": self.state_vector_hash(),
                "dom_hash": self.dom_hash(),
            }
        )


@runtime_checkable
class ContainerAAdapter(Protocol):
    """Protocol for Container A (isolated SUT with Xvfb+Mesa llvmpipe or GPU)."""

    def reset(self, *, seed: int, fixed_timestep_ms: int) -> ContainerObservation: ...

    def apply_action(self, intent: Mapping[str, Any]) -> ContainerObservation: ...

    def spawn_clean(self) -> "ContainerAAdapter": ...

    def runtime_rung(self) -> str: ...


@runtime_checkable
class ContainerBQLLMAdapter(Protocol):
    """Protocol for Container B CaMeL-quarantined Q-LLM (schema intents ONLY)."""

    def plan_next_action(
        self,
        sanitized_observation: Mapping[str, Any],
        turn_index: int,
        allowed_actions: Sequence[str],
    ) -> dict[str, Any]: ...


def build_split_container_specs(
    *,
    sut_image: str,
    qllm_image: str,
    fixed_timestep_ms: int = 16,
    use_gpu: bool = False,
    egress_broker_enabled: bool = False,
    display: str = ":99",
    ipc_socket_path: str = "/run/oracle-ipc/action.sock",
) -> dict[str, Any]:
    """Build hardened OCI specs for Container A (SUT) & Container B (CaMeL Q-LLM)."""

    container_a_env = {
        "DISPLAY": display,
        "ORACLE_FIXED_TIMESTEP_MS": str(fixed_timestep_ms),
        "ORACLE_IPC_SOCKET": ipc_socket_path,
        "ORACLE_PASS_AUTHORITY": "NONE",
    }
    container_a_flags = [
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--tmpfs=/tmp:rw,noexec,nosuid,size=256m",
        "--network=oracle-egress-broker" if egress_broker_enabled else "--network=none",
    ]
    if use_gpu:
        container_a_flags.append("--gpus=all")
        container_a_env["ORACLE_RENDER_BACKEND"] = "real_gpu"
        achieved_rung = "real_gpu"
    else:
        container_a_env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        container_a_env["LP_NUM_THREADS"] = "2"
        container_a_env["MESA_GL_VERSION_OVERRIDE"] = "3.3"
        container_a_env["ORACLE_RENDER_BACKEND"] = "xvfb_mesa_llvmpipe"
        achieved_rung = "cpu_software_gl"

    return {
        "schema_version": "2.0",
        "achieved_rung": achieved_rung,
        "fixed_timestep_ms": fixed_timestep_ms,
        "vault_or_judge_keys_injected": False,
        "pass_authority": False,
        "container_a_sut": {
            "role": "SUT_APP_CONTAINER",
            "image": sut_image,
            "flags": container_a_flags,
            "env": container_a_env,
            "mounts": [f"{ipc_socket_path}:{ipc_socket_path}:rw"],
            "vault_keys": [],
            "judge_keys": [],
            "xvfb_command": None
            if use_gpu
            else f"Xvfb {display} -screen 0 1280x720x24 -ac +extension GLX +render -noreset",
        },
        "container_b_qllm": {
            "role": "CAMEL_QUARANTINED_QLLM",
            "image": qllm_image,
            "flags": [
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--network=none",
            ],
            "env": {
                "ORACLE_CAMEL_QUARANTINE": "1",
                "ORACLE_IPC_SOCKET": ipc_socket_path,
                "ORACLE_MAX_TURNS": str(MAX_QLLM_TURNS),
                "ORACLE_PASS_AUTHORITY": "NONE",
            },
            "mounts": [f"{ipc_socket_path}:{ipc_socket_path}:rw"],
            "sut_filesystem_access": False,
            "sut_exec_access": False,
            "vault_keys": [],
            "judge_keys": [],
        },
    }


def _read_line_with_timeout(
    proc: subprocess.Popen[bytes],
    buf: bytearray,
    *,
    timeout_seconds: float,
    timeout_code: str,
    exit_code: str,
    label: str,
    max_line_bytes: int = 16_777_216,
) -> str:
    """Read one UTF-8 JSON line from an unbuffered binary stdout stream with a hard deadline."""

    if proc.stdout is None:
        raise LiveUATError(exit_code, f"{label} stdout is not attached")
    fd = proc.stdout.fileno()
    deadline = time.monotonic() + max(0.05, float(timeout_seconds))
    while True:
        nl = buf.find(b"\n")
        if nl != -1:
            raw_line = bytes(buf[: nl + 1])
            del buf[: nl + 1]
            return raw_line.decode("utf-8", errors="replace")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
            raise LiveUATError(
                timeout_code,
                f"{label} timed out waiting for JSON-line response after {timeout_seconds}s",
            )
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            continue
        try:
            chunk = os.read(fd, 65536)
        except OSError as exc:
            raise LiveUATError(exit_code, f"{label} stdout read error: {exc}") from exc
        if not chunk:
            if buf:
                raw_line = bytes(buf)
                buf.clear()
                return raw_line.decode("utf-8", errors="replace")
            raise LiveUATError(exit_code, f"{label} closed stdout unexpectedly")
        buf.extend(chunk)
        if len(buf) > max_line_bytes:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
            raise LiveUATError(
                timeout_code,
                f"{label} exceeded maximum JSON-line size ({max_line_bytes} bytes)",
            )


def build_split_container_commands(
    specs: Mapping[str, Any],
    *,
    runtime: str = "docker",
) -> dict[str, list[str]]:
    """Translate ``build_split_container_specs()`` into executable OCI CLI commands."""

    def _render(side: Mapping[str, Any]) -> list[str]:
        cmd = [runtime, "run", "--rm", "-i", *[str(f) for f in (side.get("flags") or ())]]
        for mount in side.get("mounts") or ():
            cmd.extend(["-v", str(mount)])
        for k, v in sorted((side.get("env") or {}).items()):
            cmd.extend(["-e", f"{k}={v}"])
        cmd.append(str(side["image"]))
        return cmd

    return {
        "container_a_cmd": _render(specs["container_a_sut"]),
        "container_b_cmd": _render(specs["container_b_qllm"]),
    }


class SubprocessContainerAAdapter:
    """Concrete JSON-lines subprocess adapter for Container A with harness frame hashing."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: str | pathlib.Path,
        use_gpu: bool = False,
        frame_capturer: FrameCaptureFn | None = None,
        is_containerized_split: bool = False,
        extra_env: Mapping[str, str] | None = None,
        timeout_seconds: float = 15.0,
        _owns_cwd: bool = False,
    ) -> None:
        self._command = list(command)
        self._cwd = pathlib.Path(cwd)
        self._use_gpu = bool(use_gpu)
        self._frame_capturer = frame_capturer
        self._is_containerized_split = bool(is_containerized_split)
        self._extra_env = dict(extra_env or {})
        self._timeout = timeout_seconds
        self._owns_cwd = _owns_cwd
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_buf = bytearray()
        self._capture_dir: pathlib.Path | None = None
        self._run_cwd: pathlib.Path | None = None

    def _stop_process(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._stdout_buf.clear()
        if self._capture_dir is not None:
            shutil.rmtree(self._capture_dir, ignore_errors=True)
            self._capture_dir = None
        if self._run_cwd is not None:
            shutil.rmtree(self._run_cwd, ignore_errors=True)
            self._run_cwd = None

    def _start(self) -> None:
        self._stop_process()
        self._capture_dir = pathlib.Path(tempfile.mkdtemp(prefix="oracle-a-frames-", dir="/tmp"))
        self._run_cwd = pathlib.Path(tempfile.mkdtemp(prefix="oracle-sut-run-", dir="/tmp"))
        copy_pristine_workspace(self._cwd, self._run_cwd)
        scrubbed, findings = build_scrubbed_env(extra_allowlist=self._extra_env)
        if findings:
            raise LiveUATError("CONTAINER_A_UNSAFE_ENV", "; ".join(f["detail"] for f in findings))
        assert_zero_judge_or_vault_keys(scrubbed)
        self._proc = subprocess.Popen(
            self._command,
            cwd=str(self._run_cwd),
            env=scrubbed,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

    def _capture_and_verify_frame(
        self, step: int, raw: Mapping[str, Any]
    ) -> tuple[str, str, int, bool]:
        assert self._capture_dir is not None
        if self._frame_capturer is not None:
            cap = self._frame_capturer(step, self._capture_dir)
            return cap.frame_sha256, cap.artifact_path, len(cap.frame_bytes), True

        frame_bytes: bytes | None = None
        if isinstance(raw.get("frame_bytes_b64"), str) and raw["frame_bytes_b64"].strip():
            try:
                frame_bytes = base64.b64decode(raw["frame_bytes_b64"].strip(), validate=True)
            except Exception as exc:
                raise LiveUATError(
                    "INVALID_SUT_FRAME_BYTES",
                    f"step {step} emitted invalid base64 frame_bytes_b64: {exc}",
                ) from exc
        elif isinstance(raw.get("frame_path"), str) and raw["frame_path"].strip():
            base_c = self._run_cwd or self._cwd
            frame_bytes = load_contained_frame_bytes(
                raw["frame_path"],
                base_c,
                error_code="INVALID_SUT_FRAME_PATH",
                context=f"step {step} frame_path",
            )

        if frame_bytes is None:
            raise LiveUATError(
                "MISSING_HARNESS_FRAME_CAPTURE",
                f"step {step} provided no captured frame bytes; self-reported render_hash strings are untrusted",
            )
        validate_real_pixel_image(frame_bytes)
        computed_hash = sha256_bytes(frame_bytes)
        sut_claimed = raw.get("render_hash")
        if isinstance(sut_claimed, str) and sut_claimed.strip() and sut_claimed.strip() != computed_hash:
            raise LiveUATError(
                "SUT_RENDER_HASH_MISMATCH",
                f"step {step} SUT-reported render_hash disagrees with harness SHA-256 of raw frame bytes",
            )
        out_frame = self._capture_dir / f"verified_frame_{step:04d}.bin"
        out_frame.write_bytes(frame_bytes)
        return computed_hash, str(out_frame), len(frame_bytes), False

    def _rpc(self, message: Mapping[str, Any]) -> ContainerObservation:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise LiveUATError("CONTAINER_A_NOT_STARTED", "Container A process is not running")
        try:
            self._proc.stdin.write((canonical_json(dict(message)) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except OSError as exc:
            raise LiveUATError("CONTAINER_A_EXITED", f"Container A stdin write failed: {exc}") from exc
        line = _read_line_with_timeout(
            self._proc,
            self._stdout_buf,
            timeout_seconds=self._timeout,
            timeout_code="CONTAINER_A_TIMEOUT",
            exit_code="CONTAINER_A_EXITED",
            label="Container A",
        )
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LiveUATError("CONTAINER_A_INVALID_JSON", f"Container A emitted invalid JSON: {exc}") from exc
        step = int(raw["step"])
        render_hash, artifact_path, frame_len, by_harness = self._capture_and_verify_frame(step, raw)
        return ContainerObservation(
            step=step,
            sim_time_ms=int(raw["sim_time_ms"]),
            render_hash=render_hash,
            physics_or_state=dict(raw.get("physics_or_state", {})),
            dom_or_ui_tree=dict(raw.get("dom_or_ui_tree", {})),
            visible_text=str(raw.get("visible_text", "")),
            failure_detected=bool(raw.get("failure_detected", False)),
            failure_reason=raw.get("failure_reason"),
            frame_artifact_ref=artifact_path,
            frame_bytes_len=frame_len,
            frame_captured_by_harness=by_harness,
            harness_verified_frame=True,
        )

    def reset(self, *, seed: int, fixed_timestep_ms: int) -> ContainerObservation:
        self._start()
        return self._rpc({"op": "reset", "seed": seed, "fixed_timestep_ms": fixed_timestep_ms})

    def apply_action(self, intent: Mapping[str, Any]) -> ContainerObservation:
        return self._rpc({"op": "action", "intent": dict(intent)})

    def spawn_clean(self) -> "SubprocessContainerAAdapter":
        fresh_cwd = pathlib.Path(tempfile.mkdtemp(prefix="oracle-replay-sut-", dir="/tmp"))
        copy_pristine_workspace(self._cwd, fresh_cwd)
        return SubprocessContainerAAdapter(
            self._command,
            cwd=fresh_cwd,
            use_gpu=self._use_gpu,
            frame_capturer=self._frame_capturer,
            is_containerized_split=self._is_containerized_split,
            extra_env=self._extra_env,
            timeout_seconds=self._timeout,
            _owns_cwd=True,
        )

    def has_independent_frame_capture(self) -> bool:
        return self._frame_capturer is not None

    def runtime_rung(self) -> str:
        has_real_xvfb = bool(getattr(self._frame_capturer, "is_real_xvfb_capture", False))
        return measure_interactive_rung(
            container_a_has_harness_capture=self._frame_capturer is not None,
            has_real_xvfb_or_gpu_capture=has_real_xvfb,
            is_containerized_split=self._is_containerized_split,
            use_gpu=self._use_gpu,
            qllm_is_loopback_or_scripted=False,
        )

    def close(self) -> None:
        self._stop_process()
        if self._owns_cwd and self._cwd.exists():
            shutil.rmtree(self._cwd, ignore_errors=True)


class HttpContainerBQLLMAdapter:
    """Real HTTP Container B Q-LLM client exchanging sanitized observations for ActionIntents."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 15.0,
        allow_loopback_for_sandbox: bool = False,
    ) -> None:
        parsed = urllib.parse.urlsplit(endpoint_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise LiveUATError("QLLM_ENDPOINT_INVALID", f"invalid Q-LLM endpoint {endpoint_url!r}")
        if _is_blocked_ip(parsed.hostname, allow_loopback=allow_loopback_for_sandbox):
            raise LiveUATError("EGRESS_SSRF_BLOCKED", f"blocked Q-LLM host {parsed.hostname!r}")
        self._endpoint_url = endpoint_url
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._allow_loopback = allow_loopback_for_sandbox

    @property
    def is_loopback_endpoint(self) -> bool:
        return self._allow_loopback or is_loopback_or_private_host(self._host)

    def plan_next_action(
        self,
        sanitized_observation: Mapping[str, Any],
        turn_index: int,
        allowed_actions: Sequence[str],
    ) -> dict[str, Any]:
        if not self._allow_loopback:
            try:
                infos = socket.getaddrinfo(self._host, self._port, type=socket.SOCK_STREAM)
            except OSError as exc:
                raise LiveUATError("EGRESS_DNS_FAILED", f"could not resolve {self._host!r}: {exc}") from exc
            for info in infos:
                if _is_blocked_ip(str(info[4][0]), allow_loopback=False):
                    raise LiveUATError("EGRESS_SSRF_BLOCKED", "Q-LLM host resolved to blocked IP")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body = json.dumps(
            {
                "model": self._model,
                "turn_index": turn_index,
                "allowed_actions": list(allowed_actions),
                "sanitized_observation": dict(sanitized_observation),
            }
        ).encode("utf-8")
        try:
            status_code, _, raw = _default_http_transport(
                "POST", self._endpoint_url, headers, body, self._timeout
            )
        except OSError as exc:
            raise LiveUATError("QLLM_TRANSPORT_ERROR", f"Q-LLM request failed: {exc}") from exc
        if status_code < 200 or status_code >= 300:
            raise LiveUATError("QLLM_HTTP_STATUS_ERROR", f"Q-LLM endpoint returned HTTP {status_code}")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LiveUATError("QLLM_INVALID_RESPONSE", f"invalid Q-LLM JSON: {exc}") from exc
        if isinstance(parsed, Mapping) and isinstance(parsed.get("intent"), Mapping):
            return dict(parsed["intent"])
        if isinstance(parsed, Mapping):
            return dict(parsed)
        raise LiveUATError("QLLM_INVALID_RESPONSE", "Q-LLM response must be a JSON ActionIntent object")


class SubprocessContainerBQLLMAdapter:
    """Isolated JSON-lines subprocess adapter for Container B Q-LLM action planning."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        forbidden_sut_root: str | pathlib.Path | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        if not command:
            raise LiveUATError("CONTAINER_B_COMMAND_MISSING", "qllm_command must be non-empty")
        self._command = [str(a) for a in command]
        self._forbidden_sut_root = (
            pathlib.Path(forbidden_sut_root).resolve() if forbidden_sut_root is not None else None
        )
        self._timeout = timeout_seconds
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_buf = bytearray()
        self._isolated_cwd: pathlib.Path | None = None

        if self._forbidden_sut_root is not None:
            for token in self._command:
                if not token:
                    continue
                check_val = token
                if token.startswith("-"):
                    if "=" not in token:
                        continue
                    check_val = token.split("=", 1)[1]
                    if not check_val:
                        continue
                cand = pathlib.Path(check_val)
                if cand.is_absolute() or "/" in check_val or "\\" in check_val:
                    resolved = (
                        cand.resolve()
                        if cand.is_absolute()
                        else (self._forbidden_sut_root / cand).resolve()
                    )
                    if resolved == self._forbidden_sut_root or self._forbidden_sut_root in resolved.parents:
                        raise LiveUATError(
                            "CONTAINER_B_SUT_FS_VIOLATION",
                            f"Container B Q-LLM command argument {token!r} resides inside forbidden SUT directory",
                        )

    def _ensure_started(self) -> None:
        if self._proc is not None:
            return
        self._isolated_cwd = pathlib.Path(tempfile.mkdtemp(prefix="oracle-container-b-", dir="/tmp"))
        scrubbed, findings = build_scrubbed_env(source_env=None)
        if findings:
            raise LiveUATError("CONTAINER_B_UNSAFE_ENV", "; ".join(f["detail"] for f in findings))
        assert_zero_judge_or_vault_keys(scrubbed)
        scrubbed["HOME"] = str(self._isolated_cwd)
        scrubbed["TMPDIR"] = str(self._isolated_cwd)
        scrubbed["ORACLE_CAMEL_QUARANTINE"] = "1"
        self._proc = subprocess.Popen(
            self._command,
            cwd=str(self._isolated_cwd),
            env=scrubbed,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

    def plan_next_action(
        self,
        sanitized_observation: Mapping[str, Any],
        turn_index: int,
        allowed_actions: Sequence[str],
    ) -> dict[str, Any]:
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req = {
            "turn_index": turn_index,
            "allowed_actions": list(allowed_actions),
            "sanitized_observation": dict(sanitized_observation),
        }
        try:
            self._proc.stdin.write((canonical_json(req) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except OSError as exc:
            raise LiveUATError("CONTAINER_B_EXITED", f"Container B stdin write failed: {exc}") from exc
        line = _read_line_with_timeout(
            self._proc,
            self._stdout_buf,
            timeout_seconds=self._timeout,
            timeout_code="CONTAINER_B_TIMEOUT",
            exit_code="CONTAINER_B_EXITED",
            label="Container B Q-LLM",
        )
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LiveUATError("QLLM_INVALID_RESPONSE", f"invalid Q-LLM JSON line: {exc}") from exc
        if not isinstance(raw, Mapping):
            raise LiveUATError("QLLM_INVALID_RESPONSE", "Q-LLM output must be a JSON object")
        return dict(raw)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._stdout_buf.clear()
        if self._isolated_cwd is not None:
            shutil.rmtree(self._isolated_cwd, ignore_errors=True)
            self._isolated_cwd = None


def _detect_state_cycle(
    state_hashes: Sequence[str], repeat_threshold: int = 3
) -> tuple[bool, str | None]:
    if not state_hashes:
        return False, None
    latest = state_hashes[-1]
    if state_hashes.count(latest) >= repeat_threshold:
        return True, f"state_hash repeated {state_hashes.count(latest)} times"
    n = len(state_hashes)
    for period in (2, 3, 4):
        if n >= 2 * period and list(state_hashes[-period:]) == list(state_hashes[-2 * period : -period]):
            return True, f"periodic state cycle of length {period} detected"
    return False, None


HarnessInvariantFn = Callable[
    [ContainerObservation, Sequence[ContainerObservation]],
    tuple[bool, str | None],
]


def _evaluate_harness_invariants(
    obs: ContainerObservation,
    history: Sequence[ContainerObservation],
    *,
    harness_invariant_checker: HarnessInvariantFn | None = None,
    harness_invariants: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    if harness_invariant_checker is not None:
        failed, reason = harness_invariant_checker(obs, history)
        if failed:
            return True, reason or "harness_invariant_violation"

    if isinstance(harness_invariants, Mapping):
        raw_bounds = harness_invariants.get("state_bounds") or ()
        bound_rules: list[Mapping[str, Any]] = []
        if isinstance(raw_bounds, Mapping):
            for k, bcfg in raw_bounds.items():
                if isinstance(bcfg, Mapping):
                    merged = dict(bcfg)
                    merged["key"] = str(k)
                    bound_rules.append(merged)
        elif isinstance(raw_bounds, Sequence) and not isinstance(raw_bounds, (str, bytes)):
            bound_rules = [r for r in raw_bounds if isinstance(r, Mapping)]
        for rule in bound_rules:
            key = str(rule.get("key") or "")
            if not key or key not in obs.physics_or_state:
                continue
            try:
                val = float(obs.physics_or_state[key])
            except (TypeError, ValueError):
                continue
            if "min" in rule and val < float(rule["min"]):
                return True, f"harness_bound_violation:{key}<{rule['min']}"
            if "max" in rule and val > float(rule["max"]):
                return True, f"harness_bound_violation:{key}>{rule['max']}"
        for pat in harness_invariants.get("forbidden_text_patterns") or ():
            if pat and re.search(str(pat), obs.visible_text, flags=re.I):
                return True, f"harness_forbidden_text:{pat}"
    return False, None


def replay_bug_in_clean_container(
    container_a: ContainerAAdapter,
    *,
    seed: int,
    fixed_timestep_ms: int,
    action_intents: Sequence[Mapping[str, Any]],
    original_failure_reason: str | None = None,
    original_failure_state_hash: str | None = None,
    harness_invariant_checker: HarnessInvariantFn | None = None,
    harness_invariants: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay a discovered failure from a fresh Container A state deterministically."""

    fresh = container_a.spawn_clean()
    try:
        obs = fresh.reset(seed=seed, fixed_timestep_ms=fixed_timestep_ms)
        obs_history: list[ContainerObservation] = [obs]
        replay_hashes = [obs.composite_state_hash()]
        h_fail, h_reason = _evaluate_harness_invariants(
            obs,
            obs_history,
            harness_invariant_checker=harness_invariant_checker,
            harness_invariants=harness_invariants,
        )
        raw_reproduced = bool(h_fail or obs.failure_detected)
        failure_reason = h_reason if h_fail else obs.failure_reason
        executed_turns = 0

        for intent in action_intents:
            if raw_reproduced:
                break
            obs = fresh.apply_action(intent)
            executed_turns += 1
            obs_history.append(obs)
            replay_hashes.append(obs.composite_state_hash())
            h_fail, h_reason = _evaluate_harness_invariants(
                obs,
                obs_history,
                harness_invariant_checker=harness_invariant_checker,
                harness_invariants=harness_invariants,
            )
            if h_fail or obs.failure_detected:
                raw_reproduced = True
                failure_reason = h_reason if h_fail else obs.failure_reason
                break

        replayed_state_hash = obs.composite_state_hash()
        reason_matches = original_failure_reason is None or failure_reason == original_failure_reason
        state_hash_matches = (
            original_failure_state_hash is None or replayed_state_hash == original_failure_state_hash
        )
        failure_matches_original = bool(raw_reproduced and reason_matches and state_hash_matches)

        replay_script = {
            "schema_version": "2.0",
            "seed": seed,
            "fixed_timestep_ms": fixed_timestep_ms,
            "actions": [dict(a) for a in action_intents],
        }
        is_containerized = bool(
            getattr(fresh, "_is_containerized_split", False)
            or getattr(fresh, "is_containerized_replay", False)
        )
        return {
            "clean_workspace_replayed": True,
            "clean_container_replayed": is_containerized,
            "replay_isolation_mode": "oci_container" if is_containerized else "host_ephemeral_workspace",
            "reproduced": failure_matches_original,
            "failure_matches_original": failure_matches_original,
            "reason_matches": reason_matches,
            "state_hash_matches": state_hash_matches,
            "original_failure_reason": original_failure_reason,
            "original_failure_state_hash": original_failure_state_hash,
            "replayed_failure_state_hash": replayed_state_hash,
            "failure_reason": failure_reason,
            "executed_turns": executed_turns,
            "replay_state_hashes": replay_hashes,
            "replay_script": replay_script,
            "replay_script_sha256": canonical_sha256(replay_script),
        }
    finally:
        close_fn = getattr(fresh, "close", None)
        if callable(close_fn):
            close_fn()


def run_interactive_qllm_uat(
    *,
    container_a: ContainerAAdapter,
    container_b: ContainerBQLLMAdapter,
    declared_rung: str = "cpu_software_gl",
    claimed_rung: str | None = None,
    qllm_is_loopback_or_scripted: bool = False,
    harness_invariant_checker: HarnessInvariantFn | None = None,
    harness_invariants: Mapping[str, Any] | None = None,
    seed: int = 1337,
    fixed_timestep_ms: int = 16,
    max_turns: int = MAX_QLLM_TURNS,
    cycle_repeat_threshold: int = 3,
    allowed_actions: Sequence[str] = DEFAULT_ALLOWED_QLLM_ACTIONS,
    env: Mapping[str, str] | None = None,
    model_classifier: ModelClassifierFn | None = None,
) -> dict[str, Any]:
    """Run split Container A / Container B CaMeL Q-LLM live exploration."""

    if env is not None:
        assert_zero_judge_or_vault_keys(env)
    if max_turns < 1 or max_turns > MAX_QLLM_TURNS:
        raise LiveUATError(
            "QLLM_TURN_CAP_INVALID",
            f"max_turns={max_turns} violates SPEC-V2 hard cap 1..{MAX_QLLM_TURNS}",
        )

    qllm_loopback = bool(
        qllm_is_loopback_or_scripted or getattr(container_b, "is_loopback_endpoint", False)
    )
    adapter_rung = container_a.runtime_rung()
    measured_rung = "mocked_local" if qllm_loopback else adapter_rung
    honest_rung, rung_failure, _ = enforce_verified_at_rung(
        declared_rung=declared_rung,
        claimed_verified_at=claimed_rung or measured_rung,
        achieved_environment_rung=measured_rung,
    )

    obs = container_a.reset(seed=seed, fixed_timestep_ms=fixed_timestep_ms)
    obs_history: list[ContainerObservation] = [obs]
    state_hashes: list[str] = [obs.composite_state_hash()]
    turn_records: list[dict[str, Any]] = []
    executed_intents: list[dict[str, Any]] = []
    injection_alerts: list[dict[str, Any]] = []

    render_deltas = 0
    physics_deltas = 0
    dom_deltas = 0
    harness_captured_frames = 1 if obs.frame_captured_by_harness else 0
    harness_verified_frames = 1 if obs.harness_verified_frame else 0
    cycle_killed = False
    cycle_reason: str | None = None

    h_fail0, h_reason0 = _evaluate_harness_invariants(
        obs,
        obs_history,
        harness_invariant_checker=harness_invariant_checker,
        harness_invariants=harness_invariants,
    )
    failure_discovered = bool(h_fail0 or obs.failure_detected)
    failure_source: str | None = (
        "harness_invariant" if h_fail0 else ("sut_reported" if obs.failure_detected else None)
    )
    failure_reason = h_reason0 if h_fail0 else obs.failure_reason
    original_failure_state_hash: str | None = (
        obs.composite_state_hash() if failure_discovered else None
    )
    termination_reason = "completed"
    allowed_set = set(allowed_actions)

    for turn in range(1, max_turns + 1):
        safe_text, text_scan = sanitize_untrusted_text_for_qllm(
            obs.visible_text, model_classifier=model_classifier
        )
        safe_dom, dom_scan = sanitize_untrusted_payload_for_qllm(
            obs.dom_or_ui_tree, source="container_a_dom", model_classifier=model_classifier
        )
        safe_physics, phys_scan = sanitize_untrusted_payload_for_qllm(
            obs.physics_or_state,
            source="container_a_physics_or_state",
            model_classifier=model_classifier,
        )
        turn_quarantined = (
            text_scan["quarantined"] or dom_scan["quarantined"] or phys_scan["quarantined"]
        )
        if text_scan["quarantined"]:
            injection_alerts.append({"turn": turn, **text_scan})
        if dom_scan["quarantined"]:
            injection_alerts.append({"turn": turn, **dom_scan})
        if phys_scan["quarantined"]:
            injection_alerts.append({"turn": turn, **phys_scan})

        sanitized_obs = {
            "step": obs.step,
            "sim_time_ms": obs.sim_time_ms,
            "render_hash": obs.render_hash,
            "physics_or_state": safe_physics,
            "dom_or_ui_tree": safe_dom,
            "visible_text": safe_text,
            "quarantined_untrusted_output": turn_quarantined,
        }

        intent = container_b.plan_next_action(sanitized_obs, turn, list(allowed_actions))
        schema_res = validate_v2_schema("qllm-action-intent", intent)
        if not schema_res["valid"]:
            raise LiveUATError(
                "CAMEL_ACTION_SCHEMA_VIOLATION",
                "Container B emitted non-schema action intent: "
                + "; ".join(e["message"] for e in schema_res["errors"]),
            )
        if intent["action_type"] not in allowed_set:
            raise LiveUATError(
                "CAMEL_ACTION_NOT_ALLOWLISTED",
                f"action_type {intent['action_type']!r} not in allowed actions",
            )
        if intent["turn_index"] != turn:
            raise LiveUATError(
                "CAMEL_TURN_INDEX_MISMATCH",
                f"expected turn_index={turn}, got {intent['turn_index']}",
            )

        if intent["action_type"] == "stop":
            termination_reason = "qllm_stop"
            break

        prev_render = obs.render_hash
        prev_state = obs.state_vector_hash()
        prev_dom = obs.dom_hash()

        next_obs = container_a.apply_action(intent)
        executed_intents.append(dict(intent))
        obs_history.append(next_obs)
        if next_obs.frame_captured_by_harness:
            harness_captured_frames += 1
        if next_obs.harness_verified_frame:
            harness_verified_frames += 1

        r_delta = next_obs.render_hash != prev_render
        p_delta = next_obs.state_vector_hash() != prev_state
        d_delta = next_obs.dom_hash() != prev_dom
        if r_delta:
            render_deltas += 1
        if p_delta:
            physics_deltas += 1
        if d_delta:
            dom_deltas += 1

        comp_hash = next_obs.composite_state_hash()
        state_hashes.append(comp_hash)

        h_fail, h_reason = _evaluate_harness_invariants(
            next_obs,
            obs_history,
            harness_invariant_checker=harness_invariant_checker,
            harness_invariants=harness_invariants,
        )
        turn_failed = bool(h_fail or next_obs.failure_detected)
        turn_records.append(
            {
                "turn": turn,
                "action_type": intent["action_type"],
                "target": intent["target"],
                "sim_time_ms": next_obs.sim_time_ms,
                "composite_state_hash": comp_hash,
                "frame_captured_by_harness": next_obs.frame_captured_by_harness,
                "frame_bytes_len": next_obs.frame_bytes_len,
                "causal_deltas": {
                    "render": r_delta,
                    "physics_or_state": p_delta,
                    "dom_or_ui": d_delta,
                },
                "quarantined_input": turn_quarantined,
                "failure_detected": turn_failed,
                "failure_source": (
                    "harness_invariant" if h_fail else ("sut_reported" if next_obs.failure_detected else None)
                ),
            }
        )
        obs = next_obs

        if turn_failed:
            failure_discovered = True
            failure_source = "harness_invariant" if h_fail else "sut_reported"
            failure_reason = h_reason if h_fail else (obs.failure_reason or "sut_invariant_violation")
            original_failure_state_hash = obs.composite_state_hash()
            termination_reason = "failure_discovered"
            break

        is_cycle, cyc_msg = _detect_state_cycle(
            state_hashes, repeat_threshold=cycle_repeat_threshold
        )
        if is_cycle:
            cycle_killed = True
            cycle_reason = cyc_msg
            termination_reason = "cycle_kill"
            break
    else:
        termination_reason = "max_turns_reached"

    replay_report: dict[str, Any] | None = None
    if failure_discovered:
        replay_report = replay_bug_in_clean_container(
            container_a,
            seed=seed,
            fixed_timestep_ms=fixed_timestep_ms,
            action_intents=executed_intents,
            original_failure_reason=failure_reason,
            original_failure_state_hash=original_failure_state_hash,
            harness_invariant_checker=harness_invariant_checker,
            harness_invariants=harness_invariants,
        )

    distinct_action_sigs = {
        canonical_sha256(
            {
                "action_type": a.get("action_type"),
                "target": a.get("target"),
                "parameters": a.get("parameters"),
            }
        )
        for a in executed_intents
    }
    distinct_non_initial_states = set(state_hashes[1:])
    has_channel_delta = render_deltas > 0 or physics_deltas > 0 or dom_deltas > 0
    sufficient_inputs = (
        (len(distinct_action_sigs) >= 2 and len(distinct_non_initial_states) >= 2)
        or failure_discovered
    )

    causal_3way = {
        "render_delta_count": render_deltas,
        "physics_or_state_delta_count": physics_deltas,
        "dom_or_ui_delta_count": dom_deltas,
        "distinct_action_inputs": len(distinct_action_sigs),
        "distinct_output_states": len(distinct_non_initial_states),
        "all_three_channels_observed": (render_deltas > 0 and physics_deltas > 0 and dom_deltas > 0),
        "any_causal_delta_observed": bool(has_channel_delta and sufficient_inputs),
    }

    evidence = {
        "mode": "interactive_qllm_video",
        "pass_authority": False,
        "verdict_authority": "EVIDENCE_ONLY",
        "vault_keys_present": False,
        "judge_keys_present": False,
        "declared_rung": declared_rung,
        "verified_at": honest_rung,
        "rung_failure_class": rung_failure,
        "seed": seed,
        "fixed_timestep_ms": fixed_timestep_ms,
        "turns_executed": len(turn_records),
        "max_turns_cap": max_turns,
        "termination_reason": termination_reason,
        "cycle_killed": cycle_killed,
        "cycle_reason": cycle_reason,
        "frame_captured_by_harness": harness_captured_frames == len(obs_history) and len(obs_history) > 0,
        "harness_captured_frames": harness_captured_frames,
        "harness_verified_frames": harness_verified_frames,
        "causal_3way_deltas": causal_3way,
        "prompt_injection_alerts": injection_alerts,
        "failure_discovered": failure_discovered,
        "failure_source": failure_source,
        "failure_reason": failure_reason,
        "clean_container_replay": replay_report,
        "turns": turn_records,
    }
    evidence["evidence_sha256"] = canonical_sha256(evidence)
    return evidence
