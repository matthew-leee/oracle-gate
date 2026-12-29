"""Job 1B Mode (d): Stage 4 Physical Hardware / Robotics Bench Adapter."""

from __future__ import annotations

import base64
import dataclasses
import json
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from ...yaml_io import canonical_sha256, sha256_bytes, sha256_text
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.rungs import enforce_verified_at_rung
from ..trust import LiveUATError, assert_zero_judge_or_vault_keys, parse_iso_utc, utc_now_iso
from .causality import (
    load_contained_frame_bytes,
    measure_hardware_bench_rung,
    validate_real_pixel_image,
)
from .replay import ephemeral_pristine_workspace

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclasses.dataclass(frozen=True)
class HardwareCycleProof:
    """Timestamped camera + raw sensor telemetry captured across one real cycle."""

    cycle_index: int
    started_at_utc: str
    completed_at_utc: str
    camera_frames: tuple[dict[str, Any], ...]
    sensor_readings: tuple[dict[str, Any], ...]
    actuation_ok: bool
    safety_abort_triggered: bool = False
    notes: str = ""
    exit_code: int = 0
    stderr_sha256: str = ""


@runtime_checkable
class HardwareBenchAdapter(Protocol):
    """Domain-agnostic Stage 4 physical hardware/robotics bench protocol."""

    def bench_id(self) -> str: ...

    def execute_cycle(self, cycle_index: int, recipe_or_command: Mapping[str, Any]) -> HardwareCycleProof: ...


class SubprocessHardwareBenchAdapter:
    """Executes an external Stage 4 bench runner command and hashes camera frames in harness."""

    def __init__(
        self,
        bench_id: str,
        command: Sequence[str],
        *,
        cwd: str | pathlib.Path,
        camera_capture_command: Sequence[str] | None = None,
        hardware_device_paths: Sequence[str] = (),
        timeout_seconds: float = 60.0,
    ) -> None:
        if not bench_id or not str(bench_id).strip():
            raise LiveUATError("INVALID_BENCH_ID", "bench_id must be non-empty")
        if not command:
            raise LiveUATError("INVALID_BENCH_COMMAND", "physical_hardware_bench requires bench_command")
        self._bench_id = str(bench_id).strip()
        self._command = [str(a) for a in command]
        self._cwd = pathlib.Path(cwd)
        self._camera_capture_command = (
            [str(a) for a in camera_capture_command] if camera_capture_command else None
        )
        self._hardware_device_paths = tuple(str(p) for p in hardware_device_paths if str(p).strip())
        self._timeout = timeout_seconds

    def bench_id(self) -> str:
        return self._bench_id

    @property
    def has_independent_camera_capture(self) -> bool:
        return self._camera_capture_command is not None

    def measured_rung(self) -> str:
        return measure_hardware_bench_rung(
            has_independent_camera_capture=self._camera_capture_command is not None,
            hardware_device_paths=self._hardware_device_paths,
        )

    def _capture_camera_frame(self, phase: str, cycle_index: int, capture_dir: pathlib.Path) -> dict[str, Any]:
        assert self._camera_capture_command is not None
        scrubbed, findings = build_scrubbed_env(source_env=None)
        if findings:
            raise LiveUATError("BENCH_CAMERA_UNSAFE_ENV", "; ".join(f["detail"] for f in findings))
        assert_zero_judge_or_vault_keys(scrubbed)
        out_file = capture_dir / f"bench_c{cycle_index}_{phase}.bin"
        scrubbed["ORACLE_CAMERA_PHASE"] = phase
        scrubbed["ORACLE_CAMERA_CYCLE"] = str(cycle_index)
        scrubbed["ORACLE_CAPTURE_OUT"] = str(out_file)
        try:
            proc = subprocess.run(
                self._camera_capture_command,
                cwd=str(capture_dir),
                env=scrubbed,
                capture_output=True,
                timeout=min(15.0, self._timeout),
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise LiveUATError("BENCH_CAMERA_CAPTURE_FAILED", f"camera capture failed ({phase}): {exc}") from exc
        if proc.returncode != 0:
            raise LiveUATError(
                "BENCH_CAMERA_CAPTURE_FAILED",
                f"camera capture ({phase}) exited {proc.returncode}",
            )
        if out_file.is_file() and not out_file.is_symlink() and out_file.stat().st_size > 0:
            raw_bytes = out_file.read_bytes()
        else:
            raw_bytes = proc.stdout or b""
            if raw_bytes:
                out_file.write_bytes(raw_bytes)
        validate_real_pixel_image(raw_bytes)
        return {
            "ts_utc": utc_now_iso(),
            "phase": phase,
            "frame_sha256": sha256_bytes(raw_bytes),
            "frame_bytes_len": len(raw_bytes),
            "harness_verified_bytes": True,
            "captured_by_harness": True,
        }

    def execute_cycle(self, cycle_index: int, recipe_or_command: Mapping[str, Any]) -> HardwareCycleProof:
        scrubbed, findings = build_scrubbed_env(source_env=None)
        if findings:
            raise LiveUATError("BENCH_UNSAFE_ENV", "; ".join(f["detail"] for f in findings))
        assert_zero_judge_or_vault_keys(scrubbed)

        capture_dir = pathlib.Path(tempfile.mkdtemp(prefix="oracle-bench-frames-", dir="/tmp"))
        try:
            harness_frames: list[dict[str, Any]] = []
            if self._camera_capture_command is not None:
                harness_frames.append(self._capture_camera_frame("pre", cycle_index, capture_dir))

            started_harness_utc = utc_now_iso()
            req_payload = json.dumps(
                {
                    "bench_id": self._bench_id,
                    "cycle_index": cycle_index,
                    "command": dict(recipe_or_command),
                }
            )
            with ephemeral_pristine_workspace(self._cwd, prefix="oracle-bench-run-") as run_dir:
                try:
                    proc = subprocess.run(
                        self._command,
                        input=req_payload,
                        cwd=str(run_dir),
                        env=scrubbed,
                        capture_output=True,
                        text=True,
                        timeout=self._timeout,
                        check=False,
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    raise LiveUATError("BENCH_EXECUTION_FAILED", f"bench command failed: {exc}") from exc

                completed_harness_utc = utc_now_iso()
                if self._camera_capture_command is not None:
                    harness_frames.append(self._capture_camera_frame("post", cycle_index, capture_dir))

                if proc.returncode != 0:
                    return HardwareCycleProof(
                        cycle_index=cycle_index,
                        started_at_utc=started_harness_utc,
                        completed_at_utc=completed_harness_utc,
                        camera_frames=tuple(harness_frames),
                        sensor_readings=(),
                        actuation_ok=False,
                        safety_abort_triggered=False,
                        notes=f"bench_exit_code:{proc.returncode}: {proc.stderr.strip()[:300]}",
                        exit_code=proc.returncode,
                        stderr_sha256=sha256_text(proc.stderr),
                    )
                try:
                    raw = json.loads(proc.stdout)
                except json.JSONDecodeError as exc:
                    raise LiveUATError(
                        "BENCH_ARTIFACT_INVALID",
                        f"bench stdout is not valid JSON proof artifact: {exc}",
                    ) from exc
                if not isinstance(raw, Mapping):
                    raise LiveUATError("BENCH_ARTIFACT_INVALID", "bench proof artifact must be a JSON object")

                started = raw.get("started_at_utc") or started_harness_utc
                completed = raw.get("completed_at_utc") or completed_harness_utc
                if parse_iso_utc(started) is None or parse_iso_utc(completed) is None:
                    raise LiveUATError(
                        "BENCH_ARTIFACT_INVALID",
                        "bench proof requires valid ISO-8601 UTC started_at_utc and completed_at_utc",
                    )

                raw_sensors = raw.get("sensor_readings")
                if not isinstance(raw_sensors, list) or not raw_sensors:
                    raise LiveUATError("BENCH_ARTIFACT_INVALID", "bench proof requires non-empty sensor_readings")

                validated_frames: list[dict[str, Any]] = []
                if harness_frames:
                    validated_frames = harness_frames
                else:
                    raw_frames = raw.get("camera_frames")
                    if not isinstance(raw_frames, list) or not raw_frames:
                        raise LiveUATError("BENCH_ARTIFACT_INVALID", "bench proof requires non-empty camera_frames")
                    for idx, frame in enumerate(raw_frames):
                        if not isinstance(frame, Mapping) or parse_iso_utc(frame.get("ts_utc")) is None:
                            raise LiveUATError(
                                "BENCH_ARTIFACT_INVALID",
                                f"camera_frames[{idx}] missing valid ISO-8601 UTC ts_utc",
                            )
                        frame_bytes: bytes | None = None
                        if isinstance(frame.get("frame_bytes_b64"), str) and frame["frame_bytes_b64"].strip():
                            try:
                                frame_bytes = base64.b64decode(frame["frame_bytes_b64"].strip(), validate=True)
                            except Exception as exc:
                                raise LiveUATError(
                                    "BENCH_ARTIFACT_INVALID",
                                    f"camera_frames[{idx}] invalid base64 frame_bytes_b64: {exc}",
                                ) from exc
                        elif isinstance(frame.get("frame_path"), str) and frame["frame_path"].strip():
                            frame_bytes = load_contained_frame_bytes(
                                frame["frame_path"],
                                run_dir,
                                error_code="BENCH_ARTIFACT_INVALID",
                                context=f"camera_frames[{idx}] frame_path",
                            )
                        if frame_bytes is None:
                            raise LiveUATError(
                                "UNVERIFIED_CAMERA_FRAME_HASH",
                                f"camera_frames[{idx}] MUST provide raw frame bytes or harness camera_capture_command; "
                                "bare bench-printed frame_sha256 strings are untrusted",
                            )
                        validate_real_pixel_image(frame_bytes)
                        computed_hash = sha256_bytes(frame_bytes)
                        printed_hash = frame.get("frame_sha256")
                        if isinstance(printed_hash, str) and printed_hash.strip() and printed_hash.strip() != computed_hash:
                            raise LiveUATError(
                                "BENCH_FRAME_HASH_MISMATCH",
                                f"camera_frames[{idx}] bench-printed frame_sha256 disagrees with harness byte SHA-256",
                            )
                        validated_frames.append(
                            {
                                "ts_utc": str(frame["ts_utc"]),
                                "phase": str(frame.get("phase") or f"frame_{idx}"),
                                "frame_sha256": computed_hash,
                                "frame_bytes_len": len(frame_bytes),
                                "harness_verified_bytes": True,
                                "captured_by_harness": False,
                            }
                        )

                validated_sensors: list[dict[str, Any]] = []
                for idx, reading in enumerate(raw_sensors):
                    if not isinstance(reading, Mapping) or parse_iso_utc(reading.get("ts_utc")) is None:
                        raise LiveUATError(
                            "BENCH_ARTIFACT_INVALID",
                            f"sensor_readings[{idx}] missing valid ISO-8601 UTC ts_utc",
                        )
                    if not str(reading.get("channel") or "").strip():
                        raise LiveUATError("BENCH_ARTIFACT_INVALID", f"sensor_readings[{idx}] missing channel")
                    try:
                        float(reading["value"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise LiveUATError(
                            "BENCH_ARTIFACT_INVALID",
                            f"sensor_readings[{idx}] missing numeric value",
                        ) from exc
                    validated_sensors.append(dict(reading))

                return HardwareCycleProof(
                    cycle_index=int(raw.get("cycle_index", cycle_index)),
                    started_at_utc=str(started),
                    completed_at_utc=str(completed),
                    camera_frames=tuple(validated_frames),
                    sensor_readings=tuple(validated_sensors),
                    actuation_ok=bool(raw.get("actuation_ok", False)),
                    safety_abort_triggered=bool(raw.get("safety_abort_triggered", False)),
                    notes=str(raw.get("notes", "")),
                )
        finally:
            shutil.rmtree(capture_dir, ignore_errors=True)


def run_hardware_bench_uat(
    *,
    bench: HardwareBenchAdapter,
    cycle_commands: Sequence[Mapping[str, Any]],
    min_cycles: int = 1,
    declared_rung: str = "live_sandbox",
    claimed_rung: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute >=1 physical bench actuation/work cycle and verify harness-hashed camera+sensor deltas."""

    if env is not None:
        assert_zero_judge_or_vault_keys(env)
    if min_cycles < 1:
        raise LiveUATError("INVALID_MIN_CYCLES", "physical_hardware_bench requires min_cycles >= 1")
    if len(cycle_commands) < min_cycles:
        raise LiveUATError(
            "INSUFFICIENT_BENCH_CYCLES",
            f"supplied {len(cycle_commands)} cycle(s), required >= {min_cycles}",
        )

    measured_fn = getattr(bench, "measured_rung", None)
    measured_rung = (
        str(measured_fn())
        if callable(measured_fn)
        else measure_hardware_bench_rung(
            has_independent_camera_capture=bool(getattr(bench, "has_independent_camera_capture", False)),
        )
    )
    honest_rung, rung_failure, _ = enforce_verified_at_rung(
        declared_rung=declared_rung,
        claimed_verified_at=claimed_rung or measured_rung,
        achieved_environment_rung=measured_rung,
    )

    cycles: list[dict[str, Any]] = []
    all_camera_deltas_ok = True
    all_sensor_deltas_ok = True
    any_safety_abort = False
    all_actuations_ok = True
    first_failed_cycle: tuple[int, Mapping[str, Any], bool, bool, int, str, str] | None = None

    def _sensor_fingerprint(readings: Sequence[Mapping[str, Any]]) -> str:
        norm = [(str(r.get("channel") or ""), r.get("value")) for r in readings]
        return canonical_sha256(norm)

    for idx, cmd in enumerate(cycle_commands, start=1):
        proof = bench.execute_cycle(idx, cmd)
        if parse_iso_utc(proof.started_at_utc) is None or parse_iso_utc(proof.completed_at_utc) is None:
            raise LiveUATError(
                "BENCH_TIMESTAMP_INVALID",
                f"cycle {idx} missing valid ISO-8601 UTC started_at_utc/completed_at_utc",
            )
        verified_frame_hashes: list[str] = []
        sanitized_frames: list[dict[str, Any]] = []
        for f_idx, frame in enumerate(proof.camera_frames):
            if parse_iso_utc(frame.get("ts_utc")) is None:
                raise LiveUATError(
                    "BENCH_TIMESTAMP_INVALID",
                    f"cycle {idx} camera_frames[{f_idx}] missing valid ISO-8601 UTC ts_utc",
                )
            if (
                frame.get("harness_verified_bytes") is True
                and isinstance(frame.get("frame_sha256"), str)
                and _HEX64_RE.fullmatch(frame["frame_sha256"])
            ):
                computed = frame["frame_sha256"]
                byte_len = int(frame.get("frame_bytes_len", 0))
            else:
                raw_b: bytes | None = None
                if isinstance(frame.get("frame_bytes"), (bytes, bytearray)):
                    raw_b = bytes(frame["frame_bytes"])
                elif isinstance(frame.get("frame_bytes_b64"), str) and frame["frame_bytes_b64"].strip():
                    try:
                        raw_b = base64.b64decode(frame["frame_bytes_b64"].strip(), validate=True)
                    except Exception as exc:
                        raise LiveUATError("UNVERIFIED_CAMERA_FRAME_HASH", f"invalid frame_bytes_b64: {exc}") from exc
                elif isinstance(frame.get("frame_path"), str) and frame["frame_path"].strip():
                    bench_cwd = getattr(bench, "_cwd", None)
                    raw_b = load_contained_frame_bytes(
                        frame["frame_path"],
                        pathlib.Path(bench_cwd) if bench_cwd is not None else None,
                        error_code="UNVERIFIED_CAMERA_FRAME_HASH",
                        context=f"cycle {idx} camera_frames[{f_idx}] frame_path",
                    )
                if raw_b is None:
                    raise LiveUATError(
                        "UNVERIFIED_CAMERA_FRAME_HASH",
                        f"cycle {idx} camera_frames[{f_idx}] lacks harness-verifiable frame bytes; "
                        "bare bench-printed frame_sha256 strings are untrusted",
                    )
                validate_real_pixel_image(raw_b)
                computed = sha256_bytes(raw_b)
                byte_len = len(raw_b)
                if isinstance(frame.get("frame_sha256"), str) and frame["frame_sha256"] != computed:
                    raise LiveUATError(
                        "BENCH_FRAME_HASH_MISMATCH",
                        f"cycle {idx} camera_frames[{f_idx}] frame_sha256 mismatches actual frame bytes",
                    )
            verified_frame_hashes.append(computed)
            sanitized_frames.append(
                {
                    "ts_utc": str(frame["ts_utc"]),
                    "phase": str(frame.get("phase") or f"frame_{f_idx}"),
                    "frame_sha256": computed,
                    "frame_bytes_len": byte_len,
                    "harness_verified_bytes": True,
                }
            )

        for s_idx, reading in enumerate(proof.sensor_readings):
            if parse_iso_utc(reading.get("ts_utc")) is None:
                raise LiveUATError(
                    "BENCH_TIMESTAMP_INVALID",
                    f"cycle {idx} sensor_readings[{s_idx}] missing valid ISO-8601 UTC ts_utc",
                )
        camera_delta = len(set(verified_frame_hashes)) >= 2

        by_channel: dict[str, list[float]] = {}
        for reading in proof.sensor_readings:
            ch = str(reading.get("channel") or "default")
            try:
                val = float(reading["value"])
            except (KeyError, TypeError, ValueError):
                continue
            by_channel.setdefault(ch, []).append(val)

        channel_deltas = {
            ch: round(max(vals) - min(vals), 6)
            for ch, vals in by_channel.items()
            if len(vals) >= 2
        }
        sensor_delta = any(delta > 0.0 for delta in channel_deltas.values())

        if not camera_delta:
            all_camera_deltas_ok = False
        if not sensor_delta:
            all_sensor_deltas_ok = False
        if proof.safety_abort_triggered:
            any_safety_abort = True
        if not proof.actuation_ok or proof.exit_code != 0:
            all_actuations_ok = False
        sensor_fp = _sensor_fingerprint(proof.sensor_readings)
        if (
            not proof.actuation_ok or proof.safety_abort_triggered or proof.exit_code != 0
        ) and first_failed_cycle is None:
            first_failed_cycle = (
                idx,
                cmd,
                proof.actuation_ok,
                proof.safety_abort_triggered,
                proof.exit_code,
                proof.stderr_sha256,
                sensor_fp,
            )

        cycles.append(
            {
                "cycle_index": proof.cycle_index,
                "started_at_utc": proof.started_at_utc,
                "completed_at_utc": proof.completed_at_utc,
                "exit_code": proof.exit_code,
                "camera_frame_count": len(sanitized_frames),
                "distinct_camera_hashes": len(set(verified_frame_hashes)),
                "camera_delta_observed": camera_delta,
                "sensor_reading_count": len(proof.sensor_readings),
                "sensor_channel_deltas": channel_deltas,
                "sensor_delta_observed": sensor_delta,
                "actuation_ok": proof.actuation_ok,
                "safety_abort_triggered": proof.safety_abort_triggered,
                "camera_frames_sha256": canonical_sha256(sanitized_frames),
                "sensor_telemetry_sha256": canonical_sha256(list(proof.sensor_readings)),
            }
        )

    failure_discovered = first_failed_cycle is not None
    replay_report: dict[str, Any] | None = None
    if first_failed_cycle is not None:
        (
            fail_idx,
            fail_cmd,
            orig_act_ok,
            orig_abort,
            orig_rc,
            orig_stderr_sha,
            orig_sensor_fp,
        ) = first_failed_cycle
        try:
            rep_proof = bench.execute_cycle(fail_idx, fail_cmd)
            rep_sensor_fp = _sensor_fingerprint(rep_proof.sensor_readings)
            rc_match = rep_proof.exit_code == orig_rc
            stderr_match = (orig_rc == 0) or (rep_proof.stderr_sha256 == orig_stderr_sha)
            sensor_match = (orig_rc != 0) or (rep_sensor_fp == orig_sensor_fp)
            reproduced = bool(
                rc_match
                and rep_proof.actuation_ok == orig_act_ok
                and rep_proof.safety_abort_triggered == orig_abort
                and stderr_match
                and sensor_match
            )
            rep_act_ok: bool | None = rep_proof.actuation_ok
            rep_abort: bool | None = rep_proof.safety_abort_triggered
            rep_rc: int | None = rep_proof.exit_code
        except LiveUATError:
            reproduced = False
            rep_act_ok = None
            rep_abort = None
            rep_rc = None
        replay_script = {
            "schema_version": "2.0",
            "mode": "physical_hardware_bench",
            "bench_id": bench.bench_id(),
            "cycle_index": fail_idx,
            "command": dict(fail_cmd),
        }
        replay_report = {
            "clean_workspace_replayed": True,
            "clean_container_replayed": False,
            "replay_isolation_mode": "host_ephemeral_workspace",
            "reproduced": reproduced,
            "original_exit_code": orig_rc,
            "replayed_exit_code": rep_rc,
            "original_actuation_ok": orig_act_ok,
            "original_safety_abort": orig_abort,
            "replayed_actuation_ok": rep_act_ok,
            "replayed_safety_abort": rep_abort,
            "replay_script": replay_script,
            "replay_script_sha256": canonical_sha256(replay_script),
        }

    evidence = {
        "mode": "physical_hardware_bench",
        "bench_id": bench.bench_id(),
        "pass_authority": False,
        "verdict_authority": "EVIDENCE_ONLY",
        "vault_keys_present": False,
        "judge_keys_present": False,
        "declared_rung": declared_rung,
        "verified_at": honest_rung,
        "rung_failure_class": rung_failure,
        "cycles_executed": len(cycles),
        "min_cycles_required": min_cycles,
        "camera_causal_delta_observed": all_camera_deltas_ok,
        "sensor_causal_delta_observed": all_sensor_deltas_ok,
        "all_actuations_ok": all_actuations_ok,
        "any_safety_abort": any_safety_abort,
        "failure_discovered": failure_discovered,
        "clean_container_replay": replay_report,
        "cycles": cycles,
    }
    evidence["evidence_sha256"] = canonical_sha256(evidence)
    return evidence
