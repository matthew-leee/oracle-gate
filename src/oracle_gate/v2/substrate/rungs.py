"""Single authoritative runtime rung measurement & enforcement (SPEC-V2.md §2, REQ-09)."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import shutil
import subprocess
from typing import Any, Mapping

from ...v2_schemas import RUNG_RANK, VERIFIED_AT_RUNGS
from .env_policy import EStrictError


@dataclasses.dataclass(frozen=True)
class RunnerProfile:
    """Single-line runner profile swap without modifying contracts or verifiers."""

    name: str
    runtime: str
    achieved_rung: str
    gpu_enabled: bool
    network_mode: str
    extra_flags: tuple[str, ...] = ()


RUNNER_PROFILES: dict[str, RunnerProfile] = {
    "hosted_cpu": RunnerProfile(
        name="hosted_cpu",
        runtime="runc",
        achieved_rung="cpu_software_gl",
        gpu_enabled=False,
        network_mode="none",
        extra_flags=("--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges"),
    ),
    "private_gpu": RunnerProfile(
        name="private_gpu",
        runtime="nvidia",
        achieved_rung="real_gpu",
        gpu_enabled=True,
        network_mode="none",
        extra_flags=(
            "--gpus=all",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
        ),
    ),
    "gvisor_sandbox": RunnerProfile(
        name="gvisor_sandbox",
        runtime="runsc",
        achieved_rung="live_sandbox",
        gpu_enabled=False,
        network_mode="scoped-broker",
        extra_flags=(
            "--runtime=runsc",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
        ),
    ),
}


def resolve_runner_profile(profile_name: str = "hosted_cpu") -> RunnerProfile:
    """Resolve a 1-line compute profile name (fails loudly on unknown profile)."""

    if profile_name not in RUNNER_PROFILES:
        raise ValueError(
            f"unknown runner_profile {profile_name!r}; valid: {sorted(RUNNER_PROFILES)}"
        )
    return RUNNER_PROFILES[profile_name]


def probe_host_capabilities() -> dict[str, Any]:
    """Probe real runtime host hardware and sandbox capabilities (never trust flags alone)."""

    has_real_gpu = False
    gpu_detail = "none"
    if os.environ.get("LIBGL_ALWAYS_SOFTWARE") != "1":
        nvidia_dev = pathlib.Path("/dev/nvidia0").exists() or pathlib.Path("/dev/nvidiactl").exists()
        kfd_dev = pathlib.Path("/dev/kfd").exists()
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            try:
                proc = subprocess.run(
                    [nvidia_smi, "-L"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if proc.returncode == 0 and "GPU " in proc.stdout:
                    has_real_gpu = True
                    gpu_detail = "nvidia-smi"
            except (OSError, subprocess.SubprocessError):
                gpu_detail = "nvidia-smi-unavailable"
        if not has_real_gpu and (nvidia_dev or kfd_dev):
            has_real_gpu = True
            gpu_detail = "/dev/nvidia0" if nvidia_dev else "/dev/kfd"

    has_gvisor = False
    try:
        proc_ver = pathlib.Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
        if "gvisor" in proc_ver or "runsc" in proc_ver:
            has_gvisor = True
    except OSError:
        has_gvisor = False
    if not has_gvisor:
        try:
            rel = os.uname().release.lower()
            if "gvisor" in rel or "runsc" in rel:
                has_gvisor = True
        except AttributeError:
            has_gvisor = False

    is_containerized = (
        pathlib.Path("/.dockerenv").exists()
        or pathlib.Path("/run/.containerenv").exists()
    )
    if not is_containerized:
        try:
            cgroup = pathlib.Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="replace").lower()
            if any(tok in cgroup for tok in ("docker", "containerd", "kubepods", "podman", "lxc")):
                is_containerized = True
        except OSError:
            is_containerized = False

    return {
        "has_real_gpu": has_real_gpu,
        "gpu_detail": gpu_detail,
        "has_gvisor": has_gvisor,
        "is_containerized": is_containerized,
        "has_xvfb": shutil.which("Xvfb") is not None,
        "cpu_count": os.cpu_count() or 1,
    }


def measure_runtime_rung(
    runner_profile: str = "hosted_cpu",
    *,
    capabilities: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Measure the actual achievable ``verified_at`` rung on this host."""

    profile = resolve_runner_profile(runner_profile)
    caps = dict(capabilities) if capabilities is not None else probe_host_capabilities()

    if profile.name == "private_gpu":
        measured = "real_gpu" if caps.get("has_real_gpu") is True else "cpu_software_gl"
    elif profile.name == "gvisor_sandbox":
        measured = "live_sandbox" if caps.get("has_gvisor") is True else "cpu_software_gl"
    else:
        measured = "cpu_software_gl"

    return measured, {
        "requested_profile": profile.name,
        "profile_target_rung": profile.achieved_rung,
        "measured_rung": measured,
        **caps,
    }


def enforce_verified_at_rung(
    *,
    declared_rung: str,
    claimed_verified_at: str,
    achieved_environment_rung: str,
) -> tuple[str, str | None, str]:
    """Enforce honest ``verified_at`` rung reporting (SPEC-V2.md §2).

    Returns ``(honest_rung, failure_class_or_none, status_override_or_empty)``:
    - Silent promotion fails closed with ``SILENT_RUNG_PROMOTION``.
    - Falling below Examiner ``declared_rung`` fails loudly with ``RUNG_DOWNGRADE``.
    - ``human_required`` never auto-passes (returns ``BLOCKED`` / ``HUMAN_REQUIRED``).
    """

    for label, value in (
        ("declared_rung", declared_rung),
        ("claimed_verified_at", claimed_verified_at),
        ("achieved_environment_rung", achieved_environment_rung),
    ):
        if value not in RUNG_RANK:
            raise EStrictError(
                "INVALID_RUNG",
                f"{label} {value!r} not in {VERIFIED_AT_RUNGS}",
            )

    if declared_rung == "human_required" or achieved_environment_rung == "human_required":
        return "human_required", "HUMAN_REQUIRED", "BLOCKED"

    if RUNG_RANK[claimed_verified_at] > RUNG_RANK[achieved_environment_rung]:
        return achieved_environment_rung, "SILENT_RUNG_PROMOTION", "FAIL"

    if (
        claimed_verified_at != achieved_environment_rung
        and RUNG_RANK[claimed_verified_at] >= RUNG_RANK["live_sandbox"]
        and achieved_environment_rung != claimed_verified_at
    ):
        return achieved_environment_rung, "SILENT_RUNG_PROMOTION", "FAIL"

    honest_rung = claimed_verified_at
    if RUNG_RANK[honest_rung] < RUNG_RANK[declared_rung]:
        return honest_rung, "RUNG_DOWNGRADE", "FAIL"

    return honest_rung, None, ""
