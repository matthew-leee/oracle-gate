"""QA Stage V4: Side-Effect Probes routed through the SINGLE Trusted Execution Substrate.

No duplicated subprocess sandbox: V4 runs via ``substrate.sandbox.run_isolated_verify_script``
with ``capture_fs_snapshots=True`` so it automatically enforces identical preflight scans,
editable-install PATH shims, runtime env verification, script immutability, and post-run
artifact diffing.
"""

from __future__ import annotations

import pathlib
import re
from typing import Any, Mapping, Sequence

from ...journal import is_sensitive_path
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.preflight import scan_startup_hooks
from ..substrate.sandbox import IsolatedRunOutput, run_isolated_verify_script
from .common import _issue


def _script_directly_writes_target(script_text: str, target: str) -> bool:
    """Detect if ``verify.sh`` directly creates/writes a V4 side-effect probe target itself."""

    if not target:
        return False
    esc = re.escape(target)
    bname = re.escape(pathlib.Path(target).name)
    patterns = (
        re.compile(rf"(?:>>?|tee\s+(?:-a\s+)?|touch\s+|cp\s+[^\n]+\s+|mv\s+[^\n]+\s+)[^\n]*(?:{esc}|{bname})\b", re.I),
        re.compile(rf"open\s*\([^\n]*(?:{esc}|{bname})[^\n]*['\"][wax]", re.I),
        re.compile(rf"(?:{esc}|{bname})[^\n]*\.(?:write_text|write_bytes|touch)\s*\(", re.I),
        re.compile(rf"shutil\.(?:copy|copy2|move)\s*\([^\n]*(?:{esc}|{bname})", re.I),
    )
    for raw in script_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if any(p.search(line) for p in patterns):
            return True
    return False


def _run_v4_via_substrate(
    *,
    verify_script_path: pathlib.Path,
    tree_dir: pathlib.Path,
    expected_conftest_hashes: Mapping[str, str] | None,
    extra_path_entries: Sequence[str],
    container_image: str | None = None,
    container_runtime: str = "docker",
    timeout_seconds: int,
) -> tuple[bool, IsolatedRunOutput | None]:
    """Run ``verify_script_path`` against ``tree_dir`` through the single E_strict substrate."""

    preflight = scan_startup_hooks(
        tree_dir,
        verify_script_path=verify_script_path,
        expected_conftest_hashes=expected_conftest_hashes,
    )
    if not preflight["clean"]:
        return False, None

    scrubbed_env, env_findings = build_scrubbed_env(
        source_env=None,
        extra_path_entries=extra_path_entries,
    )
    if env_findings:
        return False, None

    run_out = run_isolated_verify_script(
        candidate_dir=tree_dir.resolve(),
        script_real=verify_script_path.resolve(),
        scrubbed_env=scrubbed_env,
        task_id="QA-V4-PROBE",
        declared_rung="cpu_software_gl",
        achieved_env_rung="cpu_software_gl",
        runner_profile_name="hosted_cpu",
        container_image=container_image,
        container_runtime=container_runtime,
        timeout_seconds=timeout_seconds,
        capture_fs_snapshots=True,
    )
    if (
        run_out.runtime_env_findings
        or run_out.verify_script_mutated
        or run_out.post_run_findings
        or not run_out.editable_blocked_clean
    ):
        return False, run_out
    return True, run_out


def run_v4_side_effect_probes(
    *,
    verify_script_path: pathlib.Path,
    reference_dir: pathlib.Path,
    review: Mapping[str, Any],
    base_dir: pathlib.Path | None = None,
    expected_conftest_hashes: Mapping[str, str] | None = None,
    extra_path_entries: Sequence[str] = (),
    container_image: str | None = None,
    container_runtime: str = "docker",
    timeout_seconds: int = 60,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """V4: Probe external/filesystem side effects during verify.sh execution."""

    issues: list[dict[str, Any]] = []
    declared_probes = review.get("side_effect_probes") or []
    observed_mutations: list[str] = []
    observed_creations: list[str] = []
    observed_deletions: list[str] = []
    probe_results: list[dict[str, Any]] = []

    preflight_ok, run_out = _run_v4_via_substrate(
        verify_script_path=verify_script_path,
        tree_dir=reference_dir,
        expected_conftest_hashes=expected_conftest_hashes,
        extra_path_entries=extra_path_entries,
        container_image=container_image,
        container_runtime=container_runtime,
        timeout_seconds=timeout_seconds,
    )
    if not preflight_ok or run_out is None:
        issues.append(
            _issue(
                "V4",
                "VIOLATION",
                "V4_PREFLIGHT_HOOK_FAILED",
                "V4 side-effect execution blocked by E_strict startup-hook/shim/post-run scan",
                path=verify_script_path.name,
            )
        )
        return issues, {
            "observed_creations": [],
            "observed_mutations": [],
            "observed_deletions": [],
            "probes": [],
        }

    proc = run_out.proc
    timed_out = run_out.timed_out
    before = run_out.candidate_before
    after = run_out.candidate_after
    before_tmp = run_out.tmp_before
    after_tmp = run_out.tmp_after

    if timed_out:
        issues.append(
            _issue(
                "V4",
                "VIOLATION",
                "V4_VERIFY_TIMEOUT",
                f"verify.sh timed out during V4 side-effect probe after {timeout_seconds}s",
                path=verify_script_path.name,
            )
        )
    elif proc.returncode != 0:
        issues.append(
            _issue(
                "V4",
                "VIOLATION",
                "V4_VERIFY_FAILED",
                f"verify.sh exited non-zero ({proc.returncode}) during V4 side-effect probe; side effects require clean execution",
                path=verify_script_path.name,
            )
        )

    for rel in sorted(set(before) | set(after)):
        if rel not in before:
            observed_creations.append(rel)
        elif rel not in after:
            observed_deletions.append(rel)
        elif before[rel] != after[rel]:
            observed_mutations.append(rel)

    for rel in observed_mutations + observed_deletions + observed_creations:
        if is_sensitive_path(rel):
            issues.append(
                _issue(
                    "V4",
                    "VIOLATION",
                    "V4_PROHIBITED_SIDE_EFFECT",
                    f"verify.sh mutated prohibited/sensitive path {rel!r}",
                    path=rel,
                )
            )

    script_text = verify_script_path.read_text(encoding="utf-8")
    exec_succeeded = bool(not timed_out and proc.returncode == 0)
    needs_artifact_diff = any(
        isinstance(p, Mapping) and str(p.get("kind") or "") in {"file_created", "file_modified", "external_state"}
        for p in declared_probes
    )
    base_after_all: dict[str, str] = {}
    base_after_tmp: dict[str, str] = {}
    base_before_all: dict[str, str] = {}
    base_ran = False
    if needs_artifact_diff and base_dir is not None and exec_succeeded:
        b_ok, b_out = _run_v4_via_substrate(
            verify_script_path=verify_script_path,
            tree_dir=base_dir,
            expected_conftest_hashes=expected_conftest_hashes,
            extra_path_entries=extra_path_entries,
            container_image=container_image,
            container_runtime=container_runtime,
            timeout_seconds=timeout_seconds,
        )
        if b_ok and b_out is not None and not b_out.timed_out:
            base_before_all = b_out.candidate_before
            base_after_all = b_out.candidate_after
            base_after_tmp = b_out.tmp_after
            base_ran = True

    for idx, probe in enumerate(declared_probes):
        if not isinstance(probe, Mapping):
            continue
        probe_id = str(probe.get("id") or f"PROBE-{idx + 1}")
        kind = str(probe.get("kind") or "file_exists")
        target = str(probe.get("target") or "").strip().lstrip("/")
        verified = False
        fabricated = False

        if kind in {"file_created", "file_modified", "external_state"} and target:
            if _script_directly_writes_target(script_text, target):
                fabricated = True
                issues.append(
                    _issue(
                        "V4",
                        "VIOLATION",
                        "V4_VERIFIER_SELF_FABRICATED_SIDE_EFFECT",
                        f"verify.sh directly writes V4 side-effect target {target!r} instead of verifying a SUT side effect",
                        path=target,
                    )
                )

        if exec_succeeded and not fabricated:
            if kind == "file_created":
                ref_hash = (
                    after.get(target)
                    if target in observed_creations
                    else (after_tmp.get(target) if (target in after_tmp and target not in before_tmp) else None)
                )
                if ref_hash is not None and target and not is_sensitive_path(target):
                    if base_ran and (base_after_all.get(target) == ref_hash or base_after_tmp.get(target) == ref_hash):
                        fabricated = True
                        issues.append(
                            _issue(
                                "V4",
                                "VIOLATION",
                                "V4_VERIFIER_SELF_FABRICATED_SIDE_EFFECT",
                                f"V4 target {target!r} was created identically on unpatched base_dir",
                                path=target,
                            )
                        )
                    else:
                        verified = True
            elif kind == "file_modified":
                if target in observed_mutations and not is_sensitive_path(target):
                    ref_hash = after.get(target)
                    if (
                        base_ran
                        and target in base_after_all
                        and base_after_all.get(target) != base_before_all.get(target)
                        and base_after_all.get(target) == ref_hash
                    ):
                        fabricated = True
                        issues.append(
                            _issue(
                                "V4",
                                "VIOLATION",
                                "V4_VERIFIER_SELF_FABRICATED_SIDE_EFFECT",
                                f"V4 target {target!r} was modified identically on unpatched base_dir",
                                path=target,
                            )
                        )
                    else:
                        verified = True
            elif kind == "no_repo_mutation":
                verified = not (observed_mutations or observed_creations or observed_deletions)
            elif kind == "stdout_contains":
                verified = bool(target and target in proc.stdout)
            elif kind == "external_state":
                ref_hash = None
                if target and not is_sensitive_path(target):
                    if target in after_tmp and after_tmp.get(target) != before_tmp.get(target):
                        ref_hash = after_tmp[target]
                    elif target in after and after.get(target) != before.get(target):
                        ref_hash = after[target]
                if ref_hash is not None:
                    if base_ran and (base_after_all.get(target) == ref_hash or base_after_tmp.get(target) == ref_hash):
                        fabricated = True
                        issues.append(
                            _issue(
                                "V4",
                                "VIOLATION",
                                "V4_VERIFIER_SELF_FABRICATED_SIDE_EFFECT",
                                f"V4 external_state target {target!r} was produced identically on unpatched base_dir",
                                path=target,
                            )
                        )
                    else:
                        verified = True

        probe_results.append({"id": probe_id, "kind": kind, "target": target, "verified": verified})
        if not verified and not fabricated:
            issues.append(
                _issue(
                    "V4",
                    "INSUFFICIENT_EVIDENCE",
                    "V4_UNVERIFIED_SIDE_EFFECT",
                    f"side-effect probe {probe_id!r} ({kind}:{target}) was not verified",
                    path=target,
                )
            )

    return issues, {
        "observed_creations": observed_creations,
        "observed_mutations": observed_mutations,
        "observed_deletions": observed_deletions,
        "probes": probe_results,
    }
