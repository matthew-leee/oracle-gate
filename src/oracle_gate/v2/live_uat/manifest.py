"""Job 1B Evidence Manifest Builder & Typed Spec Orchestrator (ZERO PASS / SIGNING AUTHORITY)."""

from __future__ import annotations

import hashlib
import hmac
import pathlib
from typing import Any, Mapping, Sequence

from ...v2_schemas import JOB1B_MODES, RUNG_RANK
from ...yaml_io import canonical_json, canonical_sha256, dump_json
from ..substrate.env_policy import build_scrubbed_env
from ..trust import (
    LiveUATError,
    TrustedOperatorContext,
    UntrustedManifestGuard,
    VALID_CHANGE_TYPES,
    assert_zero_judge_or_vault_keys,
    is_real_sha40,
    utc_now_iso,
    verify_authenticated_pr_metadata,
    verify_owner_waiver,
)
from .causality import CommandFrameCapturer, XvfbFrameCapturer, measure_network_endpoint_rung
from .cli_mode import run_scripted_live_cli_uat
from .hardware import SubprocessHardwareBenchAdapter, run_hardware_bench_uat
from .injection import ModelClassifierFn, build_model_classifier_from_context
from .interactive import (
    HttpContainerBQLLMAdapter,
    SubprocessContainerAAdapter,
    SubprocessContainerBQLLMAdapter,
    build_split_container_commands,
    build_split_container_specs,
    run_interactive_qllm_uat,
)
from .llm_proxy import (
    CappedLLMRunner,
    LLMBudgetCap,
    make_http_llm_provider,
    resolve_capped_llm_api_key,
    run_app_through_capped_llm,
)
from .net_proxy import EgressPolicy, ScopedEgressBroker, run_app_through_egress_broker


def build_job1b_manifest(
    *,
    task_id: str,
    change_type: str,
    head_sha: str,
    tree_hash: str,
    ac_evidences: Sequence[Mapping[str, Any]],
    env: Mapping[str, str] | None = None,
    skip_requested: bool = False,
    pr_metadata_authenticated: bool = False,
    required_modes: Sequence[str] = (),
    owner_waiver: Mapping[str, Any] | None = None,
    owner_public_key: str | bytes | None = None,
    now_utc: str | None = None,
    host_evidence_key: str | bytes | None = None,
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Assemble the Job 1B evidence manifest (STRICTLY zero PASS authority)."""

    if env is not None:
        assert_zero_judge_or_vault_keys(env)

    violations: list[dict[str, str]] = []
    waiver_verified = False

    if not isinstance(change_type, str) or change_type not in VALID_CHANGE_TYPES:
        violations.append(
            {
                "code": "INVALID_CHANGE_TYPE",
                "message": f"change_type {change_type!r} must be one of {VALID_CHANGE_TYPES}",
            }
        )
    mandatory_by_type = change_type not in {"docs_only", "bootstrap", "refactor"}
    # Fail closed: unauthenticated change_type metadata can NEVER waive mandatory Job 1B execution.
    effective_mandatory = mandatory_by_type or not pr_metadata_authenticated

    if not is_real_sha40(head_sha) or not is_real_sha40(tree_hash):
        violations.append(
            {
                "code": "INVALID_COMMIT_OR_TREE_HASH",
                "message": "head_sha and tree_hash must be real non-zero 40-hex digests (0*40 forbidden)",
            }
        )

    if skip_requested:
        if owner_waiver is not None or effective_mandatory:
            ok, msg = verify_owner_waiver(
                owner_waiver,
                task_id=task_id,
                head_sha=head_sha,
                tree_hash=tree_hash,
                owner_public_key=owner_public_key,
                required_modes=required_modes,
                now_utc=now_utc,
            )
            waiver_verified = ok
            if effective_mandatory and not ok:
                if mandatory_by_type:
                    violations.append({"code": "JOB1B_MANDATORY_SKIP_DENIED", "message": msg})
                else:
                    violations.append(
                        {
                            "code": "JOB1B_UNAUTHENTICATED_SKIP_DENIED",
                            "message": (
                                f"unsigned change_type={change_type!r} cannot waive mandatory Job 1B "
                                f"without --pr-metadata-sig or a verified Ed25519 Owner waiver ({msg})"
                            ),
                        }
                    )
    else:
        waiver_invalid_recorded = False
        if owner_waiver is not None:
            ok_w, msg_w = verify_owner_waiver(
                owner_waiver,
                task_id=task_id,
                head_sha=head_sha,
                tree_hash=tree_hash,
                owner_public_key=owner_public_key,
                required_modes=(),
                now_utc=now_utc,
            )
            if ok_w:
                waiver_verified = True
            else:
                waiver_verified = False
                waiver_invalid_recorded = True
                violations.append({"code": "JOB1B_OWNER_WAIVER_INVALID", "message": msg_w})

        executed_modes = {str(e.get("mode") or "") for e in ac_evidences}
        missing_modes = [m for m in required_modes if m not in executed_modes]
        all_missing_waived = False
        if missing_modes:
            ok_partial = False
            if owner_waiver is not None and not waiver_invalid_recorded:
                ok_partial, _ = verify_owner_waiver(
                    owner_waiver,
                    task_id=task_id,
                    head_sha=head_sha,
                    tree_hash=tree_hash,
                    owner_public_key=owner_public_key,
                    required_modes=missing_modes,
                    now_utc=now_utc,
                )
                waiver_verified = waiver_verified and ok_partial
            all_missing_waived = ok_partial
            if not ok_partial:
                violations.append(
                    {
                        "code": "MISSING_REQUIRED_JOB1B_MODE",
                        "message": f"required Job 1B mode(s) did not execute: {missing_modes}",
                    }
                )
        if effective_mandatory and not ac_evidences:
            fully_waived_empty = bool(required_modes) and all_missing_waived and waiver_verified
            if not fully_waived_empty:
                violations.append(
                    {
                        "code": "JOB1B_NO_LIVE_EVIDENCE",
                        "message": (
                            f"change_type={change_type!r} (authenticated={pr_metadata_authenticated}) "
                            "mandates >=1 Job 1B live UAT mode"
                        ),
                    }
                )

    for idx, item in enumerate(ac_evidences):
        mode = item.get("mode")
        if mode not in JOB1B_MODES:
            violations.append(
                {
                    "code": "UNKNOWN_JOB1B_MODE",
                    "message": f"evidence[{idx}] mode {mode!r} not in {JOB1B_MODES}",
                }
            )
        if item.get("pass_authority") is not False:
            violations.append(
                {
                    "code": "ILLEGAL_PASS_AUTHORITY",
                    "message": f"evidence[{idx}] MUST NOT claim PASS authority",
                }
            )
        if item.get("vault_keys_present") is not False or item.get("judge_keys_present") is not False:
            violations.append(
                {
                    "code": "FORBIDDEN_SECRET_IN_JOB1B",
                    "message": f"evidence[{idx}] reported Vault or Judge key presence",
                }
            )
        if item.get("rung_failure_class"):
            violations.append(
                {
                    "code": str(item["rung_failure_class"]),
                    "message": f"evidence[{idx}] rung enforcement failed",
                }
            )

        if mode == "interactive_qllm_video":
            deltas = item.get("causal_3way_deltas")
            if not isinstance(deltas, Mapping) or deltas.get("any_causal_delta_observed") is not True:
                violations.append(
                    {
                        "code": "STATIC_OR_NO_CAUSAL_DELTA",
                        "message": f"evidence[{idx}] interactive_qllm_video failed causal delta audit",
                    }
                )
            if item.get("failure_discovered") is True:
                replay = item.get("clean_container_replay")
                replayed_clean = isinstance(replay, Mapping) and (
                    replay.get("clean_workspace_replayed") is True
                    or replay.get("clean_container_replayed") is True
                )
                if (
                    not replayed_clean
                    or not isinstance(replay, Mapping)
                    or replay.get("reproduced") is not True
                    or replay.get("failure_matches_original") is not True
                ):
                    violations.append(
                        {
                            "code": "FAILURE_NOT_REPRODUCED_IN_CLEAN_CONTAINER",
                            "message": (
                                f"evidence[{idx}] discovered failure was not deterministically "
                                "reproduced in a clean workspace/container"
                            ),
                        }
                    )
        elif mode == "physical_hardware_bench":
            if (
                item.get("camera_causal_delta_observed") is not True
                or item.get("sensor_causal_delta_observed") is not True
            ):
                violations.append(
                    {
                        "code": "MISSING_HARDWARE_CAUSAL_DELTA",
                        "message": f"evidence[{idx}] hardware bench requires both camera and sensor deltas",
                    }
                )
            if item.get("all_actuations_ok") is not True or item.get("any_safety_abort") is True:
                violations.append(
                    {
                        "code": "HARDWARE_ACTUATION_FAILED",
                        "message": f"evidence[{idx}] hardware actuation failed or triggered safety abort",
                    }
                )
            if int(item.get("cycles_executed") or 0) < 1:
                violations.append(
                    {
                        "code": "ZERO_HARDWARE_CYCLES",
                        "message": f"evidence[{idx}] executed 0 hardware cycles",
                    }
                )
            if item.get("failure_discovered") is True:
                replay = item.get("clean_container_replay")
                replayed_clean = isinstance(replay, Mapping) and (
                    replay.get("clean_workspace_replayed") is True
                    or replay.get("clean_container_replayed") is True
                )
                if not replayed_clean or not isinstance(replay, Mapping) or replay.get("reproduced") is not True:
                    violations.append(
                        {
                            "code": "FAILURE_NOT_REPRODUCED_IN_CLEAN_CONTAINER",
                            "message": f"evidence[{idx}] physical_hardware_bench failure was not deterministically replayed",
                        }
                    )
        elif mode in {"live_net_or_api", "live_llm_call", "scripted_live_cli"}:
            if item.get("causal_delta_observed") is not True:
                violations.append(
                    {
                        "code": "STATIC_OR_NO_CAUSAL_DELTA",
                        "message": f"evidence[{idx}] {mode} missing or false causal_delta_observed",
                    }
                )
            if "causal_delta" in item:
                cd = item.get("causal_delta")
                if not isinstance(cd, Mapping) or cd.get("passed") is not True:
                    violations.append(
                        {
                            "code": "STATIC_OR_NO_CAUSAL_DELTA",
                            "message": f"evidence[{idx}] {mode} causal_delta.passed must be true",
                        }
                    )
            if item.get("failure_discovered") is True:
                replay = item.get("clean_container_replay")
                replayed_clean = isinstance(replay, Mapping) and (
                    replay.get("clean_workspace_replayed") is True
                    or replay.get("clean_container_replayed") is True
                )
                if not replayed_clean or not isinstance(replay, Mapping) or replay.get("reproduced") is not True:
                    violations.append(
                        {
                            "code": "FAILURE_NOT_REPRODUCED_IN_CLEAN_CONTAINER",
                            "message": f"evidence[{idx}] {mode} failure was not deterministically reproduced in a clean workspace",
                        }
                    )

    rungs = [
        str(e["verified_at"])
        for e in ac_evidences
        if isinstance(e.get("verified_at"), str) and e["verified_at"] in RUNG_RANK
    ]
    if any(r == "human_required" for r in rungs):
        overall_rung = "human_required"
    elif rungs:
        overall_rung = min(rungs, key=lambda r: RUNG_RANK[r])
    else:
        overall_rung = "human_required" if skip_requested else "mocked_local"

    any_failure_discovered = any(e.get("failure_discovered") is True for e in ac_evidences)
    all_injection_alerts: list[dict[str, Any]] = []
    for e in ac_evidences:
        raw_alerts = e.get("prompt_injection_alerts")
        if isinstance(raw_alerts, list):
            for alert in raw_alerts:
                if isinstance(alert, Mapping):
                    all_injection_alerts.append(dict(alert))

    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "job": "Job_1B_Live_UAT",
        "task_id": task_id,
        "change_type": change_type,
        "head_sha": head_sha,
        "tree_hash": tree_hash,
        "pass_authority": False,
        "verdict_authority": "EVIDENCE_ONLY",
        "vault_keys_present": False,
        "judge_keys_present": False,
        "verified_at": overall_rung,
        "skip_requested": skip_requested,
        "pr_metadata_authenticated": bool(pr_metadata_authenticated),
        "required_modes": [str(m) for m in required_modes],
        "owner_waiver": dict(owner_waiver) if isinstance(owner_waiver, Mapping) else None,
        "owner_waiver_verified": waiver_verified,
        "any_failure_discovered": any_failure_discovered,
        "any_prompt_injection_detected": bool(all_injection_alerts),
        "prompt_injection_alert_count": len(all_injection_alerts),
        "evidence_bundle_valid": not violations,
        "violations": violations,
        "ac_evidences": [dict(e) for e in ac_evidences],
        "generated_at": utc_now_iso(),
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    if host_evidence_key is not None:
        if isinstance(host_evidence_key, str) and host_evidence_key.strip().startswith("ed25519-priv:"):
            raise LiveUATError(
                "FORBIDDEN_OWNER_PRIVATE_KEY_IN_JOB1B",
                "Job 1B refuses Owner/Ed25519 private keys; use an isolated HMAC host evidence key",
            )
        key = (
            host_evidence_key.encode("utf-8")
            if isinstance(host_evidence_key, str)
            else host_evidence_key
        )
        sig = hmac.new(key, canonical_json(manifest).encode("utf-8"), hashlib.sha256).hexdigest()
        manifest["host_evidence_sig"] = f"hmac-sha256:{sig}"

    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(manifest), encoding="utf-8", newline="\n")
    return manifest


def _resolve_mode_cwd(mode_cfg: Mapping[str, Any], base_dir: pathlib.Path) -> pathlib.Path:
    cwd = pathlib.Path(mode_cfg.get("cwd") or base_dir)
    return cwd if cwd.is_absolute() else (base_dir / cwd).resolve()


def _execute_interactive_mode(
    mode_cfg: Mapping[str, Any],
    *,
    base_dir: pathlib.Path,
    mode_declared_rung: str,
    task_id: str,
    head_sha: str,
    tree_hash: str,
    owner_waiver: Mapping[str, Any] | None,
    trusted: TrustedOperatorContext,
    audit_env: Mapping[str, str],
    scrubbed_env: Mapping[str, str],
    model_classifier: ModelClassifierFn | None = None,
) -> dict[str, Any]:
    cmd = [str(x) for x in (mode_cfg.get("sut_command") or [])]
    if not cmd:
        raise LiveUATError("SUT_COMMAND_MISSING", "interactive_qllm_video requires sut_command")
    cwd = _resolve_mode_cwd(mode_cfg, base_dir)

    is_containerized_split = False
    sut_exec_cmd = list(cmd)
    qllm_exec_prefix: list[str] = []
    any_container_flag = bool(trusted.container_runtime or trusted.sut_image or trusted.qllm_image)
    if any_container_flag:
        if not (trusted.container_runtime and trusted.sut_image and trusted.qllm_image):
            raise LiveUATError(
                "INCOMPLETE_CONTAINER_SPLIT_CONFIG",
                "split OCI container mode requires all three of --container-runtime, --sut-image, and --qllm-image",
            )
        if trusted.qllm_endpoint_url or not trusted.qllm_command:
            raise LiveUATError(
                "CONTAINER_B_IMAGE_BYPASSED",
                "cannot bypass --qllm-image with host --qllm-endpoint or omit --qllm-command; "
                "Container B MUST execute inside --qllm-image via --qllm-command",
            )
        specs = build_split_container_specs(
            sut_image=trusted.sut_image,
            qllm_image=trusted.qllm_image,
            fixed_timestep_ms=int(mode_cfg.get("fixed_timestep_ms", 16)),
            use_gpu=bool(mode_cfg.get("use_gpu", False)),
            display=trusted.xvfb_display or ":99",
        )
        split_cmds = build_split_container_commands(specs, runtime=trusted.container_runtime)
        sut_exec_cmd = split_cmds["container_a_cmd"] + cmd
        qllm_exec_prefix = split_cmds["container_b_cmd"]
        is_containerized_split = True

    qllm_close = None
    qllm_is_loopback_or_scripted = False
    if trusted.qllm_endpoint_url:
        qllm_adapter: Any = HttpContainerBQLLMAdapter(
            trusted.qllm_endpoint_url,
            api_key=(
                str(mode_cfg["qllm_api_key"])
                if mode_cfg.get("qllm_api_key")
                else (resolve_capped_llm_api_key(env=audit_env) or None)
            ),
            model=mode_cfg.get("qllm_model"),
            timeout_seconds=float(mode_cfg.get("qllm_timeout_seconds", 15.0)),
            allow_loopback_for_sandbox=bool(mode_cfg.get("allow_loopback_for_sandbox", False)),
        )
        qllm_is_loopback_or_scripted = qllm_adapter.is_loopback_endpoint
    elif trusted.qllm_command:
        qllm_adapter = SubprocessContainerBQLLMAdapter(
            qllm_exec_prefix + list(trusted.qllm_command),
            forbidden_sut_root=cwd,
        )
        qllm_close = qllm_adapter.close
    elif mode_cfg.get("scripted_intents"):
        waiver_ok, waiver_msg = verify_owner_waiver(
            owner_waiver,
            task_id=task_id,
            head_sha=head_sha,
            tree_hash=tree_hash,
            owner_public_key=trusted.pinned_owner_public_key,
            required_modes=["interactive_qllm_video"],
            now_utc=None,
        )
        if not waiver_ok:
            raise LiveUATError(
                "QLLM_REQUIRED_WITHOUT_OWNER_WAIVER",
                f"interactive_qllm_video requires a trusted Q-LLM (--qllm-endpoint or --qllm-command); "
                f"scripted_intents denied without verified Owner waiver ({waiver_msg})",
            )
        scripted_actions = list(mode_cfg.get("scripted_intents") or [])
        qllm_is_loopback_or_scripted = True

        class _OwnerWaivedPlanAdapter:
            def plan_next_action(self, obs: Any, turn: int, allowed: Any) -> dict[str, Any]:
                if turn - 1 < len(scripted_actions):
                    act = dict(scripted_actions[turn - 1])
                    act["turn_index"] = turn
                    return act
                return {
                    "turn_index": turn,
                    "action_type": "stop",
                    "target": "",
                    "parameters": {},
                    "rationale": "owner-waived scripted plan complete",
                }

        qllm_adapter = _OwnerWaivedPlanAdapter()
    else:
        raise LiveUATError(
            "QLLM_ADAPTER_MISSING",
            "interactive_qllm_video requires a trusted Q-LLM via --qllm-endpoint or --qllm-command",
        )

    frame_capturer: Any = None
    if trusted.xvfb_display:
        frame_capturer = XvfbFrameCapturer(display=trusted.xvfb_display)
    elif trusted.frame_capture_command:
        frame_capturer = CommandFrameCapturer(trusted.frame_capture_command)

    sut = SubprocessContainerAAdapter(
        sut_exec_cmd,
        cwd=cwd,
        use_gpu=bool(mode_cfg.get("use_gpu", False)),
        frame_capturer=frame_capturer,
        is_containerized_split=is_containerized_split,
    )
    try:
        return run_interactive_qllm_uat(
            container_a=sut,
            container_b=qllm_adapter,
            declared_rung=mode_declared_rung,
            claimed_rung=mode_cfg.get("claimed_rung") or mode_cfg.get("achieved_rung"),
            qllm_is_loopback_or_scripted=qllm_is_loopback_or_scripted,
            harness_invariants=mode_cfg.get("harness_invariants")
            if isinstance(mode_cfg.get("harness_invariants"), dict)
            else None,
            seed=int(mode_cfg.get("seed", 1337)),
            fixed_timestep_ms=int(mode_cfg.get("fixed_timestep_ms", 16)),
            max_turns=int(mode_cfg.get("max_turns", 25)),
            env=scrubbed_env,
            model_classifier=model_classifier,
        )
    finally:
        sut.close()
        if callable(qllm_close):
            qllm_close()


def execute_live_uat_spec(
    *,
    untrusted_spec: Mapping[str, Any],
    pr_metadata: Mapping[str, Any],
    trusted: TrustedOperatorContext,
    base_dir: pathlib.Path,
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Execute a Job 1B spec behind strict ``TrustedOperatorContext`` vs ``UntrustedManifestGuard``."""

    UntrustedManifestGuard.assert_no_trusted_fields(untrusted_spec, scope="manifest")
    UntrustedManifestGuard.assert_no_caller_evidence(untrusted_spec)

    audit_env = dict(trusted.ambient_env)
    if isinstance(untrusted_spec.get("env"), Mapping):
        audit_env.update({str(k): str(v) for k, v in untrusted_spec["env"].items()})

    auth_pr = verify_authenticated_pr_metadata(
        pr_metadata,
        manifest_spec=untrusted_spec,
        signature=trusted.pr_metadata_sig,
        public_key=trusted.pinned_owner_public_key,
    )

    assert_zero_judge_or_vault_keys(audit_env)
    scrubbed_env, env_findings = build_scrubbed_env(source_env=None)
    if env_findings:
        raise LiveUATError("LIVE_UAT_ENV_SCRUB_FAILED", "; ".join(f["detail"] for f in env_findings))

    task_id = auth_pr["task_id"]
    change_type = auth_pr["change_type"]
    head_sha = auth_pr["head_sha"]
    tree_hash = auth_pr["tree_hash"]
    auth_declared_rung = auth_pr["declared_rung"]
    model_classifier = build_model_classifier_from_context(trusted, allow_loopback=False)

    raw_modes = untrusted_spec.get("modes") or []
    if not isinstance(raw_modes, list):
        raise LiveUATError("INVALID_MODES", "spec.modes must be a list")

    for mode_cfg in raw_modes:
        if not isinstance(mode_cfg, Mapping):
            raise LiveUATError("INVALID_MODE_CONFIG", "each entry in spec.modes must be a mapping")
        UntrustedManifestGuard.assert_no_trusted_fields(mode_cfg, scope="mode config")

    skip_requested = bool(untrusted_spec.get("skip_requested", False))
    declared_mode_names = [
        str(m.get("mode"))
        for m in raw_modes
        if isinstance(m, Mapping) and str(m.get("mode") or "").strip()
    ]
    required_modes = list(
        dict.fromkeys(
            list(auth_pr["required_modes"])
            + [str(m) for m in (untrusted_spec.get("required_modes") or []) if str(m).strip()]
            + ([] if skip_requested else declared_mode_names)
        )
    )

    raw_waiver = untrusted_spec.get("owner_waiver")
    waived_modes_set: set[str] = set()
    if raw_waiver is not None:
        waiver_ok, _ = verify_owner_waiver(
            raw_waiver if isinstance(raw_waiver, Mapping) else None,
            task_id=task_id,
            head_sha=head_sha,
            tree_hash=tree_hash,
            owner_public_key=trusted.pinned_owner_public_key,
            required_modes=(),
            now_utc=None,
        )
        if not waiver_ok:
            return build_job1b_manifest(
                task_id=task_id,
                change_type=change_type,
                head_sha=head_sha,
                tree_hash=tree_hash,
                ac_evidences=[],
                env=scrubbed_env,
                skip_requested=skip_requested,
                pr_metadata_authenticated=bool(auth_pr.get("metadata_authenticated", False)),
                required_modes=required_modes,
                owner_waiver=raw_waiver if isinstance(raw_waiver, Mapping) else {"raw": raw_waiver},
                owner_public_key=trusted.pinned_owner_public_key,
                now_utc=None,
                host_evidence_key=trusted.host_evidence_key,
                out_path=out_path,
            )
        assert isinstance(raw_waiver, Mapping)
        waived_modes_set = {
            str(m) for m in (raw_waiver.get("waived_modes") or []) if str(m).strip()
        }

    ac_evidences: list[dict[str, Any]] = []
    for mode_cfg in raw_modes:
        mode = mode_cfg.get("mode")
        mode_declared_rung = str(mode_cfg.get("declared_rung") or auth_declared_rung)
        if mode_declared_rung not in RUNG_RANK:
            raise LiveUATError("INVALID_RUNG", f"invalid declared_rung {mode_declared_rung!r}")
        if RUNG_RANK[mode_declared_rung] < RUNG_RANK[auth_declared_rung]:
            raise LiveUATError(
                "PR_METADATA_MISMATCH",
                f"mode declared_rung {mode_declared_rung!r} weakens authenticated PR metadata {auth_declared_rung!r}",
            )

        if isinstance(mode, str) and mode in waived_modes_set:
            is_interactive_scripted_downgrade = (
                mode == "interactive_qllm_video"
                and bool(mode_cfg.get("scripted_intents"))
                and not skip_requested
            )
            if not is_interactive_scripted_downgrade:
                continue

        if mode == "scripted_live_cli":
            ac_evidences.append(
                run_scripted_live_cli_uat(
                    steps=mode_cfg.get("steps") or [],
                    cwd=_resolve_mode_cwd(mode_cfg, base_dir),
                    declared_rung=mode_declared_rung,
                    claimed_rung=mode_cfg.get("claimed_rung") or mode_cfg.get("achieved_rung"),
                    env=scrubbed_env,
                    model_classifier=model_classifier,
                )
            )
        elif mode == "live_net_or_api":
            app_steps = mode_cfg.get("app_steps")
            if not isinstance(app_steps, list) or not app_steps:
                raise LiveUATError(
                    "APP_STEPS_MISSING",
                    "live_net_or_api MUST exercise the actual SUT app via app_steps routed through "
                    "the local egress broker proxy (bare manifest requests cannot stand in for app traffic)",
                )
            policy_cfg = mode_cfg.get("policy") or {}
            inject_hdr_raw = policy_cfg.get("inject_auth_header") or policy_cfg.get("sandbox_key_header")
            inject_hdr = str(inject_hdr_raw).strip() if inject_hdr_raw else None
            policy = EgressPolicy(
                allowed_hosts=tuple(policy_cfg.get("allowed_hosts") or ()),
                allowed_verbs=tuple(policy_cfg.get("allowed_verbs") or ("GET", "POST")),
                allowed_ports=tuple(int(p) for p in (policy_cfg.get("allowed_ports") or (80, 443))),
                max_requests=int(policy_cfg.get("max_requests") or 20),
                max_response_bytes=int(policy_cfg.get("max_response_bytes") or 262_144),
                timeout_seconds=float(policy_cfg.get("timeout_seconds") or 10.0),
                allow_loopback_for_sandbox=bool(policy_cfg.get("allow_loopback_for_sandbox", False)),
                inject_auth_header=inject_hdr,
                inject_auth_scheme=str(policy_cfg.get("inject_auth_scheme", "Bearer")),
                inject_auth_hosts=tuple(policy_cfg.get("inject_auth_hosts") or ()),
            )
            assert_zero_judge_or_vault_keys(audit_env)
            sandbox_api_key = audit_env.get("LIVE_TEST_SANDBOX_KEY") if inject_hdr else None
            broker = ScopedEgressBroker(
                policy,
                env=scrubbed_env,
                model_classifier=model_classifier,
                sandbox_api_key=sandbox_api_key,
                forbidden_key_hashes=tuple(mode_cfg.get("forbidden_key_hashes") or ()),
            )
            ac_evidences.append(
                run_app_through_egress_broker(
                    app_steps=app_steps,
                    broker=broker,
                    cwd=_resolve_mode_cwd(mode_cfg, base_dir),
                    declared_rung=mode_declared_rung,
                    claimed_rung=mode_cfg.get("claimed_rung") or mode_cfg.get("achieved_rung"),
                    env=scrubbed_env,
                )
            )
        elif mode == "live_llm_call":
            endpoint_url = str(mode_cfg.get("endpoint_url") or "").strip()
            if not endpoint_url:
                raise LiveUATError("LLM_ENDPOINT_MISSING", "live_llm_call requires endpoint_url")
            app_steps = mode_cfg.get("app_steps")
            if not isinstance(app_steps, list) or not app_steps:
                raise LiveUATError(
                    "APP_STEPS_MISSING",
                    "live_llm_call MUST exercise the actual SUT app via app_steps routed through "
                    "the local capped LLM proxy (bare manifest prompts cannot stand in for app traffic)",
                )
            test_key = resolve_capped_llm_api_key(
                str(mode_cfg.get("test_app_llm_key") or ""),
                env=audit_env,
            )
            budget_cfg = mode_cfg.get("budget") or {}
            budget = LLMBudgetCap(
                max_calls=int(budget_cfg.get("max_calls", 10)),
                max_total_tokens=int(budget_cfg.get("max_total_tokens", 16_000)),
                max_cost_usd=float(budget_cfg.get("max_cost_usd", 0.50)),
                min_usd_per_1k_tokens=float(budget_cfg.get("min_usd_per_1k_tokens", 0.001)),
            )
            allow_loopback = bool(mode_cfg.get("allow_loopback_for_sandbox", False))
            measured_rung = measure_network_endpoint_rung(
                [endpoint_url], allow_loopback=allow_loopback, custom_transport=False
            )
            provider = make_http_llm_provider(
                endpoint_url,
                model=str(mode_cfg.get("model") or "test-model"),
                timeout_seconds=float(mode_cfg.get("timeout_seconds", 15.0)),
                allow_loopback_for_sandbox=allow_loopback,
                extra_headers=mode_cfg.get("headers") if isinstance(mode_cfg.get("headers"), dict) else None,
            )
            runner = CappedLLMRunner(
                test_app_llm_key=test_key,
                budget=budget,
                provider=provider,
                env=scrubbed_env,
                forbidden_key_hashes=tuple(mode_cfg.get("forbidden_key_hashes") or ()),
                model_classifier=model_classifier,
            )
            ac_evidences.append(
                run_app_through_capped_llm(
                    app_steps=app_steps,
                    llm_runner=runner,
                    cwd=_resolve_mode_cwd(mode_cfg, base_dir),
                    declared_rung=mode_declared_rung,
                    claimed_rung=mode_cfg.get("claimed_rung") or mode_cfg.get("achieved_rung"),
                    measured_rung=measured_rung,
                    env=scrubbed_env,
                )
            )
        elif mode == "interactive_qllm_video":
            ac_evidences.append(
                _execute_interactive_mode(
                    mode_cfg,
                    base_dir=base_dir,
                    mode_declared_rung=mode_declared_rung,
                    task_id=task_id,
                    head_sha=head_sha,
                    tree_hash=tree_hash,
                    owner_waiver=untrusted_spec.get("owner_waiver"),
                    trusted=trusted,
                    audit_env=audit_env,
                    scrubbed_env=scrubbed_env,
                    model_classifier=model_classifier,
                )
            )
        elif mode == "physical_hardware_bench":
            bench_cmd = [str(x) for x in (mode_cfg.get("bench_command") or [])]
            if not bench_cmd:
                raise LiveUATError("BENCH_COMMAND_MISSING", "physical_hardware_bench requires bench_command")
            bench = SubprocessHardwareBenchAdapter(
                bench_id=str(mode_cfg.get("bench_id") or "hardware-bench-01"),
                command=bench_cmd,
                cwd=_resolve_mode_cwd(mode_cfg, base_dir),
                camera_capture_command=trusted.camera_capture_command,
                hardware_device_paths=list(trusted.hardware_devices),
                timeout_seconds=float(mode_cfg.get("timeout_seconds", 60.0)),
            )
            ac_evidences.append(
                run_hardware_bench_uat(
                    bench=bench,
                    cycle_commands=mode_cfg.get("cycle_commands") or [],
                    min_cycles=int(mode_cfg.get("min_cycles", 1)),
                    declared_rung=mode_declared_rung,
                    claimed_rung=mode_cfg.get("claimed_rung") or mode_cfg.get("achieved_rung"),
                    env=scrubbed_env,
                )
            )
        else:
            raise LiveUATError(
                "UNSUPPORTED_JOB1B_MODE",
                f"unsupported Job 1B mode {mode!r}; must be one of "
                "live_net_or_api, live_llm_call, interactive_qllm_video, "
                "physical_hardware_bench, scripted_live_cli",
            )

    return build_job1b_manifest(
        task_id=task_id,
        change_type=change_type,
        head_sha=head_sha,
        tree_hash=tree_hash,
        ac_evidences=ac_evidences,
        env=scrubbed_env,
        skip_requested=skip_requested,
        pr_metadata_authenticated=bool(auth_pr.get("metadata_authenticated", False)),
        required_modes=required_modes,
        owner_waiver=raw_waiver,
        owner_public_key=trusted.pinned_owner_public_key,
        now_utc=None,
        host_evidence_key=trusted.host_evidence_key,
        out_path=out_path,
    )
