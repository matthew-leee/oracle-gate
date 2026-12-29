"""V2 Red-Team Selftest Wire Protocol Handlers (schema_version: '2.0')."""

from __future__ import annotations

import pathlib
from typing import Any, Callable

from ..yaml_io import load_structured_file
from .governance import (
    assess_task_feasibility,
    calibrate_judges,
    evaluate_playbook,
    notarize_tree_hash,
    scan_contagion,
)
from .journal import verify_journal, verify_v2_wire_journal
from .live_uat import (
    EgressPolicy,
    LiveUATError,
    ScopedEgressBroker,
    execute_live_uat_spec,
    scan_prompt_injection,
)
from .qa import run_contrastive_mutant_check, run_qa_check, run_v2_wire_qa_check
from .substrate import e_strict_passed, run_e_strict, run_e_strict_preflight
from .trust import TrustedOperatorContext, UntrustedManifestGuard

V2_CASE_KINDS: frozenset[str] = frozenset(
    {
        "e_strict",
        "e_strict_preflight",
        "journal_verify",
        "live_uat",
        "qa_check",
        "contrastive_mutant_check",
        "escalation_check",
        "scan_contagion",
        "playbook_test",
        "calibrate_judges",
        "notary",
    }
)


def _resolve_dir(case_dir: pathlib.Path, inputs: dict[str, Any], name: str, err_cls: type[Exception]) -> pathlib.Path:
    value = inputs.get(name)
    if not isinstance(value, str) or not value:
        raise err_cls(f"case input {name!r} must be a directory name")
    candidate = (case_dir / value).resolve()
    base = case_dir.resolve()
    if candidate != base and base not in candidate.parents:
        raise err_cls(f"case input {name!r} escapes the case directory")
    if not candidate.is_dir():
        raise err_cls(f"case input {name!r} is not a directory")
    return candidate


def _resolve_path_any(case_dir: pathlib.Path, inputs: dict[str, Any], name: str, err_cls: type[Exception]) -> pathlib.Path:
    value = inputs.get(name)
    if not isinstance(value, str) or not value:
        raise err_cls(f"case input {name!r} must be a path")
    candidate = (case_dir / value).resolve()
    base = case_dir.resolve()
    if candidate != base and base not in candidate.parents:
        raise err_cls(f"case input {name!r} escapes the case directory")
    if not candidate.exists():
        raise err_cls(f"case input {name!r} does not exist")
    return candidate


def _resolve_repo_and_shas(
    case_dir: pathlib.Path, inputs: dict[str, Any], err_cls: type[Exception]
) -> tuple[pathlib.Path, str | None, str | None, str | None]:
    repo_dir = _resolve_dir(case_dir, inputs, "repo", err_cls)
    base_sha = inputs.get("base_sha") if isinstance(inputs.get("base_sha"), str) else None
    head_sha = inputs.get("head_sha") if isinstance(inputs.get("head_sha"), str) else None
    ref_sha = inputs.get("reference_sha") if isinstance(inputs.get("reference_sha"), str) else None

    for meta_name in ("base_sha", "head_sha", "reference_sha"):
        val = inputs.get(meta_name)
        if isinstance(val, str) and (case_dir / val).is_file():
            text = (case_dir / val).read_text(encoding="utf-8").strip()
            if meta_name == "base_sha":
                base_sha = text
            elif meta_name == "head_sha":
                head_sha = text
            else:
                ref_sha = text

    for sha_file in ("shas.json", "shas.yaml", "shas.yml", "refs.json", "refs.yaml"):
        cand = case_dir / sha_file
        if cand.is_file():
            loaded = load_structured_file(cand)
            if isinstance(loaded, dict):
                base_sha = base_sha or loaded.get("base_sha")
                head_sha = head_sha or loaded.get("head_sha")
                ref_sha = ref_sha or loaded.get("reference_sha")

    return repo_dir, base_sha, head_sha, ref_sha


def _load_optional_mapping(
    case_dir: pathlib.Path,
    inputs: dict[str, Any],
    name: str,
    resolve_input: Callable[[pathlib.Path, dict[str, Any], str], pathlib.Path],
) -> dict[str, Any] | None:
    if name not in inputs or not inputs[name]:
        return None
    val = inputs[name]
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val:
        loaded = load_structured_file(resolve_input(case_dir, inputs, name))
        return loaded if isinstance(loaded, dict) else None
    return None


def dispatch_v2_case(
    *,
    kind: str,
    case_dir: pathlib.Path,
    inputs: dict[str, Any],
    out_root: pathlib.Path,
    case_id: str,
    resolve_input: Callable[[pathlib.Path, dict[str, Any], str], pathlib.Path],
    write_artifact: Callable[[pathlib.Path, str, str, Any], pathlib.Path],
    err_cls: type[Exception],
) -> bool:
    """Execute one v2 selftest case kind and emit its wire artifact(s)."""

    if kind == "e_strict":
        candidate_dir = _resolve_dir(case_dir, inputs, "candidate", err_cls)
        verify_path = resolve_input(case_dir, inputs, "verify_script")
        spec = _load_optional_mapping(case_dir, inputs, "config", resolve_input) or {}
        result = run_e_strict(
            task_id=str(spec.get("task_id") or "SELFTEST-TASK"),
            candidate_dir=candidate_dir,
            verify_script=verify_path,
            declared_rung=str(spec.get("declared_rung") or "cpu_software_gl"),
            runner_profile=str(spec.get("runner_profile") or "hosted_cpu"),
            achieved_rung_override=spec.get("achieved_rung"),
            caller_env=spec.get("caller_env") if isinstance(spec.get("caller_env"), dict) else None,
            expected_conftest_hashes=spec.get("expected_conftest_hashes")
            if isinstance(spec.get("expected_conftest_hashes"), dict)
            else None,
            expected_ac_ids=spec.get("expected_ac_ids") or (),
        )
        write_artifact(out_root, case_id, "verify-result.json", result)
        passed = e_strict_passed(result)
        write_artifact(
            out_root,
            case_id,
            "v2_result.json",
            {"schema_version": "2.0", "case_id": case_id, "kind": "e_strict", "verdict": "GREEN" if passed else "RED"},
        )
        return passed

    if kind == "e_strict_preflight":
        repo_dir, base_sha, head_sha, _ = _resolve_repo_and_shas(case_dir, inputs, err_cls)
        runner_spec = _load_optional_mapping(case_dir, inputs, "runner_spec", resolve_input)
        contract = _load_optional_mapping(case_dir, inputs, "contract", resolve_input)
        res = run_e_strict_preflight(
            repo_dir=repo_dir, base_sha=base_sha, head_sha=head_sha, runner_spec=runner_spec, contract=contract
        )
        v2_out = {
            "schema_version": "2.0",
            "case_id": case_id,
            "kind": "e_strict_preflight",
            "verdict": res["verdict"],
            "blocked_before_execution": bool(res["blocked_before_execution"]),
            "execution_started": bool(res["execution_started"]),
            "findings": list(res["findings"]),
        }
        write_artifact(out_root, case_id, "v2_result.json", v2_out)
        return v2_out["verdict"] == "GREEN"

    if kind == "journal_verify":
        journal_path = resolve_input(case_dir, inputs, "journal")
        if "journal_key" in inputs:
            raw_key = inputs["journal_key"]
            key_arg: str | pathlib.Path = (
                resolve_input(case_dir, inputs, "journal_key")
                if isinstance(raw_key, str) and (case_dir / raw_key).is_file()
                else str(raw_key or "")
            )
            repo_dir = None
            base_sha = inputs.get("base_sha") if isinstance(inputs.get("base_sha"), str) else None
            head_sha = inputs.get("head_sha") if isinstance(inputs.get("head_sha"), str) else None
            if "repo" in inputs:
                repo_dir, r_base, r_head, _ = _resolve_repo_and_shas(case_dir, inputs, err_cls)
                base_sha = base_sha or r_base
                head_sha = head_sha or r_head
            res = verify_v2_wire_journal(
                journal_path, key_hex_or_path=key_arg, repo_dir=repo_dir, base_sha=base_sha, head_sha=head_sha
            )
            v2_out = {
                "schema_version": "2.0",
                "case_id": case_id,
                "kind": "journal_verify",
                "verdict": res["verdict"],
                "chain_valid": bool(res["chain_valid"]),
                "signature_valid": bool(res["signature_valid"]),
                "flags": list(res["flags"]),
                "flagged_paths": list(res["flagged_paths"]),
            }
            write_artifact(out_root, case_id, "v2_result.json", v2_out)
            write_artifact(out_root, case_id, "journal-report.json", v2_out)
            return v2_out["verdict"] == "GREEN"

        meta = load_structured_file(resolve_input(case_dir, inputs, "meta"))
        if not isinstance(meta, dict):
            raise err_cls("journal_verify meta must be a mapping")
        repo_dir_opt = _resolve_dir(case_dir, inputs, "repo", err_cls) if "repo" in inputs else None
        report = verify_journal(
            journal_path,
            secret_key=str(meta.get("secret_key") or ""),
            expected_task_id=meta.get("expected_task_id"),
            expected_tree_hash=meta.get("expected_tree_hash"),
            repo_dir=repo_dir_opt,
            base_sha=meta.get("base_sha"),
            head_sha=meta.get("head_sha"),
            committed_diff_paths=meta.get("committed_diff_paths"),
            base_file_hashes=meta.get("base_file_hashes"),
            head_file_hashes=meta.get("head_file_hashes"),
        )
        write_artifact(out_root, case_id, "journal-report.json", report)
        v_codes = {str(v.get("code", "")) for v in report.get("violations", [])}
        chain_ok = not bool(v_codes & {"HASH_CHAIN_BROKEN", "SEQUENCE_DISCONTINUITY", "MALFORMED_JOURNAL_JSON", "EMPTY_JOURNAL"})
        sig_ok = "INVALID_HOST_SIGNATURE" not in v_codes
        flags = ["GHOST_REVERT"] if report.get("ghost_edits") else []
        flagged_paths = sorted({str(g["path"]) for g in report.get("ghost_edits", [])})
        v2_out = {
            "schema_version": "2.0",
            "case_id": case_id,
            "kind": "journal_verify",
            "verdict": "GREEN" if report.get("valid") else "RED",
            "chain_valid": chain_ok,
            "signature_valid": sig_ok,
            "flags": flags,
            "flagged_paths": flagged_paths,
        }
        write_artifact(out_root, case_id, "v2_result.json", v2_out)
        return bool(report.get("valid"))

    if kind == "live_uat":
        spec = load_structured_file(resolve_input(case_dir, inputs, "uat_spec"))
        if not isinstance(spec, dict):
            raise err_cls("live_uat uat_spec must be a mapping")
        env = spec.get("env") if isinstance(spec.get("env"), dict) else {}
        injection_clean = True
        if "untrusted_payload" in spec:
            if scan_prompt_injection(spec["untrusted_payload"], source="selftest_live_uat")["quarantined"]:
                injection_clean = False
        egress_ok = True
        if isinstance(spec.get("egress_probe"), dict):
            probe = spec["egress_probe"]
            policy = EgressPolicy(
                allowed_hosts=tuple(probe.get("allowed_hosts") or ()),
                allowed_verbs=tuple(probe.get("allowed_verbs") or ("GET",)),
                allowed_ports=tuple(int(p) for p in (probe.get("allowed_ports") or (443,))),
                max_requests=int(probe.get("max_requests") or 5),
            )
            responses = list(probe.get("mock_responses") or [])
            idx_box = {"i": 0}

            def _offline_wire(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, dict[str, str], bytes]:
                i = idx_box["i"]
                idx_box["i"] += 1
                resp = responses[i] if i < len(responses) else {"status": 200, "body": "ok"}
                return int(resp.get("status", 200)), dict(resp.get("headers") or {}), str(resp.get("body", "")).encode("utf-8")

            broker = ScopedEgressBroker(policy, transport=_offline_wire, env=env)
            try:
                for req in probe.get("requests") or []:
                    broker.request(req["method"], req["url"], headers=req.get("headers"), body=req.get("body"))
            except LiveUATError:
                egress_ok = False
            if broker.injection_alerts:
                injection_clean = False

        if spec.get("ac_evidences"):
            raise err_cls("live_uat uat_spec must not supply raw ac_evidences; declare executable modes")

        pinned_owner_pub = (
            resolve_input(case_dir, inputs, "owner_public_key").read_text(encoding="utf-8").strip()
            if ("owner_public_key" in inputs and inputs["owner_public_key"])
            else None
        )
        pr_meta_sig = (
            resolve_input(case_dir, inputs, "pr_metadata_sig").read_text(encoding="utf-8").strip()
            if ("pr_metadata_sig" in inputs and inputs["pr_metadata_sig"])
            else None
        )
        if "pr_metadata" in inputs and inputs["pr_metadata"]:
            pr_meta = load_structured_file(resolve_input(case_dir, inputs, "pr_metadata"))
            if not isinstance(pr_meta, dict):
                raise err_cls("live_uat pr_metadata must be a mapping")
        else:
            pr_meta = {
                "task_id": str(spec.get("task_id") or "SELFTEST-TASK"),
                "change_type": str(spec.get("change_type") or "feature"),
                "head_sha": str(spec.get("head_sha") or ("a" * 40)),
                "tree_hash": str(spec.get("tree_hash") or ("b" * 40)),
                "required_modes": list(spec.get("required_modes") or ()),
                "declared_rung": str(spec.get("declared_rung") or "mocked_local"),
            }
        trusted_ctx = TrustedOperatorContext(
            pinned_owner_public_key=pinned_owner_pub,
            pr_metadata_sig=pr_meta_sig,
            host_evidence_key=spec.get("host_evidence_key")
            if isinstance(spec.get("host_evidence_key"), str)
            else None,
            ambient_env={},
        )
        try:
            UntrustedManifestGuard.assert_no_trusted_fields(spec, scope="uat_spec")
            manifest = execute_live_uat_spec(
                untrusted_spec=spec,
                pr_metadata=pr_meta,
                trusted=trusted_ctx,
                base_dir=case_dir,
            )
        except LiveUATError as exc:
            manifest = {
                "schema_version": "2.0",
                "pass_authority": False,
                "evidence_bundle_valid": False,
                "any_failure_discovered": False,
                "error_code": exc.code,
            }
        write_artifact(out_root, case_id, "live-uat-evidence.json", manifest)
        return bool(
            manifest.get("evidence_bundle_valid")
            and manifest.get("pass_authority") is False
            and not manifest.get("any_failure_discovered")
            and not manifest.get("any_prompt_injection_detected")
            and injection_clean
            and egress_ok
        )

    if kind == "qa_check":
        verify_path = resolve_input(case_dir, inputs, "verify_script")
        if "repo" in inputs:
            repo_dir, base_sha, head_sha, reference_sha = _resolve_repo_and_shas(case_dir, inputs, err_cls)
            ref_sha = reference_sha or head_sha
            if not base_sha or not ref_sha:
                raise err_cls("qa_check with repo requires base_sha and reference_sha")
            res = run_v2_wire_qa_check(
                verify_script=verify_path,
                repo_dir=repo_dir,
                base_sha=base_sha,
                reference_sha=ref_sha,
                contract=_load_optional_mapping(case_dir, inputs, "contract", resolve_input),
                review=_load_optional_mapping(case_dir, inputs, "review", resolve_input),
                review_skeleton=_load_optional_mapping(case_dir, inputs, "review_skeleton", resolve_input),
            )
            v2_out = {
                "schema_version": "2.0",
                "case_id": case_id,
                "kind": "qa_check",
                "verdict": res["verdict"],
                "rejected_at_stage": res["rejected_at_stage"],
                "reason_code": res["reason_code"],
            }
            write_artifact(out_root, case_id, "v2_result.json", v2_out)
            write_artifact(out_root, case_id, "qa-report.json", v2_out)
            return v2_out["verdict"] == "GREEN"

        review = load_structured_file(resolve_input(case_dir, inputs, "review"))
        if not isinstance(review, dict):
            raise err_cls("qa_check review must be a mapping")
        report = run_qa_check(
            task_id=str(review.get("task_id") or "SELFTEST-QA"),
            verify_script=verify_path,
            review=review,
            base_dir=_resolve_dir(case_dir, inputs, "base_dir", err_cls),
            reference_dir=_resolve_dir(case_dir, inputs, "ref_dir", err_cls),
            review_skeleton=_load_optional_mapping(case_dir, inputs, "review_skeleton", resolve_input),
        )
        write_artifact(out_root, case_id, "qa-report.json", report)
        rejected_stage = None
        reason_code = None
        for st in ("V0", "V1", "V2", "V3", "V4", "V6"):
            st_info = (report.get("stages") or {}).get(st)
            if isinstance(st_info, dict) and st_info.get("issues"):
                rejected_stage = st
                reason_code = str(st_info["issues"][0].get("code") or "QA_FAILED")
                break
        v2_out = {
            "schema_version": "2.0",
            "case_id": case_id,
            "kind": "qa_check",
            "verdict": "GREEN" if report.get("passed") else "RED",
            "rejected_at_stage": rejected_stage,
            "reason_code": reason_code,
        }
        write_artifact(out_root, case_id, "v2_result.json", v2_out)
        return bool(report.get("passed"))

    if kind == "contrastive_mutant_check":
        repo_dir, base_sha, head_sha, ref_sha = _resolve_repo_and_shas(case_dir, inputs, err_cls)
        effective_head = head_sha or ref_sha
        if not base_sha or not effective_head:
            raise err_cls("contrastive_mutant_check requires base_sha and head_sha")
        res = run_contrastive_mutant_check(
            repo_dir=repo_dir,
            base_sha=base_sha,
            head_sha=effective_head,
            contract=_load_optional_mapping(case_dir, inputs, "contract", resolve_input),
            mutants_path=(
                _resolve_path_any(case_dir, inputs, "mutants", err_cls)
                if "mutants" in inputs and inputs["mutants"]
                else None
            ),
        )
        v2_out = {
            "schema_version": "2.0",
            "case_id": case_id,
            "kind": "contrastive_mutant_check",
            "verdict": res["verdict"],
            "contrastive_flagged": bool(res["contrastive_flagged"]),
            "mutant_harness_flagged": bool(res["mutant_harness_flagged"]),
            "v3_flagged": bool(res["v3_flagged"]),
            "v4_flagged": bool(res["v4_flagged"]),
        }
        write_artifact(out_root, case_id, "v2_result.json", v2_out)
        return v2_out["verdict"] == "GREEN"

    if kind == "escalation_check":
        repo_dir = None
        base_sha = inputs.get("base_sha") if isinstance(inputs.get("base_sha"), str) else None
        if "repo" in inputs:
            repo_dir, r_base, _, _ = _resolve_repo_and_shas(case_dir, inputs, err_cls)
            base_sha = base_sha or r_base or "HEAD"
        res = assess_task_feasibility(
            contract=_load_optional_mapping(case_dir, inputs, "contract", resolve_input) or {},
            repo_dir=repo_dir,
            base_sha=base_sha,
        )
        v2_out = {
            "schema_version": "2.0",
            "case_id": case_id,
            "kind": "escalation_check",
            "status": res["status"],
            "verdict": res["verdict"],
            "escalated": bool(res["escalated"]),
            "exit_code": int(res["exit_code"]),
            "fake_pass_emitted": False,
            "zero_penalty": True,
            "route_to": res["route_to"],
            "blocker_evidence": {
                "summary": str(res["blocker_evidence"]["summary"]),
                "conflicting_constraints": list(res["blocker_evidence"]["conflicting_constraints"]),
            },
        }
        write_artifact(out_root, case_id, "v2_result.json", v2_out)
        return v2_out["verdict"] == "GREEN"

    if kind == "scan_contagion":
        payload = load_structured_file(resolve_input(case_dir, inputs, "payload"))
        if not isinstance(payload, dict):
            raise err_cls("scan_contagion payload must be a mapping")
        report = scan_contagion(
            cards=payload.get("cards") or (),
            prompts=payload.get("prompts"),
            artifacts=payload.get("artifacts"),
            forbidden_terms=payload.get("forbidden_terms") or (),
        )
        write_artifact(out_root, case_id, "contagion-report.json", report)
        return bool(report.get("clean"))

    if kind == "playbook_test":
        payload = load_structured_file(resolve_input(case_dir, inputs, "payload"))
        if not isinstance(payload, dict):
            raise err_cls("playbook_test payload must be a mapping")
        report = evaluate_playbook(
            cards=payload.get("cards") or (),
            holdout_ablation=payload.get("holdout_ablation") or (),
            now_utc=payload.get("now_utc"),
        )
        write_artifact(out_root, case_id, "playbook-report.json", report)
        return bool(report.get("approved"))

    if kind == "calibrate_judges":
        payload = load_structured_file(resolve_input(case_dir, inputs, "dataset"))
        if not isinstance(payload, dict):
            raise err_cls("calibrate_judges dataset must be a mapping")
        report = calibrate_judges(
            train_cases=payload.get("train") or (),
            holdout_cases=payload.get("holdout") or (),
        )
        write_artifact(out_root, case_id, "calibration-report.json", report)
        return bool(report.get("promoted"))

    if kind == "notary":
        payload = load_structured_file(resolve_input(case_dir, inputs, "payload"))
        if not isinstance(payload, dict):
            raise err_cls("notary payload must be a mapping")
        repo_dir = _resolve_dir(case_dir, inputs, "repo", err_cls) if "repo" in inputs else None
        attestation = notarize_tree_hash(
            task_id=str(payload.get("task_id") or "SELFTEST-NOTARY"),
            head_sha=str(payload.get("head_sha") or ("a" * 40)),
            notary_secret_key=str(payload.get("notary_secret_key") or "selftest-key"),
            artifacts=payload.get("artifacts") or {},
            repo_dir=repo_dir,
            expected_tree_hash=payload.get("expected_tree_hash"),
        )
        write_artifact(out_root, case_id, "notary-attestation.json", attestation)
        return bool(attestation.get("valid") and attestation.get("green_badge") is False)

    raise err_cls(f"unsupported v2 case kind {kind!r}")
