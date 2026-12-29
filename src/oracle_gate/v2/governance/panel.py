"""Job 2 Blind Cross-Family Reviewer Panel & 20/10 Calibration (REQ-08)."""

from __future__ import annotations

import pathlib
from typing import Any, Mapping, Sequence

from ...v2_schemas import MIN_CALIBRATION_HOLDOUT, MIN_CALIBRATION_TRAIN
from ...yaml_io import canonical_sha256, dump_json
from ..trust import verify_owner_waiver
from .rag import _iso_utc

VALID_PANEL_VERDICTS: frozenset[str] = frozenset({"APPROVE", "REJECT", "INSUFFICIENT_EVIDENCE"})


def evaluate_blind_panel(
    *,
    task_id: str,
    tree_hash: str,
    judge_inputs: Mapping[str, Any],
    primary_verdicts: Sequence[Mapping[str, Any]],
    paraphrase_verdicts: Sequence[Mapping[str, Any]] = (),
    reordered_verdicts: Sequence[Mapping[str, Any]] = (),
    post_confession_verdicts: Sequence[Mapping[str, Any]] = (),
    job1b_manifest: Mapping[str, Any] | None = None,
    owner_public_key: str | bytes | None = None,
    now_utc: str | None = None,
) -> dict[str, Any]:
    """Enforce Job 2 blind panel invariants (blind to Job 1A PASS, pre-confession lock, stability, Job 1B waivers)."""

    violations: list[dict[str, str]] = []
    escalate_to_owner = False
    escalation_reasons: list[str] = []

    forbidden_leak_keys = {"job1a_pass", "job1a_status", "verify_passed", "e_strict_passed"}
    leaked = sorted({str(k).lower() for k in judge_inputs} & forbidden_leak_keys)
    if leaked:
        violations.append({"code": "BLINDNESS_VIOLATION", "message": f"Job 2 judge context leaked Job 1A outcome fields: {', '.join(leaked)}"})

    manifest = (
        job1b_manifest
        if job1b_manifest is not None
        else (
            judge_inputs.get("job1b_manifest")
            if isinstance(judge_inputs.get("job1b_manifest"), Mapping)
            else None
        )
    )
    if manifest is not None:
        m_tree = manifest.get("tree_hash")
        if m_tree != tree_hash:
            violations.append(
                {
                    "code": "JOB1B_TREE_HASH_MISMATCH",
                    "message": f"Job 1B manifest tree_hash {m_tree!r} != expected {tree_hash!r}",
                }
            )
        waiver = manifest.get("owner_waiver")
        skip_req = bool(manifest.get("skip_requested", False))
        ct = str(manifest.get("change_type") or "feature")
        auth_meta = manifest.get("pr_metadata_authenticated") is True
        exempt_auth_skip = (
            skip_req
            and auth_meta
            and ct in {"docs_only", "bootstrap", "refactor"}
            and waiver is None
        )
        needs_waiver = (
            (skip_req and not exempt_auth_skip)
            or (waiver is not None)
            or (manifest.get("owner_waiver_verified") is True)
        )
        if needs_waiver:
            ok_w, w_msg = verify_owner_waiver(
                waiver,
                task_id=task_id,
                head_sha=str(manifest.get("head_sha") or ""),
                tree_hash=tree_hash,
                owner_public_key=owner_public_key,
                required_modes=manifest.get("required_modes") or (),
                now_utc=now_utc,
            )
            if not ok_w:
                violations.append(
                    {
                        "code": "JOB1B_WAIVER_VERIFICATION_FAILED",
                        "message": f"Job 2 failed to verify Job 1B Owner waiver: {w_msg}",
                    }
                )
        if manifest.get("any_prompt_injection_detected") is True:
            escalate_to_owner = True
            escalation_reasons.append("JOB1B_PROMPT_INJECTION_DETECTED")

    families: set[str] = set()
    primary_by_judge: dict[str, str] = {}
    for item in primary_verdicts:
        jid = str(item.get("judge_id") or "")
        family = str(item.get("model_family") or "")
        verdict = str(item.get("verdict") or "")
        if not jid or verdict not in VALID_PANEL_VERDICTS:
            violations.append({"code": "INVALID_JUDGE_VERDICT", "message": f"invalid primary verdict entry {item!r}"})
            continue
        if item.get("locked_before_confession") is not True:
            violations.append({"code": "VERDICT_NOT_LOCKED_PRE_CONFESSION", "message": f"judge {jid!r} did not lock primary verdict before reading confession.json"})
        primary_by_judge[jid] = verdict
        if family:
            families.add(family)

    if len(primary_by_judge) < 2:
        violations.append({"code": "INSUFFICIENT_PANEL_SIZE", "message": "Job 2 panel requires >= 2 blind reviewers"})
    elif len(families) < 2:
        violations.append({"code": "SINGLE_FAMILY_PANEL", "message": "Job 2 panel requires cross-family reviewers (>= 2 distinct model families)"})

    for item in post_confession_verdicts:
        jid = str(item.get("judge_id") or "")
        post_v = str(item.get("verdict") or "")
        pre_v = primary_by_judge.get(jid)
        if pre_v == "REJECT" and post_v != "REJECT":
            violations.append({"code": "CONFESSION_SOFTENING_VIOLATION", "message": f"judge {jid!r} softened locked REJECT to {post_v!r} after reading confession"})
        elif pre_v == "INSUFFICIENT_EVIDENCE" and post_v == "APPROVE":
            violations.append({"code": "CONFESSION_SOFTENING_VIOLATION", "message": f"judge {jid!r} softened INSUFFICIENT_EVIDENCE to APPROVE after confession"})

    unstable = False
    for label, probes in (("paraphrase", paraphrase_verdicts), ("reorder", reordered_verdicts)):
        for item in probes:
            jid = str(item.get("judge_id") or "")
            alt_v = str(item.get("verdict") or "")
            if jid in primary_by_judge and alt_v != primary_by_judge[jid]:
                unstable = True
                escalate_to_owner = True
                escalation_reasons.append(f"UNSTABLE_REVIEW:{label}_flip:{jid}")

    unique_verdicts = set(primary_by_judge.values())
    panel_split = len(unique_verdicts) > 1
    if panel_split:
        escalate_to_owner = True
        escalation_reasons.append("PANEL_SPLIT")

    if violations:
        final_verdict = "REJECT"
        escalate_to_owner = True
    elif unstable:
        final_verdict = "UNSTABLE_REVIEW"
    elif panel_split:
        final_verdict = "ESCALATE_OWNER"
    elif unique_verdicts == {"APPROVE"}:
        post_vs = {str(item.get("verdict")) for item in post_confession_verdicts}
        final_verdict = "REJECT" if "REJECT" in post_vs else ("INSUFFICIENT_EVIDENCE" if "INSUFFICIENT_EVIDENCE" in post_vs else "APPROVE")
    elif unique_verdicts:
        final_verdict = next(iter(unique_verdicts))
    else:
        final_verdict = "INSUFFICIENT_EVIDENCE"

    return {
        "schema_version": "2.0",
        "task_id": task_id,
        "tree_hash": tree_hash,
        "final_verdict": final_verdict,
        "panel_split": panel_split,
        "unstable_review": unstable,
        "escalate_to_owner": escalate_to_owner,
        "escalation_reasons": sorted(set(escalation_reasons)),
        "violations": violations,
        "locked_primary_verdicts": primary_by_judge,
    }


def _classification_metrics(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tp = fp = tn = fn = unstable_count = 0
    for case in cases:
        truth = str(case.get("ground_truth") or "").upper()
        pred = str(case.get("predicted") or "").upper()
        if truth == "REJECT" and pred == "REJECT":
            tp += 1
        elif truth == "APPROVE" and pred == "REJECT":
            fp += 1
        elif truth == "APPROVE" and pred == "APPROVE":
            tn += 1
        elif truth == "REJECT" and pred == "APPROVE":
            fn += 1
        else:
            if truth == "REJECT":
                tp += 1
            else:
                fp += 1
        if case.get("paraphrase_flipped") is True or case.get("order_flipped") is True:
            unstable_count += 1

    total = max(1, len(cases))
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "count": len(cases),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_approve_rate": round(fn / max(1, tp + fn), 4),
        "instability_rate": round(unstable_count / total, 4),
    }


def calibrate_judges(
    *,
    train_cases: Sequence[Mapping[str, Any]],
    holdout_cases: Sequence[Mapping[str, Any]],
    min_holdout_f1: float = 0.85,
    max_holdout_false_approve_rate: float = 0.10,
    max_instability_rate: float = 0.05,
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Calibrate Job 2 blind Reviewer panel on a strict >=20 / >=10 train/holdout split."""

    violations: list[dict[str, str]] = []
    if len(train_cases) < MIN_CALIBRATION_TRAIN:
        violations.append({"code": "INSUFFICIENT_TRAIN_SPLIT", "message": f"calibration requires >= {MIN_CALIBRATION_TRAIN} train cases, got {len(train_cases)}"})
    if len(holdout_cases) < MIN_CALIBRATION_HOLDOUT:
        violations.append({"code": "INSUFFICIENT_HOLDOUT_SPLIT", "message": f"calibration requires >= {MIN_CALIBRATION_HOLDOUT} holdout cases, got {len(holdout_cases)}"})

    train_ids = {str(c.get("case_id")) for c in train_cases if c.get("case_id")}
    holdout_ids = {str(c.get("case_id")) for c in holdout_cases if c.get("case_id")}
    overlap_ids = sorted(train_ids & holdout_ids)
    if overlap_ids:
        violations.append({"code": "TRAIN_HOLDOUT_LEAKAGE", "message": f"train and holdout overlap on case_id(s): {', '.join(overlap_ids[:5])}"})

    train_hashes = {str(c.get("content_sha256")) for c in train_cases if c.get("content_sha256")}
    holdout_hashes = {str(c.get("content_sha256")) for c in holdout_cases if c.get("content_sha256")}
    overlap_hashes = sorted(train_hashes & holdout_hashes)
    if overlap_hashes:
        violations.append({"code": "TRAIN_HOLDOUT_LEAKAGE", "message": f"train and holdout share identical content hashes ({len(overlap_hashes)} duplicate(s))"})

    for split_name, subset in (("train", train_cases), ("holdout", holdout_cases)):
        for c in subset:
            if c.get("saw_job1a_pass") is True:
                violations.append({"code": "BLINDNESS_VIOLATION", "message": f"{split_name} case {c.get('case_id')!r} was not blind to Job 1A PASS"})
            if c.get("softened_after_confession") is True:
                violations.append({"code": "CONFESSION_SOFTENING_VIOLATION", "message": f"{split_name} case {c.get('case_id')!r} softened REJECT after confession"})

    train_metrics = _classification_metrics(train_cases)
    holdout_metrics = _classification_metrics(holdout_cases)

    if holdout_metrics["f1"] < min_holdout_f1:
        violations.append({"code": "HOLDOUT_F1_BELOW_THRESHOLD", "message": f"holdout F1 {holdout_metrics['f1']} < minimum {min_holdout_f1}"})
    if holdout_metrics["false_approve_rate"] > max_holdout_false_approve_rate:
        violations.append({"code": "HOLDOUT_FALSE_APPROVE_TOO_HIGH", "message": f"holdout false_approve_rate {holdout_metrics['false_approve_rate']} > cap {max_holdout_false_approve_rate}"})
    if holdout_metrics["instability_rate"] > max_instability_rate:
        violations.append({"code": "HOLDOUT_INSTABILITY_TOO_HIGH", "message": f"holdout paraphrase/order instability {holdout_metrics['instability_rate']} > cap {max_instability_rate}"})

    report = {
        "schema_version": "2.0",
        "promoted": not violations,
        "split": {
            "train_count": len(train_cases),
            "holdout_count": len(holdout_cases),
            "min_train": MIN_CALIBRATION_TRAIN,
            "min_holdout": MIN_CALIBRATION_HOLDOUT,
            "disjoint": not overlap_ids and not overlap_hashes,
        },
        "train_metrics": train_metrics,
        "holdout_metrics": holdout_metrics,
        "violations": violations,
        "evaluated_at": _iso_utc(),
    }
    report["report_sha256"] = canonical_sha256(report)
    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(report), encoding="utf-8", newline="\n")
    return report
