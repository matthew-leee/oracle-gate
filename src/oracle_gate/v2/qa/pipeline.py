"""Single Unified Lean Oracle QA Pipeline (V0 -> V1 -> V2 -> V3 -> V4 -> V6).

Used identically by BOTH ``oracle-gate qa-check`` CLI (``QAInputMode.FULL_EXAMINER_REVIEW``)
and ``run_v2_wire_qa_check`` selftest (``QAInputMode.CONTRACT_ONLY_WIRE`` when only
``contract.yaml`` is mounted, or ``FULL_EXAMINER_REVIEW`` when ``review.yaml`` is supplied).
"""

from __future__ import annotations

import pathlib
import shutil
from typing import Any, Mapping, Sequence

from ...v2_schemas import RUNG_RANK
from ...yaml_io import dump_json
from ..substrate.env_policy import EStrictError, portable_mkdtemp
from ..substrate.preflight import _collect_conftest_hashes
from ..substrate.sandbox import _checkout_git_commit
from .common import QAInputMode, _build_qa_report, _changed_lines_by_file, _is_python_script
from .v0_v1_v2 import run_v0_trivial_sweep, run_v1_static_and_red_on_base, run_v2_green_on_reference
from .v3_mutants import run_v3_mutant_harness
from .v4_side_effects import run_v4_side_effect_probes
from .v6_verifier_mutation import run_v6_verifier_mutation


def run_qa_check(
    *,
    task_id: str,
    verify_script: str | pathlib.Path,
    review: Mapping[str, Any],
    base_dir: str | pathlib.Path,
    reference_dir: str | pathlib.Path,
    review_skeleton: Mapping[str, Any] | None = None,
    runner_profile: str = "hosted_cpu",
    achieved_rung_override: str | None = None,
    explicit_mutant_dirs: Sequence[str | pathlib.Path] = (),
    max_auto_mutants: int = 6,
    changed_lines_map: Mapping[str, set[int]] | None = None,
    input_mode: QAInputMode | None = None,
    require_explicit_ac_trace: bool | None = None,
    require_review_contrastive_pairs: bool | None = None,
    contract_only_wire_mode: bool = False,
    fail_fast: bool = False,
    extra_path_entries: Sequence[str] = (),
    container_image: str | None = None,
    container_runtime: str = "docker",
    require_container: bool = False,
    require_structured_results: bool = False,
    timeout_seconds: int = 60,
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Single unified Lean Oracle QA Pack (V0, V1, V2, V3/V4, V6) stage machine."""

    effective_container_image = container_image
    if effective_container_image is None and isinstance(review, Mapping):
        raw_img = review.get("e_strict_container_image")
        if isinstance(raw_img, str) and raw_img.strip():
            effective_container_image = raw_img.strip()
    if require_container and not effective_container_image:
        raise EStrictError(
            "CONTAINER_REQUIRED",
            "require_container=True refuses uncontainerized host subprocess execution; "
            "supply --container-image or set e_strict_container_image in review.yaml",
        )

    effective_mode = input_mode or (
        QAInputMode.CONTRACT_ONLY_WIRE if contract_only_wire_mode else QAInputMode.FULL_EXAMINER_REVIEW
    )
    eff_ac_trace = (
        require_explicit_ac_trace
        if require_explicit_ac_trace is not None
        else (effective_mode == QAInputMode.FULL_EXAMINER_REVIEW)
    )
    eff_contrastive = (
        require_review_contrastive_pairs
        if require_review_contrastive_pairs is not None
        else (effective_mode == QAInputMode.FULL_EXAMINER_REVIEW)
    )

    vpath = pathlib.Path(verify_script)
    bdir = pathlib.Path(base_dir)
    rdir = pathlib.Path(reference_dir)

    all_issues: list[dict[str, Any]] = []
    stages: dict[str, Any] = {}

    def _finish() -> dict[str, Any]:
        report = _build_qa_report(
            task_id=task_id,
            stages=stages,
            issues=all_issues,
            input_mode=effective_mode,
        )
        if out_path is not None:
            target = pathlib.Path(out_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(dump_json(report), encoding="utf-8", newline="\n")
        return report

    # V0 — Trivial Sweep
    v0_issues = run_v0_trivial_sweep(
        verify_script_path=vpath,
        review=review,
        review_skeleton=review_skeleton,
        require_explicit_ac_trace=eff_ac_trace,
        input_mode=effective_mode,
    )
    all_issues.extend(v0_issues)
    stages["V0"] = {"passed": not v0_issues, "issues": v0_issues}

    ac_checks = review.get("ac_checks") if isinstance(review, Mapping) else []
    ac_ids = [str(e["ac_id"]) for e in (ac_checks or []) if isinstance(e, Mapping) and e.get("ac_id")]
    declared_rungs = [
        str(e.get("declared_rung"))
        for e in (ac_checks or [])
        if isinstance(e, Mapping) and str(e.get("declared_rung")) in RUNG_RANK
    ]
    top_declared_rung = max(declared_rungs, key=lambda r: RUNG_RANK[r]) if declared_rungs else "cpu_software_gl"

    if (fail_fast and v0_issues) or not vpath.is_file() or any(
        i["code"] in {"VERIFY_SCRIPT_MISSING", "VERIFY_SYNTAX_ERROR"} for i in v0_issues
    ):
        return _finish()

    base_conftest_hashes = _collect_conftest_hashes(bdir)

    # V1 — Anti-tautology + contrastive lint + Red-on-Base
    v1_issues, v1_result = run_v1_static_and_red_on_base(
        task_id=task_id,
        verify_script_path=vpath,
        review=review,
        base_dir=bdir,
        declared_rung=top_declared_rung,
        runner_profile=runner_profile,
        achieved_rung_override=achieved_rung_override,
        expected_conftest_hashes=base_conftest_hashes,
        require_review_contrastive_pairs=eff_contrastive,
        extra_path_entries=extra_path_entries,
        container_image=effective_container_image,
        container_runtime=container_runtime,
        require_container=require_container,
        require_structured_results=require_structured_results,
        timeout_seconds=timeout_seconds,
    )
    all_issues.extend(v1_issues)
    stages["V1"] = {"passed": not v1_issues, "issues": v1_issues, "base_result": v1_result}
    if fail_fast and v1_issues:
        return _finish()

    # V2 — Green-on-Reference
    v2_issues, v2_result = run_v2_green_on_reference(
        task_id=task_id,
        verify_script_path=vpath,
        reference_dir=rdir,
        declared_rung=top_declared_rung,
        runner_profile=runner_profile,
        expected_ac_ids=ac_ids,
        achieved_rung_override=achieved_rung_override,
        expected_conftest_hashes=base_conftest_hashes,
        extra_path_entries=extra_path_entries,
        container_image=effective_container_image,
        container_runtime=container_runtime,
        require_container=require_container,
        require_structured_results=require_structured_results,
        timeout_seconds=timeout_seconds,
    )
    all_issues.extend(v2_issues)
    stages["V2"] = {"passed": not v2_issues, "issues": v2_issues, "reference_result": v2_result}
    if fail_fast and v2_issues:
        return _finish()

    # V3 — Mutant Harness
    v3_issues, v3_summary = run_v3_mutant_harness(
        task_id=task_id,
        verify_script_path=vpath,
        base_dir=bdir,
        reference_dir=rdir,
        declared_rung=top_declared_rung,
        runner_profile=runner_profile,
        expected_ac_ids=ac_ids,
        explicit_mutant_dirs=[pathlib.Path(p) for p in explicit_mutant_dirs],
        max_auto_mutants=max_auto_mutants,
        achieved_rung_override=achieved_rung_override,
        expected_conftest_hashes=base_conftest_hashes,
        changed_lines_map=changed_lines_map,
        extra_path_entries=extra_path_entries,
        container_image=effective_container_image,
        container_runtime=container_runtime,
        require_container=require_container,
        require_structured_results=require_structured_results,
        timeout_seconds=timeout_seconds,
    )
    all_issues.extend(v3_issues)
    stages["V3"] = {"passed": not v3_issues, "issues": v3_issues, **v3_summary}
    if fail_fast and v3_issues:
        return _finish()

    # V4 — Side-Effect Probes (routed through substrate/sandbox.py)
    v4_issues, v4_summary = run_v4_side_effect_probes(
        verify_script_path=vpath,
        reference_dir=rdir,
        review=review,
        base_dir=bdir,
        expected_conftest_hashes=base_conftest_hashes,
        extra_path_entries=extra_path_entries,
        container_image=effective_container_image,
        container_runtime=container_runtime,
        timeout_seconds=timeout_seconds,
    )
    all_issues.extend(v4_issues)
    stages["V4"] = {"passed": not v4_issues, "issues": v4_issues, **v4_summary}
    if fail_fast and v4_issues:
        return _finish()

    # V6 — Verifier Mutation
    v6_issues, v6_summary = run_v6_verifier_mutation(
        task_id=task_id,
        verify_script_path=vpath,
        reference_dir=rdir,
        declared_rung=top_declared_rung,
        runner_profile=runner_profile,
        expected_ac_ids=ac_ids,
        achieved_rung_override=achieved_rung_override,
        expected_conftest_hashes=base_conftest_hashes,
        extra_path_entries=extra_path_entries,
        container_image=effective_container_image,
        container_runtime=container_runtime,
        require_container=require_container,
        require_structured_results=require_structured_results,
        timeout_seconds=timeout_seconds,
    )
    all_issues.extend(v6_issues)
    stages["V6"] = {"passed": not v6_issues, "issues": v6_issues, **v6_summary}

    return _finish()


def _extract_contract_acs(contract: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(contract, Mapping):
        return [{"ac_id": "AC-1", "ac_kind": "change", "declared_rung": "cpu_software_gl"}]
    raw_acs: Any = None
    pub = contract.get("public_packet")
    if isinstance(pub, Mapping) and isinstance(pub.get("acceptance_criteria"), list):
        raw_acs = pub["acceptance_criteria"]
    elif isinstance(contract.get("acceptance_criteria"), list):
        raw_acs = contract["acceptance_criteria"]
    elif isinstance(contract.get("ac_checks"), list):
        raw_acs = contract["ac_checks"]

    default_rung = str(contract.get("declared_rung") or "cpu_software_gl")
    if default_rung not in RUNG_RANK:
        default_rung = "cpu_software_gl"
    default_kind = (
        "preserve" if str(contract.get("change_type") or "feature") in {"refactor", "docs_only"} else "change"
    )

    out: list[dict[str, Any]] = []
    if isinstance(raw_acs, list):
        for idx, item in enumerate(raw_acs, start=1):
            if isinstance(item, Mapping):
                ac_id = str(item.get("id") or item.get("ac_id") or f"AC-{idx}")
                ac_kind = str(item.get("ac_kind") or item.get("kind") or default_kind)
                rung = str(item.get("declared_rung") or default_rung)
                if rung not in RUNG_RANK:
                    rung = default_rung
                out.append({"ac_id": ac_id, "ac_kind": ac_kind, "declared_rung": rung})
            elif isinstance(item, str) and item.strip():
                out.append({"ac_id": f"AC-{idx}", "ac_kind": default_kind, "declared_rung": default_rung})
    return out or [{"ac_id": "AC-1", "ac_kind": default_kind, "declared_rung": default_rung}]


def _prepare_wire_qa_inputs(
    contract: Mapping[str, Any] | None,
    review: Mapping[str, Any] | None,
    review_skeleton: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], Mapping[str, Any] | None, QAInputMode]:
    """Prepare QA inputs WITHOUT fabricating fake skeletons or dummy contrastive arrays."""

    acs = _extract_contract_acs(contract)
    change_type = str((contract or {}).get("change_type") or (review or {}).get("change_type") or "feature")

    if isinstance(review, Mapping):
        merged_review = dict(review)
        merged_review.setdefault("change_type", change_type)
        return merged_review, review_skeleton, QAInputMode.FULL_EXAMINER_REVIEW

    contract_review: dict[str, Any] = {
        "task_id": str((contract or {}).get("task_id") or "QA-TASK"),
        "change_type": change_type,
        "ac_checks": [
            {"ac_id": a["ac_id"], "ac_kind": a["ac_kind"], "declared_rung": a["declared_rung"]}
            for a in acs
        ],
    }
    if isinstance(contract, Mapping) and isinstance(contract.get("side_effect_probes"), list):
        contract_review["side_effect_probes"] = list(contract["side_effect_probes"])
    return contract_review, review_skeleton, QAInputMode.CONTRACT_ONLY_WIRE


def run_v2_wire_qa_check(
    *,
    verify_script: str | pathlib.Path,
    repo_dir: str | pathlib.Path,
    base_sha: str,
    reference_sha: str,
    contract: Mapping[str, Any] | None = None,
    review: Mapping[str, Any] | None = None,
    review_skeleton: Mapping[str, Any] | None = None,
    timeout_seconds: int = 60,
) -> dict[str, Any]:
    """Run unified ``run_qa_check`` against a git repo pair."""

    vpath = pathlib.Path(verify_script)
    task_id = str((contract or {}).get("task_id") or (review or {}).get("task_id") or "QA-TASK")
    effective_review, effective_skeleton, input_mode = _prepare_wire_qa_inputs(
        contract, review, review_skeleton
    )

    if not vpath.is_file():
        return {"verdict": "RED", "rejected_at_stage": "V0", "reason_code": "VERIFY_SCRIPT_MISSING"}

    script_text = vpath.read_text(encoding="utf-8")
    is_python_script = _is_python_script(vpath, script_text)

    tmp_root = portable_mkdtemp(prefix="oracle-wire-qa-")
    try:
        src_repo = pathlib.Path(repo_dir).resolve()
        base_dir = tmp_root / "base"
        ref_dir = tmp_root / "ref"
        _checkout_git_commit(src_repo, base_sha, base_dir)
        _checkout_git_commit(src_repo, reference_sha, ref_dir)

        ext_verify = tmp_root / ("verify.py" if is_python_script else "verify.sh")
        shutil.copy2(vpath, ext_verify)
        changed_lines_map = _changed_lines_by_file(src_repo, base_sha, reference_sha)

        report = run_qa_check(
            task_id=task_id,
            verify_script=ext_verify,
            review=effective_review,
            review_skeleton=effective_skeleton,
            base_dir=base_dir,
            reference_dir=ref_dir,
            changed_lines_map=changed_lines_map,
            input_mode=input_mode,
            fail_fast=True,
            timeout_seconds=timeout_seconds,
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    for stage_name in ("V0", "V1", "V2", "V3", "V4", "V6"):
        stage_info = (report.get("stages") or {}).get(stage_name)
        if isinstance(stage_info, Mapping) and stage_info.get("issues"):
            return {
                "verdict": "RED",
                "rejected_at_stage": stage_name,
                "reason_code": str(stage_info["issues"][0].get("code") or "QA_FAILED"),
            }

    if not report.get("passed"):
        return {"verdict": "RED", "rejected_at_stage": "V0", "reason_code": "QA_FAILED"}
    return {"verdict": "GREEN", "rejected_at_stage": None, "reason_code": None}
