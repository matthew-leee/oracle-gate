"""Job 3 — 5-Second Deterministic Tree-Hash Notary (REQ-08, zero green badge)."""

from __future__ import annotations

import hashlib
import hmac
import pathlib
import re
import subprocess
from typing import Any, Mapping

from ...locked_paths import SAFE_GIT_FLAGS
from ...v2_schemas import validate_v2_schema
from ...yaml_io import canonical_json, dump_json
from ..trust import verify_owner_waiver
from .rag import _iso_utc


def _resolve_git_tree_hash(repo_dir: str | pathlib.Path, head_sha: str) -> str:
    proc = subprocess.run(
        ["git", *SAFE_GIT_FLAGS, "-C", str(repo_dir), "rev-parse", f"{head_sha}^{{tree}}"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git rev-parse {head_sha}^{{tree}} failed: {proc.stderr.strip()}")
    tree = proc.stdout.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", tree):
        raise RuntimeError(f"invalid git tree hash {tree!r}")
    return tree


def notarize_tree_hash(
    *,
    task_id: str,
    head_sha: str,
    notary_secret_key: str | bytes,
    artifacts: Mapping[str, Mapping[str, Any]],
    repo_dir: str | pathlib.Path | None = None,
    expected_tree_hash: str | None = None,
    owner_public_key: str | bytes | None = None,
    now_utc: str | None = None,
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Job 3 deterministic tree-hash & Owner-waiver notary (emits signed attestation only; zero green badge)."""

    if repo_dir is not None:
        tree_hash = _resolve_git_tree_hash(repo_dir, head_sha)
    elif expected_tree_hash and re.fullmatch(r"[0-9a-f]{40}", expected_tree_hash):
        tree_hash = expected_tree_hash
    else:
        raise ValueError("notarize_tree_hash requires either repo_dir or a valid 40-hex expected_tree_hash")

    checked: list[str] = []
    mismatches: list[str] = []
    if not artifacts:
        mismatches.append("no artifacts supplied for tree-hash notarization")

    for name, payload in sorted(artifacts.items()):
        checked.append(name)
        art_tree = payload.get("tree_hash")
        if art_tree != tree_hash:
            mismatches.append(f"{name}: tree_hash {art_tree!r} != exact git tree {tree_hash!r}")
        art_head = payload.get("head_sha")
        if art_head is not None and art_head != head_sha:
            mismatches.append(f"{name}: head_sha {art_head!r} != expected {head_sha!r}")

        is_job1b = (
            payload.get("job") == "Job_1B_Live_UAT"
            or "skip_requested" in payload
            or "owner_waiver" in payload
        )
        if is_job1b:
            waiver = payload.get("owner_waiver")
            skip_req = bool(payload.get("skip_requested", False))
            ct = str(payload.get("change_type") or "feature")
            auth_meta = payload.get("pr_metadata_authenticated") is True
            exempt_auth_skip = (
                skip_req
                and auth_meta
                and ct in {"docs_only", "bootstrap", "refactor"}
                and waiver is None
            )
            needs_waiver = (
                (skip_req and not exempt_auth_skip)
                or (waiver is not None)
                or (payload.get("owner_waiver_verified") is True)
            )
            if needs_waiver:
                ok_w, w_msg = verify_owner_waiver(
                    waiver,
                    task_id=task_id,
                    head_sha=head_sha,
                    tree_hash=tree_hash,
                    owner_public_key=owner_public_key,
                    required_modes=payload.get("required_modes") or (),
                    now_utc=now_utc,
                )
                if not ok_w:
                    mismatches.append(f"{name}: Job 1B Owner waiver verification failed: {w_msg}")

    unsigned = {
        "schema_version": "2.0",
        "task_id": task_id,
        "head_sha": head_sha,
        "tree_hash": tree_hash,
        "green_badge": False,
        "valid": not mismatches,
        "checked_artifacts": checked,
        "mismatches": mismatches,
        "attested_at": _iso_utc(),
    }
    key = notary_secret_key.encode("utf-8") if isinstance(notary_secret_key, str) else notary_secret_key
    sig = hmac.new(key, canonical_json(unsigned).encode("utf-8"), hashlib.sha256).hexdigest()
    attestation = {**unsigned, "notary_sig": f"hmac-sha256:{sig}"}

    schema_res = validate_v2_schema("notary-attestation", attestation)
    if not schema_res["valid"]:
        raise ValueError(
            "invalid notary attestation: " + "; ".join(e["message"] for e in schema_res["errors"])
        )

    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(attestation), encoding="utf-8", newline="\n")
    return attestation
