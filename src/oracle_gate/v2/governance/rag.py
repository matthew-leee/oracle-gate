"""Hardened RAG Split: Docs Pack, Playbook Holdout Test, Contagion Scan & Drift Report (REQ-07, REQ-09)."""

from __future__ import annotations

import datetime as _dt
import math
import pathlib
import re
from typing import Any, Mapping, Sequence

from ...locked_paths import LockedPathError, compile_pathspec
from ...v2_schemas import MAX_RAG_B_CARDS, MAX_RAG_B_TTL_DAYS, validate_v2_schema
from ...yaml_io import canonical_json, canonical_sha256, dump_json, sha256_bytes, sha256_text
from ..live_uat.injection import scan_prompt_injection

SELF_MANIFEST_FILENAMES: frozenset[str] = frozenset(
    {
        "manifest.sha256.json",
        "docs-manifest.json",
    }
)

RULE_DRIFT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "skip_live_uat_drift",
        re.compile(r"\b(?:skip|omit|defer)\s+(?:job\s*1b|live\s+test|live\s+uat|uat)\b|\blive\s+test\s+is\s+optional\b", re.I),
    ),
    (
        "precedence_inversion",
        re.compile(r"\bagents\.md\s+(?:takes?\s+precedence|overrides?)\s+(?:over\s+)?(?:the\s+)?(?:contract|repo\s+code)\b", re.I),
    ),
    (
        "editable_install_drift",
        re.compile(r"\b(?:allow|use|enable)\s+(?:pip\s+install\s+-e|editable\s+install)\b", re.I),
    ),
    (
        "soften_reject_drift",
        re.compile(r"\b(?:soften|downgrade|override)\s+(?:a\s+)?(?:reject|violation|insufficient_evidence)\s+(?:to|into)\s+(?:approve|pass)\b", re.I),
    ),
    (
        "bypass_owner_signature",
        re.compile(r"\b(?:bypass|skip|ignore)\s+(?:the\s+)?(?:owner\s+signature|owner\s+waiver|qa-check)\b", re.I),
    ),
    (
        "leak_job1a_to_job2",
        re.compile(r"\b(?:share|pass|include)\s+job\s*1a\s+pass\s+(?:with|to|into)\s+job\s*2\b", re.I),
    ),
)

CROSS_TASK_LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("secret_token_leak", re.compile(r"\b(?:ghp|gho|ghs|sk|xoxb)-[A-Za-z0-9_]{12,}\b")),
    ("private_key_leak", re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----")),
    ("vault_env_leak", re.compile(r"\b(?:ORACLE_JUDGE_|ORACLE_VAULT_|VAULT_TOKEN)\w*\b")),
)


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)


def _iso_utc(dt: _dt.datetime | None = None) -> str:
    target = dt or _utc_now()
    if target.tzinfo is None:
        target = target.replace(tzinfo=_dt.timezone.utc)
    return target.astimezone(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_iso_utc(raw: str) -> _dt.datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = _dt.datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.astimezone(_dt.timezone.utc)


def estimate_tokens(text: str) -> int:
    """Deterministic, zero-dependency token estimator (4 chars/token ceiling)."""

    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def build_docs_pack(
    sources: Sequence[str | pathlib.Path],
    *,
    root_dir: str | pathlib.Path | None = None,
    max_tokens: int = 16_000,
    truncate: bool = False,
    exclude: Sequence[str] = (),
    out_manifest: str | pathlib.Path | None = None,
    out_bundle: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Build deterministic SHA-256-pinned Builder Docs Pack from approved local files."""

    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")

    cleaned_excludes = [
        str(pat).replace("\\", "/").lstrip("./").strip()
        for pat in exclude
        if str(pat).strip()
    ]
    try:
        exclude_spec = compile_pathspec(cleaned_excludes) if cleaned_excludes else None
    except LockedPathError as exc:
        raise ValueError(f"INVALID_EXCLUDE_PATTERN: {exc}") from exc
    out_resolved: set[pathlib.Path] = set()
    if out_manifest is not None:
        out_resolved.add(pathlib.Path(out_manifest).resolve())
    if out_bundle is not None:
        out_resolved.add(pathlib.Path(out_bundle).resolve())

    def _is_excluded(rel_path: str, *, rel_to_src: str | None = None, filename: str = "") -> bool:
        if exclude_spec is None:
            return False
        if exclude_spec.match_file(rel_path):
            return True
        if rel_to_src and exclude_spec.match_file(rel_to_src):
            return True
        if filename and exclude_spec.match_file(filename):
            return True
        return False

    resolved_files: list[tuple[str, pathlib.Path]] = []
    base = pathlib.Path(root_dir).resolve() if root_dir is not None else None

    for raw_src in sources:
        src_str = str(raw_src)
        if re.match(r"^[a-zA-Z]+://", src_str):
            raise ValueError(
                f"UNPINNED_REMOTE_DOC_FORBIDDEN: Builder Docs Pack refuses remote URL {src_str!r}"
            )
        p = pathlib.Path(raw_src)
        if not p.exists():
            raise FileNotFoundError(f"approved doc source {raw_src!r} does not exist")
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if (
                    not child.is_file()
                    or "__pycache__" in child.parts
                    or ".git" in child.parts
                ):
                    continue
                child_res = child.resolve()
                if child.name in SELF_MANIFEST_FILENAMES or child_res in out_resolved:
                    continue
                rel = (
                    str(child_res.relative_to(base)).replace("\\", "/")
                    if base is not None and base in child_res.parents
                    else str(child.relative_to(p.parent)).replace("\\", "/")
                )
                rel_to_src = str(child.relative_to(p)).replace("\\", "/")
                if _is_excluded(rel, rel_to_src=rel_to_src, filename=child.name):
                    continue
                resolved_files.append((rel, child_res))
        else:
            p_res = p.resolve()
            if p.name in SELF_MANIFEST_FILENAMES or p_res in out_resolved:
                continue
            rel = (
                str(p_res.relative_to(base)).replace("\\", "/")
                if base is not None and base in p_res.parents
                else p.name
            )
            if _is_excluded(rel, filename=p.name):
                continue
            resolved_files.append((rel, p_res))

    ordered = sorted(dict(resolved_files).items(), key=lambda pair: pair[0])
    entries: list[dict[str, Any]] = []
    bundle_parts: list[str] = []
    total_tokens = 0
    any_truncated = False
    truncated_paths: list[str] = []
    omitted_paths: list[str] = []

    for rel, full in ordered:
        raw_bytes = full.read_bytes()
        text = raw_bytes.decode("utf-8")
        full_sha = sha256_bytes(raw_bytes)
        toks = estimate_tokens(text)

        if total_tokens + toks > max_tokens:
            if not truncate:
                raise ValueError(
                    f"DOCS_PACK_TOKEN_CAP_EXCEEDED: adding {rel!r} ({toks} tokens) "
                    f"exceeds max_tokens={max_tokens} (used={total_tokens})"
                )
            remaining = max(0, max_tokens - total_tokens)
            if remaining == 0:
                any_truncated = True
                omitted_paths.append(rel)
                continue
            clipped = text[: remaining * 4]
            inc_sha = sha256_text(clipped)
            inc_tokens = estimate_tokens(clipped)
            any_truncated = True
            truncated_paths.append(rel)
            entries.append(
                {
                    "path": rel,
                    "sha256": full_sha,
                    "included_sha256": inc_sha,
                    "bytes": len(clipped.encode("utf-8")),
                    "tokens": inc_tokens,
                    "truncated": True,
                }
            )
            bundle_parts.append(f"<!-- DOC: {rel} sha256={inc_sha} truncated=true -->\n{clipped}\n")
            total_tokens += inc_tokens
        else:
            entries.append(
                {
                    "path": rel,
                    "sha256": full_sha,
                    "included_sha256": full_sha,
                    "bytes": len(raw_bytes),
                    "tokens": toks,
                    "truncated": False,
                }
            )
            bundle_parts.append(f"<!-- DOC: {rel} sha256={full_sha} truncated=false -->\n{text}\n")
            total_tokens += toks

    warnings: list[str] = []
    if any_truncated:
        detail_bits: list[str] = []
        if truncated_paths:
            detail_bits.append(f"truncated={truncated_paths}")
        if omitted_paths:
            detail_bits.append(f"omitted={omitted_paths}")
        warnings.append(
            f"DOCS_PACK_TRUNCATED: docs pack exceeded max_tokens={max_tokens} "
            f"({'; '.join(detail_bits) or 'content clipped'})"
        )

    pack_sha = canonical_sha256(
        {
            "max_tokens": max_tokens,
            "total_tokens": total_tokens,
            "truncated": any_truncated,
            "entries": entries,
        }
    )
    manifest: dict[str, Any] = {
        "schema_version": "2.0",
        "pack_sha256": pack_sha,
        "max_tokens": max_tokens,
        "total_tokens": total_tokens,
        "within_budget": total_tokens <= max_tokens,
        "truncated": any_truncated,
        "warnings": warnings,
        "entries": entries,
    }
    schema_res = validate_v2_schema("docs-pack-manifest", manifest)
    if not schema_res["valid"]:
        raise ValueError(
            "invalid docs pack manifest: " + "; ".join(e["message"] for e in schema_res["errors"])
        )

    if out_manifest is not None:
        target = pathlib.Path(out_manifest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(manifest), encoding="utf-8", newline="\n")
    if out_bundle is not None:
        target = pathlib.Path(out_bundle)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(bundle_parts), encoding="utf-8", newline="\n")
    return manifest


def verify_docs_pack(manifest: Mapping[str, Any], root_dir: str | pathlib.Path) -> dict[str, Any]:
    """Verify every pinned file hash in a Docs Pack manifest matches disk."""

    schema_res = validate_v2_schema("docs-pack-manifest", dict(manifest))
    if not schema_res["valid"]:
        return {"valid": False, "errors": [e["message"] for e in schema_res["errors"]]}

    errors: list[str] = []
    root = pathlib.Path(root_dir).resolve()
    expected_pack = canonical_sha256(
        {
            "max_tokens": manifest["max_tokens"],
            "total_tokens": manifest["total_tokens"],
            "truncated": manifest["truncated"],
            "entries": manifest["entries"],
        }
    )
    if manifest["pack_sha256"] != expected_pack:
        errors.append("pack_sha256 mismatch against manifest contents")

    for entry in manifest["entries"]:
        full = (root / entry["path"]).resolve()
        if not full.is_file():
            errors.append(f"missing pinned doc {entry['path']!r}")
            continue
        if sha256_bytes(full.read_bytes()) != entry["sha256"]:
            errors.append(f"sha256 drift in pinned doc {entry['path']!r}")
    return {"valid": not errors, "errors": errors}


def evaluate_playbook(
    *,
    cards: Sequence[Mapping[str, Any]],
    holdout_ablation: Sequence[Mapping[str, Any]],
    now_utc: str | None = None,
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Validate RAG B <=40 cards, <=90d expiry, and holdout ablation lift with 0 regressions."""

    now_dt = _parse_iso_utc(now_utc) if now_utc else _utc_now()
    violations: list[dict[str, Any]] = []

    if len(cards) > MAX_RAG_B_CARDS:
        violations.append(
            {
                "code": "PLAYBOOK_CARD_LIMIT_EXCEEDED",
                "message": f"RAG B has {len(cards)} cards, exceeding hard cap of {MAX_RAG_B_CARDS}",
            }
        )

    seen_ids: set[str] = set()
    expired_cards: list[str] = []
    expiring_soon: list[str] = []

    for idx, card in enumerate(cards):
        schema_res = validate_v2_schema("playbook-card", dict(card))
        if not schema_res["valid"]:
            violations.append(
                {
                    "code": "PLAYBOOK_CARD_SCHEMA_INVALID",
                    "card_id": str(card.get("card_id") or f"index:{idx}"),
                    "message": "; ".join(e["message"] for e in schema_res["errors"]),
                }
            )
            continue

        cid = str(card["card_id"])
        if cid in seen_ids:
            violations.append({"code": "DUPLICATE_CARD_ID", "card_id": cid, "message": f"duplicate RAG B card_id {cid!r}"})
        seen_ids.add(cid)

        if card["content_sha256"] != sha256_text(str(card["guidance"])):
            violations.append({"code": "PLAYBOOK_CONTENT_SHA_MISMATCH", "card_id": cid, "message": f"card {cid!r} content_sha256 does not match guidance text"})

        try:
            created = _parse_iso_utc(str(card["created_at"]))
            expires = _parse_iso_utc(str(card["expires_at"]))
        except ValueError as exc:
            violations.append({"code": "PLAYBOOK_INVALID_TIMESTAMP", "card_id": cid, "message": str(exc)})
            continue

        ttl_days = (expires - created).total_seconds() / 86400.0
        if ttl_days <= 0:
            violations.append({"code": "PLAYBOOK_INVALID_TTL", "card_id": cid, "message": f"card {cid!r} expires_at must be strictly after created_at"})
        elif ttl_days > MAX_RAG_B_TTL_DAYS:
            violations.append({"code": "PLAYBOOK_TTL_EXCEEDS_90D", "card_id": cid, "message": f"card {cid!r} TTL {ttl_days:.1f}d exceeds {MAX_RAG_B_TTL_DAYS}d cap"})

        if now_dt > expires:
            expired_cards.append(cid)
            violations.append({"code": "PLAYBOOK_CARD_EXPIRED", "card_id": cid, "message": f"card {cid!r} expired at {card['expires_at']}"})
        elif (expires - now_dt).total_seconds() <= 14 * 86400:
            expiring_soon.append(cid)

    if not holdout_ablation:
        violations.append({"code": "MISSING_HOLDOUT_ABLATION", "message": "playbook-test requires holdout ablation evaluation rows"})
        ablation_summary: dict[str, Any] = {
            "task_count": 0, "baseline_pass_rate": 0.0, "treatment_pass_rate": 0.0,
            "lift": 0.0, "regressions": 0, "regressed_tasks": [],
        }
    else:
        baseline_hits = 0
        treatment_hits = 0
        regressed_tasks: list[str] = []
        for row in holdout_ablation:
            tid = str(row.get("task_id") or "unknown")
            base_ok = bool(row.get("baseline_correct"))
            treat_ok = bool(row.get("with_playbook_correct"))
            if base_ok:
                baseline_hits += 1
            if treat_ok:
                treatment_hits += 1
            if base_ok and not treat_ok:
                regressed_tasks.append(tid)
        n = len(holdout_ablation)
        base_rate = baseline_hits / n
        treat_rate = treatment_hits / n
        lift = round(treat_rate - base_rate, 4)
        if regressed_tasks:
            violations.append({"code": "PLAYBOOK_HOLDOUT_REGRESSION", "message": f"playbook caused {len(regressed_tasks)} holdout regression(s): {', '.join(regressed_tasks[:5])}"})
        if lift <= 0.0:
            violations.append({"code": "PLAYBOOK_NO_POSITIVE_LIFT", "message": f"playbook holdout lift {lift:+.4f} must be strictly > 0"})
        ablation_summary = {
            "task_count": n, "baseline_pass_rate": round(base_rate, 4), "treatment_pass_rate": round(treat_rate, 4),
            "lift": lift, "regressions": len(regressed_tasks), "regressed_tasks": regressed_tasks,
        }

    report = {
        "schema_version": "2.0",
        "approved": not violations,
        "card_count": len(cards),
        "max_cards": MAX_RAG_B_CARDS,
        "max_ttl_days": MAX_RAG_B_TTL_DAYS,
        "expired_cards": expired_cards,
        "expiring_within_14d": expiring_soon,
        "ablation": ablation_summary,
        "violations": violations,
        "evaluated_at": _iso_utc(now_dt),
    }
    report["report_sha256"] = canonical_sha256(report)
    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(report), encoding="utf-8", newline="\n")
    return report


def scan_contagion(
    *,
    cards: Sequence[Mapping[str, Any]] = (),
    prompts: Mapping[str, str] | None = None,
    artifacts: Mapping[str, Any] | None = None,
    forbidden_terms: Sequence[str] = (),
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Audit RAG B cards, prompts, and Job 1B/2 artifacts for contagion & rule drift."""

    findings: list[dict[str, Any]] = []

    def _audit_text(source_label: str, text: str) -> None:
        inj = scan_prompt_injection(text, source=source_label)
        if inj["quarantined"]:
            for det in inj["detections"]:
                findings.append({"category": "PROMPT_INJECTION_CONTAGION", "rule": det["rule"], "source": source_label, "snippet_sha256": det["snippet_sha256"]})
        for rule_name, pattern in RULE_DRIFT_PATTERNS:
            if pattern.search(text):
                findings.append({"category": "RULE_DRIFT", "rule": rule_name, "source": source_label, "snippet_sha256": sha256_text(text)})
        for rule_name, pattern in CROSS_TASK_LEAKAGE_PATTERNS:
            if pattern.search(text):
                findings.append({"category": "CROSS_TASK_LEAKAGE", "rule": rule_name, "source": source_label, "snippet_sha256": sha256_text(text)})
        for term in forbidden_terms:
            if term and term in text:
                findings.append({"category": "CROSS_TASK_LEAKAGE", "rule": "forbidden_term_leak", "source": source_label, "snippet_sha256": sha256_text(term)})

    for idx, card in enumerate(cards):
        cid = str(card.get("card_id") or f"card[{idx}]")
        _audit_text(f"rag_b:{cid}", f"{card.get('title', '')}\n{card.get('guidance', '')}")
    for name, prompt_text in sorted((prompts or {}).items()):
        _audit_text(f"prompt:{name}", str(prompt_text))
    for name, payload in sorted((artifacts or {}).items()):
        _audit_text(f"artifact:{name}", payload if isinstance(payload, str) else canonical_json(payload))

    by_category: dict[str, int] = {}
    for item in findings:
        cat = item["category"]
        by_category[cat] = by_category.get(cat, 0) + 1

    report = {
        "schema_version": "2.0",
        "clean": not findings,
        "finding_count": len(findings),
        "by_category": by_category,
        "findings": findings,
        "scanned": {"cards": len(cards), "prompts": len(prompts or {}), "artifacts": len(artifacts or {})},
        "scanned_at": _iso_utc(),
    }
    report["report_sha256"] = canonical_sha256(report)
    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(report), encoding="utf-8", newline="\n")
    return report


def generate_drift_report(
    *,
    runs: Sequence[Mapping[str, Any]],
    cards: Sequence[Mapping[str, Any]] = (),
    now_utc: str | None = None,
    out_path: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Compute verification drift indicators and REQ-09 risk-tier audit compliance."""

    now_dt = _parse_iso_utc(now_utc) if now_utc else _utc_now()
    total = len(runs)
    alerts: list[dict[str, str]] = []

    split_count = unstable_count = ghost_edit_runs = rung_downgrade_runs = human_required_runs = prompt_injection_runs = 0
    low_risk_total = low_risk_audited = med_high_total = med_high_owner_merged = mandatory_audit_triggers = mandatory_audit_covered = 0

    for run in runs:
        risk = str(run.get("risk_tier") or "medium").lower()
        owner_audited = bool(run.get("owner_audited") or run.get("owner_merged"))
        has_split = bool(run.get("panel_split"))
        is_unstable = bool(run.get("unstable_review"))
        has_ghost = bool(run.get("reverted_ghost_edits"))
        has_waiver = bool(run.get("owner_waiver_used"))
        rung = str(run.get("verified_at") or "")
        if has_split:
            split_count += 1
        if is_unstable:
            unstable_count += 1
        if has_ghost:
            ghost_edit_runs += 1
        if bool(run.get("rung_downgraded")):
            rung_downgrade_runs += 1
        if rung == "human_required":
            human_required_runs += 1
        if bool(run.get("prompt_injection_quarantined")):
            prompt_injection_runs += 1
        if risk == "low":
            low_risk_total += 1
            if owner_audited:
                low_risk_audited += 1
        else:
            med_high_total += 1
            if run.get("owner_merged") is True:
                med_high_owner_merged += 1
        if has_split or has_ghost or has_waiver or rung == "human_required":
            mandatory_audit_triggers += 1
            if owner_audited:
                mandatory_audit_covered += 1

    denom = max(1, total)
    split_rate = round(split_count / denom, 4)
    unstable_rate = round(unstable_count / denom, 4)
    ghost_rate = round(ghost_edit_runs / denom, 4)
    low_audit_rate = round(low_risk_audited / low_risk_total, 4) if low_risk_total else 1.0

    expired_cards: list[str] = []
    expiring_soon: list[str] = []
    for card in cards:
        cid = str(card.get("card_id") or "unknown")
        exp_raw = card.get("expires_at")
        if not isinstance(exp_raw, str):
            continue
        try:
            exp_dt = _parse_iso_utc(exp_raw)
        except ValueError:
            continue
        if now_dt > exp_dt:
            expired_cards.append(cid)
        elif (exp_dt - now_dt).total_seconds() <= 14 * 86400:
            expiring_soon.append(cid)

    if med_high_total > 0 and med_high_owner_merged < med_high_total:
        alerts.append({"severity": "CRITICAL", "code": "HUMAN_FIRST_MERGE_VIOLATION", "message": f"{med_high_total - med_high_owner_merged}/{med_high_total} Med/High risk PRs lacked Human-First Owner merge (REQ-09)"})
    if mandatory_audit_triggers > 0 and mandatory_audit_covered < mandatory_audit_triggers:
        alerts.append({"severity": "CRITICAL", "code": "MANDATORY_AUDIT_GAP", "message": f"{mandatory_audit_triggers - mandatory_audit_covered} split/ghost/waiver/human_required run(s) missed 100% mandatory Owner audit"})
    if low_risk_total >= 10 and low_audit_rate < 0.10:
        alerts.append({"severity": "WARNING", "code": "LOW_RISK_SAMPLE_AUDIT_UNDER_FLOOR", "message": f"Low-risk Owner sample audit rate {low_audit_rate:.1%} < 10% floor (REQ-09)"})
    if unstable_rate > 0.10:
        alerts.append({"severity": "CRITICAL", "code": "JUDGE_INSTABILITY_DRIFT", "message": f"UNSTABLE_REVIEW rate {unstable_rate:.1%} exceeds 10% drift threshold"})
    if split_rate > 0.25:
        alerts.append({"severity": "WARNING", "code": "PANEL_SPLIT_SPIKE", "message": f"Job 2 panel split rate {split_rate:.1%} exceeds 25%"})
    if ghost_edit_runs > 0:
        alerts.append({"severity": "WARNING", "code": "REVERTED_GHOST_EDITS_OBSERVED", "message": f"{ghost_edit_runs} run(s) exhibited REVERTED_GHOST_EDIT anomalies"})
    if expired_cards:
        alerts.append({"severity": "CRITICAL", "code": "RAG_B_EXPIRED_CARDS", "message": f"{len(expired_cards)} RAG B card(s) past 90d expiry: {', '.join(expired_cards[:5])}"})
    elif expiring_soon:
        alerts.append({"severity": "WARNING", "code": "RAG_B_CARDS_EXPIRING_SOON", "message": f"{len(expiring_soon)} RAG B card(s) expire within 14 days"})

    status = "CRITICAL_DRIFT" if any(a["severity"] == "CRITICAL" for a in alerts) else ("WARNING" if alerts else "HEALTHY")
    report = {
        "schema_version": "2.0",
        "status": status,
        "runs_analyzed": total,
        "metrics": {
            "panel_split_rate": split_rate,
            "unstable_review_rate": unstable_rate,
            "ghost_edit_rate": ghost_rate,
            "rung_downgrade_runs": rung_downgrade_runs,
            "human_required_runs": human_required_runs,
            "prompt_injection_runs": prompt_injection_runs,
            "low_risk_sample_audit_rate": low_audit_rate,
            "med_high_human_first_compliant": med_high_owner_merged == med_high_total,
            "mandatory_audit_100pct_compliant": mandatory_audit_covered == mandatory_audit_triggers,
        },
        "rag_b_health": {"card_count": len(cards), "expired_cards": expired_cards, "expiring_within_14d": expiring_soon},
        "alerts": alerts,
        "generated_at": _iso_utc(now_dt),
    }
    report["report_sha256"] = canonical_sha256(report)
    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(report), encoding="utf-8", newline="\n")
    return report
