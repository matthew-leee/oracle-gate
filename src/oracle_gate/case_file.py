"""Summary-First Private Evidence Case File (SPEC SS4.3.2).

Builds a schema-validated decision card (``validate_schema("case-file", ...)``),
renders it as a compact one-screen markdown summary with a loud
``UNAUDITED`` banner when the audit is unavailable or stale, fences Builder
dispute text as untrusted data, and writes the private evidence bundle with
14-day artifact retention.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import pathlib
import re
import urllib.parse
from typing import Any, Mapping, Sequence

from .schemas import validate_schema

__all__ = [
    "CaseFileValidationError",
    "build_case_file",
    "fence_dispute_text",
    "render_case_file_markdown",
    "write_private_evidence_bundle",
]

_UNAUDITED_STATUSES = frozenset({"AUDIT_UNAVAILABLE", "STALE_AUDIT"})
_AUDIT_STATUSES = frozenset(
    {
        "CLEAN",
        "FINDINGS_OPEN",
        "ADVISORY_DISPUTED",
        "ADVISORY_ESCALATED",
        "STALE_AUDIT",
        "AUDIT_UNAVAILABLE",
        "NOT_RUN",
    }
)
_DISPUTE_BEGIN = "--- BEGIN UNTRUSTED BUILDER DISPUTE TEXT ---"
_DISPUTE_END = "--- END UNTRUSTED BUILDER DISPUTE TEXT ---"
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class CaseFileValidationError(ValueError):
    """A built case file failed ``case-file.schema.json`` validation."""

    def __init__(self, message: str, *, errors: list[dict[str, Any]] | None = None) -> None:
        self.errors = errors or []
        super().__init__(message)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _truncate(value: Any, limit: int) -> str:
    text = "" if value is None else str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _neutralize_markdown_fences(text: str) -> str:
    """Break backtick/tilde fence runs so untrusted text cannot exit a code block."""

    def _break_run(match: re.Match[str]) -> str:
        run = match.group(0)
        if len(run) < 2:
            return run
        return "\u200b".join(run)

    return re.sub(r"[`~]+", _break_run, text)


def fence_dispute_text(dispute_text: Any) -> str:
    """Wrap Builder dispute prose in untrusted-data markers."""

    raw = _neutralize_markdown_fences("" if dispute_text is None else str(dispute_text))
    if _DISPUTE_BEGIN in raw and _DISPUTE_END in raw:
        return _truncate(raw, 20000)
    body = raw.strip()
    fenced = f"{_DISPUTE_BEGIN}\n[UNTRUSTED]\n{body}\n{_DISPUTE_END}"
    return _truncate(fenced, 20000)


def _normalize_warnings(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, (list, tuple)):
        return [_truncate(item, 512) for item in raw][:100]
    return [_truncate(raw, 512)]


def _normalize_ac_rows(raw_rows: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(raw_rows, Mapping):
        # Mapping keyed by ac_id.
        items = [{"ac_id": key, **(value if isinstance(value, Mapping) else {})}
                 for key, value in raw_rows.items()]
    elif isinstance(raw_rows, (list, tuple)):
        items = list(raw_rows)
    else:
        items = []
    for item in items:
        if isinstance(item, str):
            rows.append(
                {
                    "ac_id": _truncate(item, 128),
                    "ac_kind": "change",
                    "status": "UNOBSERVED",
                    "evidence_count": 0,
                }
            )
            continue
        if not isinstance(item, Mapping):
            continue
        ac_id = item.get("ac_id") or item.get("id") or item.get("ac") or ""
        if not str(ac_id).strip():
            continue
        kind = str(item.get("ac_kind") or item.get("kind") or "change")
        if kind not in {"change", "preserve"}:
            kind = "change"
        status = str(item.get("status") or item.get("verdict") or "UNOBSERVED").upper()
        if status not in {"PASS", "FAIL", "UNOBSERVED"}:
            status = "UNOBSERVED" if status not in {"PASSED", "FAILED"} else (
                "PASS" if status == "PASSED" else "FAIL"
            )
        count_raw = item.get("evidence_count", item.get("count", 0))
        try:
            count = int(count_raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            count = 0
        row: dict[str, Any] = {
            "ac_id": _truncate(ac_id, 128),
            "ac_kind": kind,
            "status": status,
            "evidence_count": max(0, count),
        }
        if item.get("examiner_b_only") is True:
            row["examiner_b_only"] = True
        rows.append(row)
    return rows[:50]


def _normalize_dependency_diff(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, str):
        return _truncate(raw, 4000)
    if isinstance(raw, (list, tuple)):
        return [_truncate(item, 512) for item in raw][:100]
    if isinstance(raw, Mapping):
        # Already normalized shape, or alias keys from a dep-diff helper.
        added = raw.get("added", raw.get("added_dependencies", raw.get("added_packages", [])))
        removed = raw.get("removed", raw.get("removed_dependencies", raw.get("removed_packages", [])))
        changed = raw.get(
            "changed",
            raw.get("changed_dependencies", raw.get("modified", raw.get("changed_packages", []))),
        )

        def as_list(value: Any) -> list[str]:
            if isinstance(value, (list, tuple)):
                return [_truncate(item, 512) for item in value]
            if value is None:
                return []
            return [_truncate(value, 512)]

        result: dict[str, Any] = {
            "added": as_list(added),
            "removed": as_list(removed),
            "changed": as_list(changed),
        }
        notes = raw.get("notes") or raw.get("summary")
        if notes:
            result["notes"] = _truncate(notes, 4000)
        return result
    return _truncate(raw, 4000)


def _normalize_artifact_links(raw: Any) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    if raw is None:
        return links
    items = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    for item in items:
        if isinstance(item, Mapping):
            name = _truncate(item.get("name") or item.get("file") or "artifact", 256)
            url_raw = item.get("url") or item.get("path") or item.get("href") or name
            links.append(
                {
                    "name": name or "artifact",
                    "url": _truncate(url_raw, 2048) or name,
                    "retention_days": 14,
                }
            )
        else:
            label = _truncate(item, 256)
            links.append(
                {"name": label, "url": _truncate(item, 2048), "retention_days": 14}
            )
    return links[:100]


def _normalize_ephemeral_seeds(raw: Any) -> dict[str, Any]:
    seeds: dict[str, Any] = {}
    if not isinstance(raw, Mapping):
        return seeds
    for key, value in raw.items():
        if value is None or isinstance(value, (str, int)) and not isinstance(value, bool):
            seeds[str(key)] = value
        elif isinstance(value, bool):
            seeds[str(key)] = str(value)
        else:
            seeds[str(key)] = str(value)
    return seeds


def _normalize_whitebox(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return copy.deepcopy(dict(raw))
    if raw is None:
        return {}
    if isinstance(raw, bool):
        return {"passed": raw}
    if isinstance(raw, (list, tuple)):
        return {"results": copy.deepcopy(list(raw))}
    return {"summary": _truncate(raw, 4000)}


def build_case_file(
    case_file_input: Mapping[str, Any] | None = None,
    *,
    task_id: str | None = None,
    verdict: str | None = None,
    overall_verdict: str | None = None,
    audit_status: str | None = None,
    audited_head_sha: str | None = None,
    finding_id: str | None = None,
    dispute_text: str | None = None,
    builder_dispute_text: str | None = None,
    unaudited: bool | None = None,
    warnings: Any = None,
    summary: str | None = None,
    generated_at: str | None = None,
    ac_rows: Any = None,
    ac_evidence_rows: Any = None,
    ac_evidence_table: Any = None,
    examiner_b_only_failures: Any = None,
    dependency_diff: Any = None,
    dependency_diff_alert: Any = None,
    whitebox_hygiene: Any = None,
    ephemeral_seeds: Any = None,
    artifact_links: Any = None,
    verdict_banner: Mapping[str, Any] | None = None,
    audit_and_dispute_panel: Mapping[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build and schema-validate a Summary-First Private Case File.

    Accepts either a partial case-file mapping (positional) and/or explicit
    keyword fields. ``verdict_banner.unaudited`` is forced to ``True``
    whenever ``audit_status`` is ``AUDIT_UNAVAILABLE`` or ``STALE_AUDIT``.
    """

    base: dict[str, Any] = dict(case_file_input) if isinstance(case_file_input, Mapping) else {}

    def pick(explicit: Any, *keys: str, default: Any = None) -> Any:
        if explicit is not None:
            return explicit
        for key in keys:
            if key in base and base[key] is not None:
                return base[key]
        # Extra kwargs act as a final fallback under alias names.
        for key in keys:
            if key in extra and extra[key] is not None:
                return extra[key]
        return default

    banner_in: Mapping[str, Any] = {}
    if isinstance(verdict_banner, Mapping):
        banner_in = verdict_banner
    elif isinstance(base.get("verdict_banner"), Mapping):
        banner_in = base["verdict_banner"]

    panel_in: Mapping[str, Any] = {}
    if isinstance(audit_and_dispute_panel, Mapping):
        panel_in = audit_and_dispute_panel
    elif isinstance(base.get("audit_and_dispute_panel"), Mapping):
        panel_in = base["audit_and_dispute_panel"]

    resolved_task_id = str(
        pick(task_id, "task_id") or extra.get("task") or "TASK-UNKNOWN"
    )
    resolved_verdict_raw = str(
        pick(verdict, "verdict")
        or pick(overall_verdict, "overall_verdict")
        or banner_in.get("verdict")
        or base.get("verdict")
        or "FAIL"
    ).upper()
    resolved_verdict = resolved_verdict_raw if resolved_verdict_raw in {"PASS", "FAIL"} else "FAIL"

    resolved_audit_status = str(
        pick(audit_status, "audit_status")
        or panel_in.get("audit_status")
        or extra.get("audit_status")
        or "NOT_RUN"
    ).upper()
    if resolved_audit_status not in _AUDIT_STATUSES:
        resolved_audit_status = "NOT_RUN"

    resolved_unaudited = pick(unaudited, "unaudited", default=None)
    if resolved_audit_status in _UNAUDITED_STATUSES:
        resolved_unaudited = True
    if resolved_unaudited is None:
        resolved_unaudited = bool(banner_in.get("unaudited", False))
        if resolved_audit_status in _UNAUDITED_STATUSES:
            resolved_unaudited = True

    resolved_warnings = _normalize_warnings(
        pick(warnings, "warnings", default=banner_in.get("warnings"))
    )
    resolved_summary = pick(summary, "summary", default=banner_in.get("summary"))
    banner: dict[str, Any] = {
        "verdict": resolved_verdict,
        "unaudited": bool(resolved_unaudited),
        "warnings": resolved_warnings,
    }
    if resolved_summary:
        banner["summary"] = _truncate(resolved_summary, 4000)

    # AC evidence table ------------------------------------------------------
    table_raw = pick(ac_evidence_table, "ac_evidence_table", default=None)
    rows_raw: Any = ac_rows if ac_rows is not None else ac_evidence_rows
    b_failures_raw: Any = examiner_b_only_failures
    if isinstance(table_raw, Mapping):
        if rows_raw is None:
            rows_raw = table_raw.get("rows")
        if b_failures_raw is None:
            b_failures_raw = table_raw.get("examiner_b_only_failures")
    elif isinstance(table_raw, (list, tuple)):
        if rows_raw is None:
            rows_raw = table_raw
    if rows_raw is None:
        rows_raw = base.get("ac_evidence_table", {}).get("rows") \
            if isinstance(base.get("ac_evidence_table"), Mapping) else None
    rows = _normalize_ac_rows(rows_raw)

    if b_failures_raw is None:
        b_failures: list[str] = [
            row["ac_id"]
            for row in rows
            if row.get("examiner_b_only") is True and row.get("status") != "PASS"
        ]
    elif isinstance(b_failures_raw, (list, tuple, set)):
        b_failures = [_truncate(item, 128) for item in b_failures_raw if str(item).strip()]
    elif isinstance(b_failures_raw, str):
        b_failures = [b_failures_raw] if b_failures_raw.strip() else []
    else:
        b_failures = []

    # Dependency diff ---------------------------------------------------------
    dep_raw = pick(dependency_diff_alert, "dependency_diff_alert", default=None)
    if dep_raw is None:
        dep_raw = dependency_diff
    if dep_raw is None:
        dep_raw = base.get("dependency_diff_alert")
    if dep_raw is None:
        dep_raw = extra.get("dependency_diff")

    # Audit / dispute panel ---------------------------------------------------
    resolved_sha = str(
        pick(audited_head_sha, "audited_head_sha", default=panel_in.get("audited_head_sha") or "")
    )[:64]
    resolved_finding = pick(finding_id, "finding_id", default=panel_in.get("finding_id"))
    resolved_dispute = pick(
        dispute_text,
        "dispute_text",
        "dispute_text_fenced",
        default=panel_in.get("dispute_text_fenced"),
    )
    if resolved_dispute is None:
        resolved_dispute = builder_dispute_text or extra.get("dispute_text")
    panel: dict[str, Any] = {
        "audit_status": resolved_audit_status,
        "audited_head_sha": resolved_sha,
        "dispute_text_fenced": fence_dispute_text(resolved_dispute),
        "untrusted": True,
    }
    if resolved_finding is not None:
        panel["finding_id"] = _truncate(resolved_finding, 128) if resolved_finding else None

    whitebox_raw = whitebox_hygiene
    if whitebox_raw is None:
        whitebox_raw = base.get("whitebox_hygiene", extra.get("whitebox_hygiene"))

    data: dict[str, Any] = {
        "schema_version": "1.0",
        "task_id": _truncate(resolved_task_id, 128) or "TASK-UNKNOWN",
        "generated_at": str(pick(generated_at, "generated_at", default=None) or _utc_now_iso()),
        "verdict_banner": banner,
        "ac_evidence_table": {
            "rows": rows,
            "examiner_b_only_failures": b_failures[:100],
        },
        "dependency_diff_alert": _normalize_dependency_diff(dep_raw),
        "audit_and_dispute_panel": panel,
        "whitebox_hygiene": _normalize_whitebox(whitebox_raw),
        "ephemeral_seeds": _normalize_ephemeral_seeds(
            pick(ephemeral_seeds, "ephemeral_seeds", default=base.get("ephemeral_seeds"))
        ),
        "artifact_links": _normalize_artifact_links(
            pick(artifact_links, "artifact_links", default=base.get("artifact_links"))
        ),
    }

    validation = validate_schema("case-file", data)
    if not validation["valid"]:
        first = validation["errors"][0]["message"] if validation["errors"] else "invalid"
        raise CaseFileValidationError(
            f"case file failed schema validation: {first}", errors=validation["errors"]
        )
    return data


def _render_dependency_diff(value: Any) -> list[str]:
    if value is None:
        return ["Dependency diff: none recorded"]
    if isinstance(value, str):
        return [f"Dependency diff alert: {value}"]
    if isinstance(value, (list, tuple)):
        if not value:
            return ["Dependency diff: no changes"]
        lines = ["Dependency diff alert:"]
        lines.extend(f"- {item}" for item in value)
        return lines
    if isinstance(value, Mapping):
        lines = ["Dependency diff alert:"]
        any_change = False
        for label in ("added", "removed", "changed"):
            entries = value.get(label) or []
            if entries:
                any_change = True
                lines.append(f"- {label}: {', '.join(str(e) for e in entries)}")
        if value.get("notes"):
            lines.append(f"- notes: {value['notes']}")
        if not any_change:
            lines.append("- no dependency changes")
        return lines
    return [f"Dependency diff alert: {value}"]


def _render_whitebox(value: Any) -> list[str]:
    if not isinstance(value, Mapping) or not value:
        return ["White-box hygiene: not recorded"]
    lines = ["White-box hygiene:"]
    preferred = (
        "status", "passed", "blocking", "diff_kill_ratio", "min_diff_kill_ratio",
        "failure_codes", "masked_tests", "head_unit_tests_passed",
    )
    rendered_keys: set[str] = set()
    for key in preferred:
        if key in value:
            rendered_keys.add(key)
            lines.append(f"- {key}: {value[key]}")
    violations = value.get("violations")
    if isinstance(violations, (list, tuple)) and violations:
        codes = []
        for item in violations:
            if isinstance(item, Mapping):
                codes.append(str(item.get("code") or "VIOLATION"))
            else:
                codes.append(str(item))
        lines.append(f"- violations: {', '.join(codes)}")
        rendered_keys.add("violations")
    for key in sorted(value.keys()):
        if key in rendered_keys:
            continue
        text = _truncate(value[key], 160)
        lines.append(f"- {key}: {text}")
    return lines


def render_case_file_markdown(case_file: Mapping[str, Any]) -> str:
    """Render the compact 1-screen Summary-First Decision Card."""

    if not isinstance(case_file, Mapping):
        raise CaseFileValidationError("case_file must be a mapping")
    banner = case_file.get("verdict_banner") if isinstance(case_file.get("verdict_banner"), Mapping) else {}
    verdict = str(banner.get("verdict") or "FAIL")
    unaudited = banner.get("unaudited") is True

    table = case_file.get("ac_evidence_table")
    if isinstance(table, Mapping):
        rows = table.get("rows") or []
        b_failures = table.get("examiner_b_only_failures") or []
    elif isinstance(table, (list, tuple)):
        rows = list(table)
        b_failures = []
    else:
        rows, b_failures = [], []

    panel = case_file.get("audit_and_dispute_panel") if isinstance(case_file.get("audit_and_dispute_panel"), Mapping) else {}
    audit_status = str(panel.get("audit_status") or "NOT_RUN")

    lines: list[str] = []
    lines.append(f"# Case File — {_truncate(case_file.get('task_id') or 'TASK-UNKNOWN', 128)}")
    if unaudited:
        lines.append("")
        lines.append("!! **UNAUDITED** — audit unavailable or stale; treat this verdict with extra care !!")
        lines.append("")
    lines.append(
        f"**Verdict:** {verdict} | **Audit:** {audit_status} | "
        f"**Unaudited:** {'YES' if unaudited else 'no'} | "
        f"**Generated:** {case_file.get('generated_at') or ''}"
    )
    if banner.get("summary"):
        lines.append(f"Summary: {_truncate(banner['summary'], 1000)}")
    warnings = banner.get("warnings") or []
    if warnings:
        lines.append(f"Warnings: {'; '.join(str(w) for w in warnings)}")
    if b_failures:
        lines.append(
            f"**Examiner B only failures:** {len(b_failures)} ({', '.join(str(x) for x in b_failures)})"
        )

    lines.append("")
    lines.append("## Acceptance Criteria Evidence")
    lines.append("| AC | Kind | Status | Evidence |")
    lines.append("|---|---|---|---|")
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        badge = " [Examiner B only]" if row.get("examiner_b_only") is True else ""
        lines.append(
            f"| {row.get('ac_id', '')}{badge} | {row.get('ac_kind', '')} | "
            f"{row.get('status', '')} | {row.get('evidence_count', 0)} |"
        )
    if not rows:
        lines.append("| _none recorded_ | | | |")

    lines.append("")
    lines.extend(_render_dependency_diff(case_file.get("dependency_diff_alert")))

    lines.append("")
    lines.extend(_render_whitebox(case_file.get("whitebox_hygiene")))

    seeds = case_file.get("ephemeral_seeds")
    if isinstance(seeds, Mapping) and seeds:
        lines.append(f"Ephemeral seeds recorded: {', '.join(sorted(str(k) for k in seeds.keys()))}")

    lines.append("")
    lines.append("## Audit & Dispute Panel (untrusted Builder text)")
    lines.append(f"- audit_status: {audit_status}")
    lines.append(f"- audited_head_sha: {panel.get('audited_head_sha') or ''}")
    if panel.get("finding_id"):
        lines.append(f"- finding_id: {panel['finding_id']}")
    fenced = _neutralize_markdown_fences(str(panel.get("dispute_text_fenced") or ""))
    lines.append("```text")
    lines.append(fenced if fenced else fence_dispute_text(""))
    lines.append("```")

    lines.append("")
    lines.append("## Artifact Links (14-day retention)")
    links = case_file.get("artifact_links") or []
    if links:
        for link in links:
            if isinstance(link, Mapping):
                retention = link.get("retention_days", 14)
                lines.append(
                    f"- [{link.get('name', 'artifact')}]({link.get('url', '')}) "
                    f"(retention: {retention} days)"
                )
            else:
                lines.append(f"- {link} (retention: 14 days)")
    else:
        lines.append("- none recorded (retention: 14 days)")

    return "\n".join(lines) + "\n"


def _safe_bundle_filename(raw_name: Any, fallback: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("-", pathlib.PurePosixPath(str(raw_name)).name).strip("-.")
    return cleaned or fallback


def _write_bytes(path: pathlib.Path, content: Any) -> None:
    if isinstance(content, (bytes, bytearray)):
        path.write_bytes(bytes(content))
    elif isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    elif isinstance(content, pathlib.Path):
        path.write_bytes(content.read_bytes())
    else:
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _iter_named_evidence(raw: Any, default_prefix: str) -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    if raw is None:
        return items
    if isinstance(raw, Mapping):
        for index, (name, content) in enumerate(raw.items(), start=1):
            items.append((_safe_bundle_filename(name, f"{default_prefix}-{index}"), content))
        return items
    if isinstance(raw, (list, tuple)):
        for index, content in enumerate(raw, start=1):
            if isinstance(content, pathlib.Path):
                items.append((_safe_bundle_filename(content.name, f"{default_prefix}-{index}.xml"), content))
            elif isinstance(content, Mapping):
                name = _safe_bundle_filename(
                    content.get("name") or content.get("path") or f"{default_prefix}-{index}",
                    f"{default_prefix}-{index}",
                )
                payload = content.get("content", content.get("data", content))
                items.append((name, payload))
            else:
                items.append((f"{default_prefix}-{index}.xml", content))
        return items
    if isinstance(raw, pathlib.Path):
        return [(_safe_bundle_filename(raw.name, f"{default_prefix}.xml"), raw)]
    return [(f"{default_prefix}.txt", raw)]


def write_private_evidence_bundle(
    out_dir: str | pathlib.Path,
    case_file: Mapping[str, Any],
    *,
    raw_junit_xmls: Any = None,
    twin_call_logs: Any = None,
    raw_stderr: Any = None,
    raw_results: Any = None,
) -> dict[str, Any]:
    """Write the private case-file bundle (JSON + Markdown + raw evidence).

    Every artifact link in the returned manifest carries
    ``retention_days: 14``.
    """

    if not isinstance(case_file, Mapping):
        raise CaseFileValidationError("case_file must be a mapping")
    # Normalize artifact retention strictly to 14 days (SPEC §4.3.2) and
    # validate the complete case file before writing any files.
    bundle_case = copy.deepcopy(dict(case_file))
    links_in = bundle_case.get("artifact_links")
    if isinstance(links_in, list):
        normalized_links: list[dict[str, Any]] = []
        for link in links_in:
            if isinstance(link, Mapping):
                entry = dict(link)
                entry.setdefault("name", "artifact")
                entry.setdefault("url", entry.get("name", "artifact"))
                entry["retention_days"] = 14
                normalized_links.append(entry)
            else:
                normalized_links.append(
                    {"name": _truncate(link, 256), "url": _truncate(link, 2048), "retention_days": 14}
                )
        bundle_case["artifact_links"] = normalized_links

    validation = validate_schema("case-file", bundle_case)
    if not validation["valid"]:
        first = validation["errors"][0]["message"] if validation["errors"] else "invalid"
        raise CaseFileValidationError(
            f"case file failed schema validation: {first}", errors=validation["errors"]
        )

    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written: list[pathlib.Path] = []

    case_json_path = out_path / "case-file.json"
    case_json_path.write_text(
        json.dumps(bundle_case, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    written.append(case_json_path)

    markdown = render_case_file_markdown(bundle_case)
    case_md_path = out_path / "case-file.md"
    case_md_path.write_text(markdown, encoding="utf-8")
    written.append(case_md_path)

    for filename, content in _iter_named_evidence(raw_junit_xmls, "junit"):
        suffix = pathlib.Path(filename).suffix.lower()
        if suffix not in {".xml", ".txt", ".json", ".log"}:
            filename = filename + ".xml"
        destination = out_path / filename
        _write_bytes(destination, content)
        written.append(destination)

    if twin_call_logs is not None:
        if isinstance(twin_call_logs, Mapping) and twin_call_logs and all(
            isinstance(v, (str, bytes, pathlib.Path)) for v in twin_call_logs.values()
        ):
            twin_items = _iter_named_evidence(twin_call_logs, "twin-call-log")
            for filename, content in twin_items:
                if pathlib.Path(filename).suffix.lower() not in {".json", ".txt", ".log", ".xml"}:
                    filename += ".json"
                destination = out_path / filename
                _write_bytes(destination, content)
                written.append(destination)
        else:
            destination = out_path / "twin-call-logs.json"
            _write_bytes(destination, twin_call_logs)
            written.append(destination)

    if raw_stderr is not None:
        destination = out_path / "stderr.txt"
        _write_bytes(destination, raw_stderr)
        written.append(destination)

    if raw_results is not None:
        if isinstance(raw_results, (str, bytes, pathlib.Path)):
            destination = out_path / "raw-results.txt"
            _write_bytes(destination, raw_results)
        else:
            destination = out_path / "raw-results.json"
            _write_bytes(destination, raw_results)
        written.append(destination)

    artifact_links: list[dict[str, Any]] = []
    existing_links = bundle_case.get("artifact_links")
    if isinstance(existing_links, list):
        for link in existing_links:
            if isinstance(link, Mapping):
                artifact_links.append(
                    {
                        "name": str(link.get("name") or "artifact"),
                        "url": str(link.get("url") or link.get("name") or "artifact"),
                        "retention_days": 14,
                    }
                )
    for path in written:
        artifact_links.append(
            {
                "name": path.name,
                "url": urllib.parse.quote(path.name),
                "retention_days": 14,
            }
        )

    return {
        "out_dir": str(out_path),
        "retention_days": 14,
        "files": [str(p) for p in written],
        "written_files": [str(p) for p in written],
        "file_names": [p.name for p in written],
        "artifact_links": artifact_links,
        "case_file_path": str(case_json_path),
        "markdown_path": str(case_md_path),
    }
