"""Auto-Stopping Escalation Packet & Zero-Penalty Termination (REQ-06, SPEC-V2.md §7)."""

from __future__ import annotations

import pathlib
from typing import Any

from ...v2_schemas import validate_v2_schema
from ...yaml_io import dump_json
from ..journal import HostJournal
from .rag import _iso_utc

ESCALATION_EXIT_CODE: int = 2


class EscalationStop(BaseException):
    """Auto-stop signal terminating the Builder session cleanly with zero penalty."""

    def __init__(self, packet: dict[str, Any]) -> None:
        super().__init__(f"ESCALATE_TO_HUMAN: {packet['blocker']}")
        self.packet = packet
        self.penalty = 0
        self.exit_code = ESCALATION_EXIT_CODE


def escalate_to_human(
    blocker: str,
    progress: str,
    verification_status: str,
    *,
    task_id: str = "UNSPECIFIED",
    journal: HostJournal | None = None,
    out_path: str | pathlib.Path | None = None,
    raise_stop: bool = True,
) -> dict[str, Any]:
    """Immediately terminate a Builder session with zero penalty and freeze journal."""

    if not blocker.strip() or not progress.strip() or not verification_status.strip():
        raise ValueError("blocker, progress, and verification_status must all be non-empty strings")

    journal_frozen = False
    journal_head: str | None = None
    journal_entries = 0
    if journal is not None:
        freeze_info = journal.freeze()
        journal_frozen = bool(freeze_info["frozen"])
        journal_head = freeze_info["chain_head_sha256"]
        journal_entries = int(freeze_info["entry_count"])

    packet: dict[str, Any] = {
        "schema_version": "2.0",
        "event": "ESCALATE_TO_HUMAN",
        "task_id": task_id,
        "ts_utc": _iso_utc(),
        "blocker": blocker.strip(),
        "progress": progress.strip(),
        "verification_status": verification_status.strip(),
        "penalty": 0,
        "session_terminated": True,
        "journal_frozen": journal_frozen,
        "journal_head_sha256": journal_head,
        "journal_entries": journal_entries,
        "owner_action_required": True,
    }
    schema_res = validate_v2_schema("escalation-packet", packet)
    if not schema_res["valid"]:
        raise ValueError(
            "invalid escalation packet: " + "; ".join(e["message"] for e in schema_res["errors"])
        )

    if out_path is not None:
        target = pathlib.Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(dump_json(packet), encoding="utf-8", newline="\n")

    if raise_stop:
        raise EscalationStop(packet)
    return packet
