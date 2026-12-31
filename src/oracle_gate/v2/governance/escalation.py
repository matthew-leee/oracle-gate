"""Auto-Stopping Escalation Packet, Zero-Penalty Termination & Stdio MCP Wrapper (REQ-06, SPEC-V2.md §7)."""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any, Mapping, TextIO

import click

from ...v2_schemas import validate_v2_schema
from ...yaml_io import canonical_json, dump_json
from ..journal import (
    HostJournal,
    JournalError,
    load_ed25519_private_key,
    load_ed25519_public_key,
    send_journal_socket_request,
    sign_payload_ed25519,
    verify_payload_ed25519,
)
from .rag import _iso_utc

ESCALATION_EXIT_CODE: int = 2

ESCALATION_MCP_TOOL_SCHEMA: dict[str, Any] = {
    "name": "escalate_to_human",
    "description": (
        "Auto-stopping escalation tool (REQ-06). Immediately terminates the Builder session "
        "with zero penalty, freezes the host-signed journal, and emits a signed escalation packet "
        "for Owner triage."
    ),
    "inputSchema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["blocker", "progress", "verification_status"],
        "properties": {
            "blocker": {"type": "string", "minLength": 1},
            "progress": {"type": "string", "minLength": 1},
            "verification_status": {"type": "string", "minLength": 1},
            "task_id": {"type": "string", "minLength": 1},
        },
    },
}


class EscalationStop(BaseException):
    """Auto-stop signal terminating the Builder session cleanly with zero penalty."""

    def __init__(self, packet: dict[str, Any]) -> None:
        super().__init__(f"ESCALATE_TO_HUMAN: {packet['blocker']}")
        self.packet = packet
        self.penalty = 0
        self.exit_code = ESCALATION_EXIT_CODE


def verify_escalation_packet(
    packet: Mapping[str, Any],
    *,
    public_key: str | bytes | None = None,
    public_key_file: str | pathlib.Path | None = None,
) -> bool:
    """Cryptographically verify an Ed25519-signed escalation packet (forbids HMAC downgrade)."""

    if not isinstance(packet, Mapping):
        return False
    if public_key is not None and public_key_file is not None:
        raise ValueError("specify at most one of public_key or public_key_file")
    if public_key is None and public_key_file is None:
        raise ValueError("verify_escalation_packet requires public_key or public_key_file")
    sig = packet.get("packet_sig")
    if not isinstance(sig, str) or not sig.startswith("ed25519:"):
        return False
    try:
        pub_bytes = (
            load_ed25519_public_key(public_key_file, from_file=True)
            if public_key_file is not None
            else load_ed25519_public_key(public_key)  # type: ignore[arg-type]
        )
    except JournalError:
        return False
    unsigned = {k: v for k, v in packet.items() if k != "packet_sig"}
    return verify_payload_ed25519(canonical_json(unsigned).encode("utf-8"), sig, pub_bytes)


def escalate_to_human(
    blocker: str,
    progress: str,
    verification_status: str,
    *,
    task_id: str = "UNSPECIFIED",
    journal: HostJournal | None = None,
    journal_socket: str | pathlib.Path | None = None,
    signing_private_key: str | bytes | None = None,
    signing_private_key_file: str | pathlib.Path | None = None,
    out_path: str | pathlib.Path | None = None,
    raise_stop: bool = True,
) -> dict[str, Any]:
    """Immediately terminate a Builder session with zero penalty and freeze host journal."""

    if not blocker.strip() or not progress.strip() or not verification_status.strip():
        raise ValueError("blocker, progress, and verification_status must all be non-empty strings")
    if journal is not None and journal_socket is not None:
        raise ValueError("specify at most one of journal or journal_socket")
    if signing_private_key is not None and signing_private_key_file is not None:
        raise ValueError("specify at most one of signing_private_key or signing_private_key_file")

    journal_frozen = False
    journal_head: str | None = None
    journal_entries = 0
    packet_sig: str | None = None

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
        "journal_frozen": False,
        "journal_head_sha256": None,
        "journal_entries": 0,
        "owner_action_required": True,
    }

    if journal is not None:
        freeze_info = journal.freeze()
        journal_frozen = bool(freeze_info["frozen"])
        journal_head = freeze_info["chain_head_sha256"]
        journal_entries = int(freeze_info["entry_count"])
        packet["journal_frozen"] = journal_frozen
        packet["journal_head_sha256"] = journal_head
        packet["journal_entries"] = journal_entries
        if signing_private_key is None and signing_private_key_file is None and journal.signature_algorithm == "ed25519":
            packet_sig = journal.sign_bytes(canonical_json(packet).encode("utf-8"))
    elif journal_socket is not None:
        resp = send_journal_socket_request(
            journal_socket,
            {
                "op": "escalate",
                "task_id": task_id,
                "blocker": packet["blocker"],
                "progress": packet["progress"],
                "verification_status": packet["verification_status"],
                "packet_unsigned": dict(packet),
            },
        )
        if not resp.get("ok"):
            raise JournalError(
                str(resp.get("code") or "JOURNAL_SOCKET_FREEZE_FAILED"),
                str(resp.get("message") or "host journal daemon refused escalation freeze"),
            )
        freeze_info = resp.get("freeze") or {}
        packet["journal_frozen"] = bool(freeze_info.get("frozen"))
        packet["journal_head_sha256"] = freeze_info.get("chain_head_sha256")
        packet["journal_entries"] = int(freeze_info.get("entry_count") or 0)
        if isinstance(resp.get("packet_sig"), str) and resp["packet_sig"].strip():
            packet_sig = resp["packet_sig"].strip()

    if signing_private_key_file is not None:
        seed = load_ed25519_private_key(signing_private_key_file, from_file=True)
        packet_sig = sign_payload_ed25519(canonical_json(packet).encode("utf-8"), seed)
    elif signing_private_key is not None:
        seed = load_ed25519_private_key(signing_private_key)
        packet_sig = sign_payload_ed25519(canonical_json(packet).encode("utf-8"), seed)

    if packet_sig is not None:
        packet["packet_sig"] = packet_sig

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


def _read_mcp_message(stream: TextIO) -> tuple[dict[str, Any] | None, bool]:
    """Read one JSON-RPC 2.0 message supporting newline-delimited JSON or Content-Length framing."""

    while True:
        line = stream.readline()
        if line == "":
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("content-length:"):
            length = int(stripped.split(":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if hdr == "" or hdr in {"\r\n", "\n"}:
                    break
            body = stream.read(length)
            return json.loads(body), True
        return json.loads(stripped), False


def _write_mcp_message(stream: TextIO, payload: Mapping[str, Any], *, framed: bool) -> None:
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    if framed:
        raw_len = len(encoded.encode("utf-8"))
        stream.write(f"Content-Length: {raw_len}\r\n\r\n{encoded}")
    else:
        stream.write(encoded + "\n")
    stream.flush()


def run_escalation_mcp_stdio(
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    task_id: str = "UNSPECIFIED",
    journal: HostJournal | None = None,
    journal_socket: str | pathlib.Path | None = None,
    signing_private_key_file: str | pathlib.Path | None = None,
    out_path: str | pathlib.Path | None = None,
) -> int:
    """Minimal stdio MCP server exposing ``escalate_to_human(blocker, progress, verification_status)``.

    Returns ``ESCALATION_EXIT_CODE`` (2) immediately once escalation triggers so the
    host supervisor auto-stops the Builder session with zero penalty.
    """

    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    while True:
        try:
            msg, framed = _read_mcp_message(in_stream)
        except (ValueError, json.JSONDecodeError) as exc:
            _write_mcp_message(
                out_stream,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                },
                framed=False,
            )
            continue
        if msg is None:
            return 0

        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}

        if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
            continue

        if method == "initialize":
            _write_mcp_message(
                out_stream,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "oracle-gate-escalation", "version": "2.0"},
                    },
                },
                framed=framed,
            )
            continue

        if method == "tools/list":
            _write_mcp_message(
                out_stream,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": [ESCALATION_MCP_TOOL_SCHEMA]},
                },
                framed=framed,
            )
            continue

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            args = params.get("arguments") if isinstance(params.get("arguments"), Mapping) else {}
            if tool_name != "escalate_to_human":
                _write_mcp_message(
                    out_stream,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "isError": True,
                            "content": [{"type": "text", "text": f"unknown tool: {tool_name!r}"}],
                        },
                    },
                    framed=framed,
                )
                continue
            try:
                packet = escalate_to_human(
                    blocker=str(args.get("blocker") or ""),
                    progress=str(args.get("progress") or ""),
                    verification_status=str(args.get("verification_status") or ""),
                    task_id=str(args.get("task_id") or task_id),
                    journal=journal,
                    journal_socket=journal_socket,
                    signing_private_key_file=signing_private_key_file,
                    out_path=out_path,
                    raise_stop=False,
                )
            except (ValueError, JournalError, OSError) as exc:
                _write_mcp_message(
                    out_stream,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "isError": True,
                            "content": [{"type": "text", "text": f"escalation error: {exc}"}],
                        },
                    },
                    framed=framed,
                )
                continue

            _write_mcp_message(
                out_stream,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": False,
                        "content": [{"type": "text", "text": dump_json(packet)}],
                    },
                },
                framed=framed,
            )
            return ESCALATION_EXIT_CODE

        if req_id is not None:
            _write_mcp_message(
                out_stream,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                },
                framed=framed,
            )


@click.command("escalate_to_human")
@click.option("--task-id", "task_id", default=lambda: os.environ.get("ORACLE_TASK_ID", "UNSPECIFIED"), show_default=True)
@click.option("--blocker", "blocker", default=None, help="Concrete blocker description (required unless --mcp-stdio).")
@click.option("--progress", "progress", default=None, help="Verified progress completed so far (required unless --mcp-stdio).")
@click.option("--verification-status", "verification_status", default=None, help="Current verification status (required unless --mcp-stdio).")
@click.option("--journal", "journal_path", default=None, help="Optional host journal path (paired with --journal-private-key-file or --journal-key).")
@click.option("--journal-private-key-file", "journal_private_key_file", default=None, help="Host-only Ed25519 private key file.")
@click.option("--journal-key", "journal_key", default=None, help="Legacy HMAC journal signing key.")
@click.option("--journal-socket", "journal_socket", default=lambda: os.environ.get("ORACLE_JOURNAL_SOCKET"), help="Host UNIX socket path for zero-key Builder journal freeze + signing.")
@click.option("--out", "out_path", default=None, help="Optional output file path for escalation packet JSON.")
@click.option("--mcp-stdio", "mcp_stdio", is_flag=True, default=False, help="Run as minimal stdio MCP server exposing escalate_to_human.")
@click.option("--json", "as_json", is_flag=True, default=False)
def escalate_to_human_cli(
    task_id: str,
    blocker: str | None,
    progress: str | None,
    verification_status: str | None,
    journal_path: str | None,
    journal_private_key_file: str | None,
    journal_key: str | None,
    journal_socket: str | None,
    out_path: str | None,
    mcp_stdio: bool,
    as_json: bool,
) -> None:
    """Standalone VPS Builder auto-stop wrapper (emits signed packet, freezes journal, exits 2)."""

    journal_obj: HostJournal | None = None
    if journal_path and journal_socket:
        click.echo("error: specify at most one of --journal or --journal-socket", err=True)
        raise click.exceptions.Exit(1)
    if journal_path:
        try:
            journal_obj = HostJournal(
                journal_path,
                task_id=task_id,
                secret_key=journal_key,
                private_key_file=journal_private_key_file,
            )
        except (JournalError, OSError) as exc:
            click.echo(f"error: {exc}", err=True)
            raise click.exceptions.Exit(1)

    if mcp_stdio:
        rc = run_escalation_mcp_stdio(
            task_id=task_id,
            journal=journal_obj,
            journal_socket=journal_socket,
            signing_private_key_file=journal_private_key_file if journal_obj is None else None,
            out_path=out_path,
        )
        raise click.exceptions.Exit(rc)

    if not blocker or not progress or not verification_status:
        click.echo(
            "error: --blocker, --progress, and --verification-status are required unless --mcp-stdio is set",
            err=True,
        )
        raise click.exceptions.Exit(1)

    try:
        packet = escalate_to_human(
            blocker=blocker,
            progress=progress,
            verification_status=verification_status,
            task_id=task_id,
            journal=journal_obj,
            journal_socket=journal_socket,
            signing_private_key_file=journal_private_key_file if journal_obj is None else None,
            out_path=out_path,
            raise_stop=False,
        )
    except (ValueError, JournalError, OSError) as exc:
        click.echo(f"error: {exc}", err=True)
        raise click.exceptions.Exit(1)

    if as_json:
        click.echo(dump_json(packet), nl=False)
    else:
        click.echo(
            f"ESCALATED task={task_id} penalty=0 terminated=True "
            f"journal_frozen={packet['journal_frozen']} exit_code={ESCALATION_EXIT_CODE}"
        )
    raise click.exceptions.Exit(ESCALATION_EXIT_CODE)


if __name__ == "__main__":  # pragma: no cover
    escalate_to_human_cli()
