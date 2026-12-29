"""Backwards-compatible public facade for Host-Signed Journal (re-exports ``v2.journal``)."""

from __future__ import annotations

from .v2.journal import (
    HostJournal,
    JournalError,
    MUTATING_TOOL_KEYWORDS,
    SENSITIVE_GHOST_EDIT_PATTERNS,
    SignerFn,
    VerifierFn,
    assert_journal_outside_sandbox,
    detect_reverted_ghost_edits,
    entry_sha256,
    is_sensitive_path,
    normalize_relpath,
    parse_journal_key_hex,
    sign_entry_hmac,
    snapshot_file_hash,
    verify_entry_hmac,
    verify_journal,
    verify_v2_wire_journal,
)

__all__ = [
    "HostJournal",
    "JournalError",
    "MUTATING_TOOL_KEYWORDS",
    "SENSITIVE_GHOST_EDIT_PATTERNS",
    "SignerFn",
    "VerifierFn",
    "assert_journal_outside_sandbox",
    "detect_reverted_ghost_edits",
    "entry_sha256",
    "is_sensitive_path",
    "normalize_relpath",
    "parse_journal_key_hex",
    "sign_entry_hmac",
    "snapshot_file_hash",
    "verify_entry_hmac",
    "verify_journal",
    "verify_v2_wire_journal",
]
