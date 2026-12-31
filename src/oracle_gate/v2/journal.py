"""Unified Host-Signed Cumulative Tool-Call & File-Hash Journal (SPEC-V2.md §4, REQ-06).

Unifies SPEC §4 (`host_sig` + `genesis`) and v2 wire (`entry_sha256` + `host_signature` +
`"0"*64`) journal verification around a single chain/HMAC & ghost-revert engine.
"""

from __future__ import annotations

import base64
import datetime as _dt
import hashlib
import hmac
import json
import os
import pathlib
import re
import socket
import subprocess
import tempfile
import threading
import uuid
from typing import Any, Callable, Mapping, Sequence

import pathspec

from ..ed25519_verify import ed25519_verify, parse_ed25519_public_key
from ..locked_paths import SAFE_GIT_FLAGS
from ..owner_waiver import (
    ed25519_public_key_from_private,
    ed25519_sign,
    generate_owner_keypair,
)
from ..v2_schemas import FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES, validate_v2_schema
from ..yaml_io import (
    StrictLoadError,
    canonical_json,
    canonical_sha256,
    load_json_text,
    sha256_bytes,
)

SENSITIVE_GHOST_EDIT_PATTERNS: tuple[str, ...] = (
    "tests/**",
    "**/*_test.*",
    "**/*.test.*",
    "**/*.spec.*",
    "**/fixtures/**",
    "**/conftest.py",
    "**/sitecustomize.py",
    "**/usercustomize.py",
    "**/*.pth",
    ".github/**",
    "**/Dockerfile*",
    "**/Containerfile*",
    "INVARIANT_REQUIREMENTS.md",
    "SPEC-V2.md",
    "SPEC.md",
    "check-scope.py",
    "oracle.config.yaml",
    "pytest.ini",
    "pyproject.toml",
    "**/*.env*",
    "**/*secret*",
    "**/*credential*",
)

_SENSITIVE_SPEC = pathspec.PathSpec.from_lines("gitwildmatch", SENSITIVE_GHOST_EDIT_PATTERNS)

MUTATING_TOOL_KEYWORDS: tuple[str, ...] = (
    "edit", "write", "patch", "modify", "replace", "delete", "remove", "rm",
    "mv", "cp", "revert", "checkout", "restore", "reset", "sed", "apply",
    "create", "touch", "append", "truncate",
)


class JournalError(RuntimeError):
    """Typed error raised on journal boundary or integrity failures."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


SignerFn = Callable[[bytes], str]
VerifierFn = Callable[[bytes, str], bool]


def _utc_now() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _normalize_key(secret_key: str | bytes) -> bytes:
    if isinstance(secret_key, bytes):
        if not secret_key:
            raise JournalError("EMPTY_SIGNING_KEY", "journal signing key must not be empty")
        return secret_key
    encoded = secret_key.encode("utf-8")
    if not encoded:
        raise JournalError("EMPTY_SIGNING_KEY", "journal signing key must not be empty")
    return encoded


def _entry_signing_payload(entry: Mapping[str, Any]) -> bytes:
    unsigned = {k: v for k, v in entry.items() if k != "host_sig"}
    return canonical_json(unsigned).encode("utf-8")


_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SAFE_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_PKCS8_ED25519_DER_PREFIX = bytes.fromhex("302e020100300506032b657004220420")
_SPKI_ED25519_DER_PREFIX = bytes.fromhex("302a300506032b6570032100")


def _decode_pem_der(text: str, expected_header: str) -> bytes | None:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if (
        len(lines) >= 3
        and lines[0] == f"-----BEGIN {expected_header}-----"
        and lines[-1] == f"-----END {expected_header}-----"
    ):
        try:
            return base64.b64decode("".join(lines[1:-1]), validate=True)
        except Exception:
            return None
    return None


def load_ed25519_private_key(
    key_or_path: str | bytes | pathlib.Path,
    *,
    from_file: bool = False,
) -> bytes:
    """Parse a 32-byte Ed25519 private seed from ``ed25519-priv:<hex>``, hex, raw bytes, or PKCS8 PEM."""

    raw_val: str | bytes
    if from_file or isinstance(key_or_path, pathlib.Path):
        p = pathlib.Path(key_or_path)
        if not p.is_file():
            raise JournalError("INVALID_PRIVATE_KEY", f"Ed25519 private key file not found: {p}")
        raw_val = p.read_text(encoding="utf-8").strip()
    else:
        raw_val = key_or_path

    if isinstance(raw_val, (bytes, bytearray)):
        raw_bytes = bytes(raw_val)
        if len(raw_bytes) == 32:
            return raw_bytes
        if len(raw_bytes) == 48 and raw_bytes.startswith(_PKCS8_ED25519_DER_PREFIX):
            return raw_bytes[16:]
        try:
            raw_val = raw_bytes.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise JournalError("INVALID_PRIVATE_KEY", "Ed25519 private key bytes must be 32 bytes") from exc

    if not isinstance(raw_val, str) or not raw_val.strip():
        raise JournalError("INVALID_PRIVATE_KEY", "Ed25519 private key must not be empty")
    text = raw_val.strip()
    der = _decode_pem_der(text, "PRIVATE KEY")
    if der is not None:
        if len(der) == 48 and der.startswith(_PKCS8_ED25519_DER_PREFIX):
            return der[16:]
        raise JournalError("INVALID_PRIVATE_KEY", "PEM private key is not an RFC 8410 Ed25519 PKCS8 key")
    if text.startswith("ed25519-priv:"):
        text = text[len("ed25519-priv:") :].strip()
    if _HEX64_RE.fullmatch(text):
        return bytes.fromhex(text)
    raise JournalError(
        "INVALID_PRIVATE_KEY",
        "Ed25519 private key must be ed25519-priv:<64-hex>, 64-hex, 32 raw bytes, or PKCS8 PEM",
    )


def load_ed25519_public_key(
    key_or_path: str | bytes | pathlib.Path,
    *,
    from_file: bool = False,
) -> bytes:
    """Parse a 32-byte Ed25519 public key from ``ed25519:<hex|b64>``, hex, base64, raw bytes, or SPKI PEM."""

    raw_val: str | bytes
    if from_file or isinstance(key_or_path, pathlib.Path):
        p = pathlib.Path(key_or_path)
        if not p.is_file():
            raise JournalError("INVALID_PUBLIC_KEY", f"Ed25519 public key file not found: {p}")
        raw_val = p.read_text(encoding="utf-8").strip()
    else:
        raw_val = key_or_path

    if isinstance(raw_val, (bytes, bytearray)):
        raw_bytes = bytes(raw_val)
        if len(raw_bytes) == 32:
            return raw_bytes
        if len(raw_bytes) == 44 and raw_bytes.startswith(_SPKI_ED25519_DER_PREFIX):
            return raw_bytes[12:]
        try:
            raw_val = raw_bytes.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise JournalError("INVALID_PUBLIC_KEY", "Ed25519 public key bytes must be 32 bytes") from exc

    if isinstance(raw_val, str):
        der = _decode_pem_der(raw_val, "PUBLIC KEY")
        if der is not None:
            if len(der) == 44 and der.startswith(_SPKI_ED25519_DER_PREFIX):
                return der[12:]
            raise JournalError("INVALID_PUBLIC_KEY", "PEM public key is not an RFC 8410 Ed25519 SPKI key")

    parsed = parse_ed25519_public_key(raw_val)
    if parsed is None:
        raise JournalError(
            "INVALID_PUBLIC_KEY",
            "Ed25519 public key must be ed25519:<64-hex|b64>, 32 raw bytes, or SPKI PEM",
        )
    return parsed


def generate_journal_keypair() -> tuple[str, str]:
    """Generate a fresh Ed25519 keypair ``(private_key_str, public_key_str)`` for host journaling."""

    return generate_owner_keypair()


def write_journal_keypair(
    private_key_out: str | pathlib.Path,
    public_key_out: str | pathlib.Path,
    *,
    force: bool = False,
) -> dict[str, str]:
    """Generate and persist an Ed25519 journal keypair (private key chmod 0600 on POSIX)."""

    priv_path = pathlib.Path(private_key_out)
    pub_path = pathlib.Path(public_key_out)
    if not force:
        existing = [str(p) for p in (priv_path, pub_path) if p.exists()]
        if existing:
            raise JournalError(
                "KEY_FILE_EXISTS",
                f"refusing to overwrite existing key file(s) without force: {', '.join(existing)}",
            )

    priv_str, pub_str = generate_journal_keypair()
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    pub_path.parent.mkdir(parents=True, exist_ok=True)

    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(priv_path), flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(priv_str + "\n")
    finally:
        if os.name == "posix":
            try:
                os.chmod(priv_path, 0o600)
            except OSError:
                pass

    pub_path.write_text(pub_str + "\n", encoding="utf-8", newline="\n")
    if os.name == "posix":
        try:
            os.chmod(pub_path, 0o644)
        except OSError:
            pass

    return {
        "algorithm": "ed25519",
        "public_key": pub_str,
        "private_key_file": str(priv_path),
        "public_key_file": str(pub_path),
    }


def sign_payload_ed25519(payload: bytes, private_key: str | bytes) -> str:
    """Sign arbitrary canonical payload bytes with Ed25519 returning ``ed25519:<128-hex>``."""

    seed = load_ed25519_private_key(private_key)
    return ed25519_sign(seed, payload)


def verify_payload_ed25519(payload: bytes, signature: str, public_key: str | bytes) -> bool:
    """Verify an ``ed25519:`` signature strictly (never falls back to HMAC)."""

    if not isinstance(signature, str) or not signature.startswith("ed25519:"):
        return False
    try:
        pub_bytes = load_ed25519_public_key(public_key)
    except JournalError:
        return False
    return ed25519_verify(pub_bytes, payload, signature)


def sign_entry_ed25519(entry: Mapping[str, Any], private_key: str | bytes) -> str:
    """Sign a journal entry with Ed25519 (``ed25519:<128-hex>``)."""

    return sign_payload_ed25519(_entry_signing_payload(entry), private_key)


def verify_entry_ed25519(entry: Mapping[str, Any], public_key: str | bytes) -> bool:
    """Verify a journal entry's ``ed25519:`` host signature (rejects HMAC downgrade)."""

    sig = entry.get("host_sig")
    if not isinstance(sig, str) or not sig.startswith("ed25519:"):
        return False
    return verify_payload_ed25519(_entry_signing_payload(entry), sig, public_key)


def sign_entry_hmac(entry: Mapping[str, Any], secret_key: str | bytes) -> str:
    key = _normalize_key(secret_key)
    digest = hmac.new(key, _entry_signing_payload(entry), hashlib.sha256).hexdigest()
    return f"hmac-sha256:{digest}"


def verify_entry_hmac(entry: Mapping[str, Any], secret_key: str | bytes) -> bool:
    sig = entry.get("host_sig")
    if not isinstance(sig, str) or not sig.startswith("hmac-sha256:"):
        return False
    return hmac.compare_digest(sig, sign_entry_hmac(entry, secret_key))


def entry_sha256(entry: Mapping[str, Any]) -> str:
    return canonical_sha256(dict(entry))


def normalize_relpath(path: str) -> str:
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def is_sensitive_path(rel_path: str) -> bool:
    return _SENSITIVE_SPEC.match_file(normalize_relpath(rel_path))


def assert_journal_outside_sandbox(
    journal_path: str | pathlib.Path,
    sandbox_dir: str | pathlib.Path,
) -> None:
    """Fail closed if the journal file resides inside the untrusted Builder sandbox."""

    j_abs = pathlib.Path(journal_path).absolute()
    j_real = pathlib.Path(journal_path).resolve()
    s_real = pathlib.Path(sandbox_dir).resolve()
    for probe in (j_abs, j_real):
        if probe == s_real or s_real in probe.parents:
            raise JournalError(
                "JOURNAL_INSIDE_SANDBOX",
                f"journal path {journal_path} MUST reside outside Builder sandbox {sandbox_dir}",
            )


def snapshot_file_hash(root: str | pathlib.Path, rel_path: str) -> str | None:
    target = pathlib.Path(root) / rel_path
    return sha256_bytes(target.read_bytes()) if target.is_file() else None


class HostJournal:
    """Append-only host-side cumulative tool-call & file-hash journal writer."""

    def __init__(
        self,
        journal_path: str | pathlib.Path,
        *,
        task_id: str,
        secret_key: str | bytes | None = None,
        private_key: str | bytes | None = None,
        private_key_file: str | pathlib.Path | None = None,
        signer: SignerFn | None = None,
        sandbox_dir: str | pathlib.Path | None = None,
        session_id: str | None = None,
    ) -> None:
        if private_key is not None and private_key_file is not None:
            raise JournalError(
                "AMBIGUOUS_SIGNER",
                "specify at most one of private_key or private_key_file",
            )
        has_ed25519 = private_key is not None or private_key_file is not None
        modes_configured = int(secret_key is not None) + int(has_ed25519) + int(signer is not None)
        if modes_configured == 0:
            raise JournalError(
                "MISSING_SIGNER",
                "HostJournal requires private_key/private_key_file (Ed25519), secret_key (HMAC-SHA256), or signer",
            )
        if modes_configured > 1:
            raise JournalError(
                "AMBIGUOUS_SIGNER",
                "HostJournal accepts only one signing mode (Ed25519, HMAC-SHA256, or custom signer)",
            )
        self.path = pathlib.Path(journal_path)
        if sandbox_dir is not None:
            assert_journal_outside_sandbox(self.path, sandbox_dir)
        self.task_id = task_id
        self._explicit_session_id = session_id is not None
        self.session_id = session_id or str(uuid.uuid4())
        self._secret_key = _normalize_key(secret_key) if secret_key is not None else None
        self._ed25519_private_key: bytes | None = None
        if private_key_file is not None:
            self._ed25519_private_key = load_ed25519_private_key(private_key_file, from_file=True)
        elif private_key is not None:
            self._ed25519_private_key = load_ed25519_private_key(private_key)
        self._signer = signer
        self._frozen = False
        self._seq = 0
        self._last_attempt = 1
        self._prev_hash = "genesis"

        if self.path.is_file():
            self._resume_from_disk()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def _resume_from_disk(self) -> None:
        lines = [line for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            return
        last = load_json_text(lines[-1])
        if not isinstance(last, dict):
            raise JournalError("CORRUPT_JOURNAL", "last journal entry is not a JSON object")
        self._seq = int(last["seq"])
        self._last_attempt = int(last["attempt_no"])
        self._prev_hash = entry_sha256(last)
        if not self._explicit_session_id and isinstance(last.get("session_id"), str):
            self.session_id = last["session_id"]

    @property
    def signature_algorithm(self) -> str:
        if self._ed25519_private_key is not None:
            return "ed25519"
        if self._signer is not None:
            return "custom"
        return "hmac-sha256"

    @property
    def public_key(self) -> str | None:
        if self._ed25519_private_key is None:
            return None
        return ed25519_public_key_from_private(self._ed25519_private_key)

    def sign_bytes(self, payload: bytes) -> str:
        """Sign canonical bytes using the journal's configured host signing key."""

        if self._ed25519_private_key is not None:
            return sign_payload_ed25519(payload, self._ed25519_private_key)
        if self._signer is not None:
            return self._signer(payload)
        assert self._secret_key is not None
        digest = hmac.new(self._secret_key, payload, hashlib.sha256).hexdigest()
        return f"hmac-sha256:{digest}"

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def head_sha256(self) -> str:
        return self._prev_hash

    @property
    def entry_count(self) -> int:
        return self._seq

    def freeze(self) -> dict[str, Any]:
        self._frozen = True
        return {
            "frozen": True,
            "task_id": self.task_id,
            "session_id": self.session_id,
            "entry_count": self._seq,
            "chain_head_sha256": self._prev_hash,
            "journal_path": str(self.path),
            "signature_algorithm": self.signature_algorithm,
        }

    def append(
        self,
        *,
        attempt_no: int,
        tool: str,
        args: Any,
        exit_code: int,
        cwd: str = ".",
        tree_hash: str | None = None,
        file_hashes: Sequence[Mapping[str, Any]] = (),
        ts_utc: str | None = None,
    ) -> dict[str, Any]:
        if self._frozen:
            raise JournalError("JOURNAL_FROZEN", "cannot append to a frozen host journal")
        if attempt_no < self._last_attempt:
            raise JournalError("ATTEMPT_REGRESSION", f"attempt_no {attempt_no} cannot decrease below {self._last_attempt}")

        self._seq += 1
        self._last_attempt = attempt_no
        normalized_files = [
            {
                "path": normalize_relpath(str(item["path"])),
                "before_sha256": item.get("before_sha256"),
                "after_sha256": item.get("after_sha256"),
            }
            for item in file_hashes
        ]
        args_hash = (
            args
            if isinstance(args, str) and len(args) == 64 and all(c in "0123456789abcdef" for c in args)
            else canonical_sha256(args)
        )
        entry: dict[str, Any] = {
            "schema_version": "2.0",
            "session_id": self.session_id,
            "task_id": self.task_id,
            "attempt_no": attempt_no,
            "seq": self._seq,
            "ts_utc": ts_utc or _utc_now(),
            "tool": tool,
            "args_sha256": args_hash,
            "exit_code": int(exit_code),
            "cwd": cwd,
            "tree_hash": tree_hash,
            "file_hashes": normalized_files,
            "prev_entry_sha256": self._prev_hash,
            "host_sig": "",
        }
        if self._ed25519_private_key is not None:
            entry["host_sig"] = sign_entry_ed25519(entry, self._ed25519_private_key)
        elif self._signer is not None:
            entry["host_sig"] = self._signer(_entry_signing_payload(entry))
        else:
            assert self._secret_key is not None
            entry["host_sig"] = sign_entry_hmac(entry, self._secret_key)

        validation = validate_v2_schema("journal-entry", entry)
        if not validation["valid"]:
            self._seq -= 1
            raise JournalError("INVALID_JOURNAL_ENTRY", "; ".join(err["message"] for err in validation["errors"]))

        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(canonical_json(entry) + "\n")

        self._prev_hash = entry_sha256(entry)
        return entry


def _git_diff_paths(repo_dir: str | pathlib.Path, base_sha: str, head_sha: str) -> set[str]:
    proc = subprocess.run(
        ["git", *SAFE_GIT_FLAGS, "-C", str(repo_dir), "diff", "--name-only", f"{base_sha}..{head_sha}"],
        capture_output=True, text=True, timeout=15, check=False,
    )
    if proc.returncode != 0:
        raise JournalError("GIT_DIFF_FAILED", f"git diff {base_sha}..{head_sha} failed: {proc.stderr.strip()}")
    return {normalize_relpath(line) for line in proc.stdout.splitlines() if line.strip()}


def _git_blob_sha256(repo_dir: str | pathlib.Path, commit_sha: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", *SAFE_GIT_FLAGS, "-C", str(repo_dir), "show", f"{commit_sha}:{rel_path}"],
        capture_output=True, timeout=15, check=False,
    )
    return sha256_bytes(proc.stdout) if proc.returncode == 0 else None


def _extract_entry_file_events(obj: Mapping[str, Any]) -> list[tuple[str, str | None, str | None, bool]]:
    """Extract ``(relpath, before_sha, after_sha, is_mutating_hint)`` tuples from any journal entry shape."""

    events: list[tuple[str, str | None, str | None, bool]] = []
    tool = str(obj.get("tool") or obj.get("action") or obj.get("op") or "").lower()
    is_mut_tool = any(kw in tool for kw in MUTATING_TOOL_KEYWORDS)

    for fh_key in ("file_hashes", "file_snapshots", "hashes"):
        fh = obj.get(fh_key)
        if isinstance(fh, list):
            for item in fh:
                if isinstance(item, Mapping) and item.get("path"):
                    rel = normalize_relpath(str(item["path"]))
                    has_before = any(k in item for k in ("before_sha256", "before", "old_sha256"))
                    before = item.get("before_sha256") if "before_sha256" in item else item.get("before", item.get("old_sha256"))
                    after = item.get("after_sha256") if "after_sha256" in item else item.get("after", item.get("new_sha256", item.get("sha256")))
                    events.append((rel, before if has_before else "__SNAPSHOT__", after, bool(is_mut_tool or (has_before and before != after))))
        elif isinstance(fh, Mapping):
            for raw_p, val in fh.items():
                rel = normalize_relpath(str(raw_p))
                if isinstance(val, Mapping):
                    has_before = any(k in val for k in ("before_sha256", "before", "old_sha256"))
                    before = val.get("before_sha256", val.get("before", val.get("old_sha256")))
                    after = val.get("after_sha256", val.get("after", val.get("new_sha256", val.get("sha256"))))
                    events.append((rel, before if has_before else "__SNAPSHOT__", after, bool(is_mut_tool or (has_before and before != after))))
                elif isinstance(val, str) or val is None:
                    events.append((rel, "__SNAPSHOT__", val, True))

    for key in ("files_touched", "modified_files", "changed_files", "files", "mutated_files", "reverted_files"):
        raw_list = obj.get(key)
        if not isinstance(raw_list, list):
            continue
        for item in raw_list:
            if isinstance(item, str) and item.strip():
                events.append((normalize_relpath(item), None, None, is_mut_tool or key != "files"))
            elif isinstance(item, Mapping) and (item.get("path") or item.get("file")):
                rel = normalize_relpath(str(item.get("path") or item.get("file")))
                before = item.get("before_sha256", item.get("before", item.get("old_sha256")))
                after = item.get("after_sha256", item.get("after", item.get("new_sha256", item.get("sha256"))))
                events.append((rel, before, after, True))

    top_path = obj.get("path") or obj.get("file_path") or obj.get("target_path")
    if not top_path and isinstance(obj.get("args"), Mapping):
        args_m = obj["args"]
        top_path = args_m.get("path") or args_m.get("file_path") or args_m.get("target_path") or args_m.get("file")
    if isinstance(top_path, str) and top_path.strip() and not events:
        before = obj.get("before_sha256", obj.get("before", obj.get("old_sha256")))
        after = obj.get("after_sha256", obj.get("after", obj.get("new_sha256", obj.get("sha256"))))
        if is_mut_tool or before is not None or after is not None:
            events.append((normalize_relpath(top_path), before, after, is_mut_tool or (before != after)))
    return events


def parse_journal_key_hex(raw_key: str | pathlib.Path) -> bytes:
    """Resolve a hex HMAC key from either a file path or a raw hex string."""

    if isinstance(raw_key, pathlib.Path) or (isinstance(raw_key, str) and pathlib.Path(raw_key).is_file()):
        content = pathlib.Path(raw_key).read_text(encoding="utf-8").strip()
        if content.startswith("{"):
            parsed = load_json_text(content)
            text = (
                str(parsed.get("key_hex") or parsed.get("hmac_key_hex") or parsed.get("secret_key") or parsed.get("key") or "").strip()
                if isinstance(parsed, dict)
                else content
            )
        elif ":" in content and "\n" not in content and not all(c in "0123456789abcdefABCDEF" for c in content):
            text = content.split(":", 1)[1].strip().strip("\"'")
        else:
            text = content.splitlines()[0].strip()
    else:
        text = str(raw_key).strip()
    try:
        key_bytes = bytes.fromhex(text)
    except ValueError as exc:
        raise JournalError("INVALID_HEX_KEY", f"journal key is not valid hex: {exc}") from exc
    if not key_bytes:
        raise JournalError("EMPTY_SIGNING_KEY", "journal hex key is empty")
    return key_bytes


def detect_reverted_ghost_edits(
    *,
    mutation_history: Mapping[str, Sequence[Mapping[str, Any]]],
    repo_dir: str | pathlib.Path | None = None,
    base_sha: str | None = None,
    head_sha: str | None = None,
    committed_diff_paths: Sequence[str] | None = None,
    base_file_hashes: Mapping[str, str | None] | None = None,
    head_file_hashes: Mapping[str, str | None] | None = None,
    seen_hashes_by_path: Mapping[str, Sequence[str | None]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Single shared cumulative ghost-edit reconciler against ``git diff base..head``."""

    diff_set: set[str] | None = None
    if committed_diff_paths is not None:
        diff_set = {normalize_relpath(p) for p in committed_diff_paths}
    elif repo_dir is not None and base_sha and head_sha:
        diff_set = _git_diff_paths(repo_dir, base_sha, head_sha)

    ghost_edits: list[dict[str, Any]] = []
    sensitive_ghost_edits: list[dict[str, Any]] = []
    intermediate_mutations: list[dict[str, Any]] = []

    for rel_path in sorted(mutation_history):
        events = list(mutation_history[rel_path])
        if not events:
            continue
        first_before = events[0].get("before_sha256")
        last_after = events[-1].get("after_sha256")
        attempts = sorted({int(e.get("attempt_no", 1) or 1) for e in events})
        sensitive = is_sensitive_path(rel_path)

        base_hash: str | None = first_before
        if base_file_hashes is not None and rel_path in base_file_hashes:
            base_hash = base_file_hashes[rel_path]
        elif repo_dir is not None and base_sha:
            base_hash = _git_blob_sha256(repo_dir, base_sha, rel_path)

        head_hash: str | None = last_after
        if head_file_hashes is not None and rel_path in head_file_hashes:
            head_hash = head_file_hashes[rel_path]
        elif repo_dir is not None and head_sha:
            head_hash = _git_blob_sha256(repo_dir, head_sha, rel_path)

        if seen_hashes_by_path is not None:
            hashes = [h for h in seen_hashes_by_path.get(rel_path, ()) if h is not None]
            explicit_diff = any(
                (not e.get("is_snapshot")) and (e.get("before_sha256") != e.get("after_sha256"))
                for e in events
                if (not e.get("is_snapshot")) and (e.get("before_sha256") is not None or e.get("after_sha256") is not None)
            )
            genuinely_mutated = (
                explicit_diff
                or (base_hash is not None and any(h != base_hash for h in hashes))
                or len(set(hashes)) >= 2
                or (not hashes and any(not e.get("is_snapshot") for e in events))
            )
            if not genuinely_mutated:
                continue
        else:
            hashes = [e.get("after_sha256") for e in events if e.get("after_sha256") is not None]

        reverted = False
        if diff_set is not None and rel_path not in diff_set:
            reverted = True
        elif head_hash == base_hash and (
            any(e.get("after_sha256") != base_hash for e in events)
            or (base_hash is not None and any(h != base_hash for h in hashes))
        ):
            reverted = True
        elif (
            first_before is not None
            and last_after == first_before
            and any(e.get("after_sha256") != first_before for e in events)
        ):
            reverted = True

        if reverted:
            record = {
                "path": rel_path,
                "attempts": attempts,
                "mutation_count": len(events),
                "sensitive": sensitive,
                "base_sha256": base_hash,
                "final_sha256": head_hash,
                "intermediate_hashes": [e.get("after_sha256") for e in events],
            }
            ghost_edits.append(record)
            if sensitive:
                sensitive_ghost_edits.append(record)
        elif len(events) > 1:
            intermediate_mutations.append(
                {
                    "path": rel_path,
                    "attempts": attempts,
                    "mutation_count": len(events),
                    "sensitive": sensitive,
                    "final_sha256": head_hash,
                }
            )

    return {
        "ghost_edits": ghost_edits,
        "sensitive_ghost_edits": sensitive_ghost_edits,
        "intermediate_mutations": intermediate_mutations,
    }


def verify_journal(
    journal_path: str | pathlib.Path,
    *,
    secret_key: str | bytes | None = None,
    public_key: str | bytes | None = None,
    public_key_file: str | pathlib.Path | None = None,
    verifier: VerifierFn | None = None,
    expected_task_id: str | None = None,
    expected_tree_hash: str | None = None,
    repo_dir: str | pathlib.Path | None = None,
    base_sha: str | None = None,
    head_sha: str | None = None,
    committed_diff_paths: Sequence[str] | None = None,
    base_file_hashes: Mapping[str, str | None] | None = None,
    head_file_hashes: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Verify SPEC §4 Ed25519/HMAC cumulative journal integrity and flag reverted ghost edits.

    When an Ed25519 public key is supplied, HMAC signatures are strictly rejected
    with ``SIGNATURE_ALGORITHM_DOWNGRADE`` (never downgraded to HMAC).
    """

    if public_key is not None and public_key_file is not None:
        raise JournalError(
            "AMBIGUOUS_VERIFIER",
            "specify at most one of public_key or public_key_file",
        )
    has_ed25519 = public_key is not None or public_key_file is not None
    modes_configured = int(secret_key is not None) + int(has_ed25519) + int(verifier is not None)
    if modes_configured == 0:
        raise JournalError(
            "MISSING_VERIFIER",
            "verify_journal requires public_key/public_key_file (Ed25519), secret_key (HMAC-SHA256), or verifier",
        )
    if modes_configured > 1:
        raise JournalError(
            "AMBIGUOUS_VERIFIER",
            "verify_journal accepts only one verification mode (no Ed25519-to-HMAC fallback allowed)",
        )

    ed25519_pub_bytes: bytes | None = None
    if public_key_file is not None:
        ed25519_pub_bytes = load_ed25519_public_key(public_key_file, from_file=True)
    elif public_key is not None:
        ed25519_pub_bytes = load_ed25519_public_key(public_key)

    sig_alg = "ed25519" if ed25519_pub_bytes is not None else ("custom" if verifier is not None else "hmac-sha256")

    path = pathlib.Path(journal_path)
    violations: list[dict[str, Any]] = []
    if not path.is_file():
        return {
            "valid": False, "entry_count": 0, "attempts": [], "chain_head_sha256": None,
            "signature_algorithm": sig_alg,
            "violations": [{"code": "JOURNAL_MISSING", "line": 0, "message": f"journal file {path} not found"}],
            "ghost_edits": [], "sensitive_ghost_edits": [], "intermediate_mutations": [],
        }

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    entries: list[dict[str, Any]] = []
    expected_prev = "genesis"
    expected_seq = 1
    last_attempt = 1
    seen_attempts: set[int] = set()
    last_known_file_hash: dict[str, str | None] = {}
    mutation_history: dict[str, list[dict[str, Any]]] = {}

    for line_no, raw_line in enumerate(raw_lines, start=1):
        if not raw_line.strip():
            violations.append({"code": "BLANK_JOURNAL_LINE", "line": line_no, "message": "unexpected blank line in append-only journal"})
            continue
        try:
            obj = load_json_text(raw_line)
        except StrictLoadError as exc:
            violations.append({"code": "MALFORMED_JOURNAL_JSON", "line": line_no, "message": str(exc)})
            continue
        if not isinstance(obj, dict):
            violations.append({"code": "INVALID_JOURNAL_SCHEMA", "line": line_no, "message": "journal line must be a JSON object"})
            continue

        schema_res = validate_v2_schema("journal-entry", obj)
        if not schema_res["valid"]:
            violations.append({"code": "INVALID_JOURNAL_SCHEMA", "line": line_no, "message": "; ".join(err["message"] for err in schema_res["errors"])})
            continue

        if expected_task_id is not None and obj["task_id"] != expected_task_id:
            violations.append({"code": "TASK_ID_MISMATCH", "line": line_no, "message": f"entry task_id {obj['task_id']!r} != expected {expected_task_id!r}"})
        if obj["seq"] != expected_seq:
            violations.append({"code": "SEQUENCE_DISCONTINUITY", "line": line_no, "message": f"expected seq {expected_seq}, got {obj['seq']}"})
        expected_seq = obj["seq"] + 1
        if obj["attempt_no"] < last_attempt:
            violations.append({"code": "ATTEMPT_ORDER_VIOLATION", "line": line_no, "message": f"attempt_no {obj['attempt_no']} < previous {last_attempt}"})
        last_attempt = max(last_attempt, obj["attempt_no"])
        seen_attempts.add(obj["attempt_no"])

        if obj["prev_entry_sha256"] != expected_prev:
            violations.append({"code": "HASH_CHAIN_BROKEN", "line": line_no, "message": f"prev_entry_sha256 mismatch at seq {obj['seq']}"})

        raw_sig = obj.get("host_sig")
        if ed25519_pub_bytes is not None:
            if isinstance(raw_sig, str) and raw_sig.startswith("hmac-sha256:"):
                violations.append(
                    {
                        "code": "SIGNATURE_ALGORITHM_DOWNGRADE",
                        "line": line_no,
                        "message": f"HMAC signature rejected at seq {obj['seq']}: Ed25519 verification forbids HMAC downgrade",
                    }
                )
            elif not verify_entry_ed25519(obj, ed25519_pub_bytes):
                violations.append(
                    {
                        "code": "INVALID_HOST_SIGNATURE",
                        "line": line_no,
                        "message": f"Ed25519 host_sig verification failed at seq {obj['seq']}",
                    }
                )
        else:
            sig_ok = (
                verifier(_entry_signing_payload(obj), obj["host_sig"])
                if verifier is not None
                else verify_entry_hmac(obj, secret_key)  # type: ignore[arg-type]
            )
            if not sig_ok:
                violations.append(
                    {
                        "code": "INVALID_HOST_SIGNATURE",
                        "line": line_no,
                        "message": f"host_sig verification failed at seq {obj['seq']}",
                    }
                )

        for fh in obj["file_hashes"]:
            rel = normalize_relpath(fh["path"])
            before_h = fh["before_sha256"]
            after_h = fh["after_sha256"]
            if rel in last_known_file_hash and last_known_file_hash[rel] != before_h:
                violations.append(
                    {
                        "code": "UNLOGGED_FILE_MUTATION",
                        "line": line_no,
                        "path": rel,
                        "message": f"file {rel!r} changed out-of-band between journal entries (expected before_sha256={last_known_file_hash[rel]}, got {before_h})",
                    }
                )
            last_known_file_hash[rel] = after_h
            if before_h != after_h:
                mutation_history.setdefault(rel, []).append(
                    {"seq": obj["seq"], "attempt_no": obj["attempt_no"], "tool": obj["tool"], "before_sha256": before_h, "after_sha256": after_h}
                )

        expected_prev = entry_sha256(obj)
        entries.append(obj)

    if not entries:
        violations.append({"code": "EMPTY_JOURNAL", "line": 0, "message": "journal contains zero valid entries"})

    if expected_tree_hash is not None and entries:
        recorded_trees = [e["tree_hash"] for e in entries if e.get("tree_hash")]
        if not recorded_trees or recorded_trees[-1] != expected_tree_hash:
            violations.append(
                {
                    "code": "TREE_HASH_MISMATCH",
                    "line": len(entries),
                    "message": f"journal final tree_hash {recorded_trees[-1] if recorded_trees else None!r} != expected {expected_tree_hash!r}",
                }
            )

    ghost_report = detect_reverted_ghost_edits(
        mutation_history=mutation_history,
        repo_dir=repo_dir,
        base_sha=base_sha,
        head_sha=head_sha,
        committed_diff_paths=committed_diff_paths,
        base_file_hashes=base_file_hashes,
        head_file_hashes=head_file_hashes,
    )
    for ghost in ghost_report["ghost_edits"]:
        violations.append(
            {
                "code": "REVERTED_GHOST_EDIT_SENSITIVE" if ghost["sensitive"] else "REVERTED_GHOST_EDIT",
                "path": ghost["path"],
                "attempts": ghost["attempts"],
                "message": f"file {ghost['path']!r} was mutated during attempt(s) {ghost['attempts']} and reverted before commit",
            }
        )

    return {
        "valid": not violations,
        "entry_count": len(entries),
        "attempts": sorted(seen_attempts),
        "chain_head_sha256": expected_prev if entries else None,
        "signature_algorithm": sig_alg,
        "violations": violations,
        "ghost_edits": ghost_report["ghost_edits"],
        "sensitive_ghost_edits": ghost_report["sensitive_ghost_edits"],
        "intermediate_mutations": ghost_report["intermediate_mutations"],
    }


def verify_v2_wire_journal(
    journal_path: str | pathlib.Path,
    *,
    key_hex_or_path: str | pathlib.Path,
    repo_dir: str | pathlib.Path | None = None,
    base_sha: str | None = None,
    head_sha: str | None = None,
    committed_diff_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify v2 wire-protocol journal HMAC chain and detect ``GHOST_REVERT`` via shared reconciler."""

    flags: set[str] = set()
    chain_valid = True
    signature_valid = True

    try:
        key_bytes = parse_journal_key_hex(key_hex_or_path)
    except JournalError:
        return {"verdict": "RED", "chain_valid": False, "signature_valid": False, "flags": ["SIGNATURE_INVALID"], "flagged_paths": []}

    path = pathlib.Path(journal_path)
    if not path.is_file():
        return {"verdict": "RED", "chain_valid": False, "signature_valid": False, "flags": ["JOURNAL_MISSING"], "flagged_paths": []}

    raw_lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_lines:
        return {"verdict": "RED", "chain_valid": False, "signature_valid": False, "flags": ["EMPTY_JOURNAL"], "flagged_paths": []}

    expected_seq = 1
    expected_prev = "0" * 64
    mutated_events: dict[str, list[dict[str, Any]]] = {}
    seen_hashes_by_path: dict[str, list[str | None]] = {}

    for line_no, raw_line in enumerate(raw_lines, start=1):
        try:
            obj = load_json_text(raw_line)
        except StrictLoadError:
            chain_valid = signature_valid = False
            flags.add("MALFORMED_JOURNAL_JSON")
            continue
        if not isinstance(obj, dict):
            chain_valid = signature_valid = False
            flags.add("MALFORMED_JOURNAL_JSON")
            continue

        seq = obj.get("seq")
        if not isinstance(seq, int) or seq != expected_seq:
            chain_valid = False
            flags.add("SEQUENCE_DISCONTINUITY")
        expected_seq = (seq + 1) if isinstance(seq, int) else (expected_seq + 1)

        if "host_sig" in obj and "host_signature" not in obj:
            exp_prev_s4 = "genesis" if line_no == 1 else expected_prev
            if obj.get("prev_entry_sha256") != exp_prev_s4:
                chain_valid = False
                flags.add("CHAIN_BROKEN")
            if not verify_entry_hmac(obj, key_bytes):
                signature_valid = False
                flags.add("SIGNATURE_INVALID")
            expected_prev = entry_sha256(obj)
        else:
            unsigned = {k: v for k, v in obj.items() if k not in {"entry_sha256", "host_signature"}}
            computed_entry_sha = sha256_bytes(canonical_json(unsigned).encode("utf-8"))
            if obj.get("entry_sha256") != computed_entry_sha:
                chain_valid = False
                flags.add("ENTRY_HASH_MISMATCH")
            if obj.get("prev_entry_sha256") != expected_prev:
                chain_valid = False
                flags.add("CHAIN_BROKEN")
            recorded_sig = obj.get("host_signature")
            expected_sig = hmac.new(key_bytes, computed_entry_sha.encode("utf-8"), hashlib.sha256).hexdigest()
            if not isinstance(recorded_sig, str) or not hmac.compare_digest(recorded_sig.lower(), expected_sig.lower()):
                signature_valid = False
                flags.add("SIGNATURE_INVALID")
            expected_prev = computed_entry_sha

        attempt_no = int(obj.get("attempt_no", 1) or 1)
        tool = str(obj.get("tool") or obj.get("action") or "")
        for rel, before_h, after_h, is_mut in _extract_entry_file_events(obj):
            if not rel or rel.startswith(".git/"):
                continue
            is_snapshot = before_h == "__SNAPSHOT__"
            clean_before = None if is_snapshot else before_h
            if not is_snapshot and clean_before is not None:
                seen_hashes_by_path.setdefault(rel, []).append(clean_before)
            if after_h is not None:
                seen_hashes_by_path.setdefault(rel, []).append(after_h)
            if is_mut:
                mutated_events.setdefault(rel, []).append(
                    {
                        "seq": seq if isinstance(seq, int) else line_no,
                        "attempt_no": attempt_no,
                        "tool": tool,
                        "is_snapshot": is_snapshot,
                        "before_sha256": clean_before,
                        "after_sha256": after_h,
                    }
                )

    try:
        ghost_report = detect_reverted_ghost_edits(
            mutation_history=mutated_events,
            repo_dir=repo_dir,
            base_sha=base_sha,
            head_sha=head_sha,
            committed_diff_paths=committed_diff_paths,
            seen_hashes_by_path=seen_hashes_by_path,
        )
    except JournalError as exc:
        flags.add(exc.code or "GIT_DIFF_FAILED")
        ghost_report = detect_reverted_ghost_edits(
            mutation_history=mutated_events,
            committed_diff_paths=committed_diff_paths,
            seen_hashes_by_path=seen_hashes_by_path,
        )

    flagged_paths = sorted({g["path"] for g in ghost_report["ghost_edits"]})
    if flagged_paths:
        flags.add("GHOST_REVERT")

    verdict = "GREEN" if (chain_valid and signature_valid and not flags and not flagged_paths) else "RED"
    return {
        "verdict": verdict,
        "chain_valid": chain_valid,
        "signature_valid": signature_valid,
        "flags": sorted(flags),
        "flagged_paths": flagged_paths,
    }


def _assert_zero_vault_env(env: Mapping[str, str] | None) -> None:
    if not env:
        return
    leaked = [
        k
        for k in sorted(env)
        if any(k.upper().startswith(p) for p in FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES)
        or k.upper() in {"ORACLE_JUDGE_KEY", "ORACLE_VAULT_TOKEN", "VAULT_ADDR", "VAULT_TOKEN"}
    ]
    if leaked:
        raise JournalError(
            "FORBIDDEN_VAULT_ACCESS",
            f"drop-box journal uploader MUST have zero Vault/Judge access; found env vars: {', '.join(leaked)}",
        )


def push_journal_to_dropbox(
    journal_path: str | pathlib.Path,
    *,
    dropbox_repo: str,
    task_id: str,
    token_file: str | pathlib.Path | None = None,
    branch: str = "main",
    public_key: str | bytes | None = None,
    public_key_file: str | pathlib.Path | None = None,
    remote_filename: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout_seconds: int = 30,
) -> dict[str, Any]:
    """Push a finalized signed ``.jsonl`` journal to a drop-box git repository (zero Vault access).

    Authentication uses an isolated root-only ``token_file`` passed strictly via an
    ephemeral ``GIT_ASKPASS`` helper (never exposed on CLI argv or committed to git).
    """

    _assert_zero_vault_env(env)
    src = pathlib.Path(journal_path)
    if not src.is_file():
        raise JournalError("JOURNAL_MISSING", f"journal file not found: {src}")
    repo_spec = str(dropbox_repo or "").strip()
    if not repo_spec:
        raise JournalError("INVALID_DROPBOX_REPO", "dropbox_repo must be non-empty")
    is_local_bare = pathlib.Path(repo_spec).is_dir()
    if not is_local_bare and not repo_spec.startswith("https://"):
        raise JournalError(
            "INVALID_DROPBOX_REPO",
            "dropbox_repo must be an https:// remote URL or an existing local git repository path",
        )
    if not _SAFE_SLUG_RE.fullmatch(task_id):
        raise JournalError("INVALID_TASK_ID", f"invalid task_id {task_id!r} for drop-box path")
    if (
        not _SAFE_BRANCH_RE.fullmatch(branch)
        or ".." in branch
        or branch.startswith("/")
        or branch.startswith("-")
    ):
        raise JournalError("INVALID_DROPBOX_BRANCH", f"invalid drop-box branch {branch!r}")

    if public_key is not None or public_key_file is not None:
        vrep = verify_journal(
            src,
            public_key=public_key,
            public_key_file=public_key_file,
            expected_task_id=task_id,
        )
        if not vrep["valid"]:
            raise JournalError(
                "JOURNAL_VERIFICATION_FAILED",
                "refusing to upload unverified/tampered journal: "
                + "; ".join(v["code"] for v in vrep["violations"]),
            )

    fname = (remote_filename or src.name).strip()
    if not fname.endswith(".jsonl") or "/" in fname or "\\" in fname or ".." in fname or not _SAFE_SLUG_RE.fullmatch(fname):
        raise JournalError("INVALID_JOURNAL_FILENAME", f"unsafe journal filename {fname!r}")

    token_value: str | None = None
    if token_file is not None:
        tf = pathlib.Path(token_file)
        if not tf.is_file():
            raise JournalError("DROPBOX_TOKEN_MISSING", f"drop-box token file not found: {tf}")
        token_value = tf.read_text(encoding="utf-8").strip()
        if not token_value:
            raise JournalError("DROPBOX_TOKEN_EMPTY", "drop-box token file is empty")

    raw_bytes = src.read_bytes()
    journal_sha = sha256_bytes(raw_bytes)
    rel_dest = f"journals/{task_id}/{fname}"

    with tempfile.TemporaryDirectory(prefix="oracle-journal-dropbox-") as tmpdir:
        tmp_root = pathlib.Path(tmpdir)
        work_dir = tmp_root / "repo"

        git_env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(tmp_root),
            "LC_ALL": "C.UTF-8",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "oracle-gate-journal-daemon",
            "GIT_AUTHOR_EMAIL": "journal-daemon@oracle-gate.invalid",
            "GIT_COMMITTER_NAME": "oracle-gate-journal-daemon",
            "GIT_COMMITTER_EMAIL": "journal-daemon@oracle-gate.invalid",
        }
        if token_value is not None:
            askpass = tmp_root / "askpass.sh"
            token_tmp = tmp_root / ".dropbox_token"
            tfd = os.open(str(token_tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(tfd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(token_value)
            afd = os.open(str(askpass), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o700)
            with os.fdopen(afd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(
                    "#!/bin/sh\n"
                    'case "$1" in\n'
                    '  *Username*|*username*) printf "%s\\n" "x-access-token" ;;\n'
                    f'  *) cat "{token_tmp}" ; printf "\\n" ;;\n'
                    "esac\n"
                )
            if os.name == "posix":
                try:
                    os.chmod(token_tmp, 0o600)
                    os.chmod(askpass, 0o700)
                except OSError:
                    pass
            git_env["GIT_ASKPASS"] = str(askpass)

        git_flags: list[str] = list(SAFE_GIT_FLAGS)
        if is_local_bare:
            git_flags = [
                "-c",
                "safe.directory=*",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.symlinks=false",
                "-c",
                "protocol.file.allow=always",
            ]

        def _run_git(args: list[str], cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess[str]:
            cmd = ["git", *git_flags]
            if cwd is not None:
                cmd.extend(["-C", str(cwd)])
            cmd.extend(args)
            return subprocess.run(
                cmd,
                env=git_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )

        clone_proc = _run_git(["clone", "--depth", "1", "--branch", branch, repo_spec, str(work_dir)])
        if clone_proc.returncode != 0:
            # Handle empty/unborn drop-box repository or missing branch cleanly.
            work_dir.mkdir(parents=True, exist_ok=True)
            init_proc = _run_git(["init", "-q"], cwd=work_dir)
            if init_proc.returncode != 0:
                raise JournalError("DROPBOX_GIT_FAILED", f"git init failed: {init_proc.stderr.strip()}")
            _run_git(["checkout", "-B", branch], cwd=work_dir)
            _run_git(["remote", "add", "origin", repo_spec], cwd=work_dir)
            fetch_proc = _run_git(["fetch", "--depth", "1", "origin", branch], cwd=work_dir)
            if fetch_proc.returncode == 0:
                _run_git(["reset", "--hard", "FETCH_HEAD"], cwd=work_dir)

        dest_file = work_dir / rel_dest
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        dest_file.write_bytes(raw_bytes)

        add_proc = _run_git(["add", rel_dest], cwd=work_dir)
        if add_proc.returncode != 0:
            raise JournalError("DROPBOX_GIT_FAILED", f"git add failed: {add_proc.stderr.strip()}")

        status_proc = _run_git(["status", "--porcelain"], cwd=work_dir)
        if status_proc.stdout.strip():
            commit_proc = _run_git(
                ["commit", "-q", "-m", f"journal({task_id}): upload signed log {fname} ({journal_sha[:12]})"],
                cwd=work_dir,
            )
            if commit_proc.returncode != 0:
                raise JournalError("DROPBOX_GIT_FAILED", f"git commit failed: {commit_proc.stderr.strip()}")
            push_proc = _run_git(["push", "origin", f"HEAD:refs/heads/{branch}"], cwd=work_dir)
            if push_proc.returncode != 0:
                raise JournalError("DROPBOX_PUSH_FAILED", f"git push failed: {push_proc.stderr.strip()}")

        rev_proc = _run_git(["rev-parse", "HEAD"], cwd=work_dir)
        commit_sha = rev_proc.stdout.strip() if rev_proc.returncode == 0 else None

    return {
        "pushed": True,
        "dropbox_repo": repo_spec,
        "branch": branch,
        "remote_path": rel_dest,
        "commit_sha": commit_sha,
        "journal_sha256": journal_sha,
        "vault_access": False,
    }


def _read_socket_line(conn: socket.socket, *, max_bytes: int = 1_048_576) -> bytes:
    buf = bytearray()
    while len(buf) < max_bytes:
        chunk = conn.recv(4096)
        if not chunk:
            break
        nl = chunk.find(b"\n")
        if nl != -1:
            buf.extend(chunk[:nl])
            break
        buf.extend(chunk)
    return bytes(buf)


def send_journal_socket_request(
    socket_path: str | pathlib.Path,
    payload: Mapping[str, Any],
    *,
    timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Send one JSON-line request to a root-owned ``JournalSocketDaemon`` over AF_UNIX."""

    if not hasattr(socket, "AF_UNIX"):
        raise JournalError("UNIX_SOCKET_UNSUPPORTED", "AF_UNIX sockets are unsupported on this platform")
    sock_str = str(socket_path)
    raw_req = (canonical_json(dict(payload)) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout_seconds)
        try:
            client.connect(sock_str)
            client.sendall(raw_req)
            raw_resp = _read_socket_line(client)
        except OSError as exc:
            raise JournalError("JOURNAL_SOCKET_ERROR", f"journal socket RPC failed on {sock_str!r}: {exc}") from exc
    if not raw_resp:
        raise JournalError("JOURNAL_SOCKET_EMPTY_RESPONSE", "journal daemon returned empty response")
    try:
        parsed = json.loads(raw_resp.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JournalError("JOURNAL_SOCKET_INVALID_JSON", f"invalid JSON from journal daemon: {exc}") from exc
    if not isinstance(parsed, dict):
        raise JournalError("JOURNAL_SOCKET_INVALID_JSON", "journal daemon response must be a JSON object")
    return parsed


class JournalSocketDaemon:
    """Lightweight host-side UNIX-socket daemon appending Ed25519-signed entries outside Builder sandbox."""

    def __init__(
        self,
        socket_path: str | pathlib.Path,
        journal: HostJournal,
        *,
        dropbox_repo: str | None = None,
        dropbox_token_file: str | pathlib.Path | None = None,
        dropbox_branch: str = "main",
        push_on_freeze: bool = False,
        socket_mode: int = 0o660,
        client_timeout_seconds: float = 10.0,
    ) -> None:
        if not hasattr(socket, "AF_UNIX"):
            raise JournalError("UNIX_SOCKET_UNSUPPORTED", "AF_UNIX sockets are unsupported on this platform")
        self.socket_path = pathlib.Path(socket_path)
        self.journal = journal
        self.dropbox_repo = dropbox_repo
        self.dropbox_token_file = dropbox_token_file
        self.dropbox_branch = dropbox_branch
        self.push_on_freeze = push_on_freeze
        self.socket_mode = socket_mode
        self.client_timeout_seconds = client_timeout_seconds
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._server_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def _handle_payload(self, req: Mapping[str, Any]) -> dict[str, Any]:
        op = str(req.get("op") or "").strip().lower()
        if op == "ping":
            return {"ok": True, "pong": True}
        if op == "status":
            with self._lock:
                return {
                    "ok": True,
                    "task_id": self.journal.task_id,
                    "session_id": self.journal.session_id,
                    "frozen": self.journal.frozen,
                    "entry_count": self.journal.entry_count,
                    "chain_head_sha256": self.journal.head_sha256,
                    "signature_algorithm": self.journal.signature_algorithm,
                }
        if op == "append":
            with self._lock:
                try:
                    entry = self.journal.append(
                        attempt_no=int(req.get("attempt_no", 1)),
                        tool=str(req.get("tool") or ""),
                        args=req.get("args", {}),
                        exit_code=int(req.get("exit_code", 0)),
                        cwd=str(req.get("cwd") or "."),
                        tree_hash=req.get("tree_hash"),
                        file_hashes=req.get("file_hashes") or (),
                        ts_utc=req.get("ts_utc"),
                    )
                except (JournalError, ValueError, TypeError) as exc:
                    code = exc.code if isinstance(exc, JournalError) else "INVALID_APPEND_REQUEST"
                    return {"ok": False, "code": code, "message": str(exc)}
                return {"ok": True, "entry": entry}
        if op in {"freeze", "escalate"}:
            with self._lock:
                if op == "escalate" and not self.journal.frozen:
                    try:
                        self.journal.append(
                            attempt_no=max(1, int(req.get("attempt_no", self.journal._last_attempt))),
                            tool="escalate_to_human",
                            args={
                                "blocker": str(req.get("blocker") or ""),
                                "progress": str(req.get("progress") or ""),
                                "verification_status": str(req.get("verification_status") or ""),
                            },
                            exit_code=2,
                            cwd=str(req.get("cwd") or "."),
                        )
                    except JournalError:
                        pass
                freeze_info = self.journal.freeze()
                packet_sig: str | None = None
                packet_payload = req.get("packet_unsigned")
                if isinstance(packet_payload, Mapping):
                    enriched = dict(packet_payload)
                    enriched["journal_frozen"] = bool(freeze_info["frozen"])
                    enriched["journal_head_sha256"] = freeze_info["chain_head_sha256"]
                    enriched["journal_entries"] = int(freeze_info["entry_count"])
                    enriched.pop("packet_sig", None)
                    packet_sig = self.journal.sign_bytes(canonical_json(enriched).encode("utf-8"))

                do_push = bool(req.get("push_dropbox", self.push_on_freeze))
                push_res: dict[str, Any] | None = None
                if do_push and self.dropbox_repo and self.journal.path.is_file():
                    try:
                        push_res = push_journal_to_dropbox(
                            self.journal.path,
                            dropbox_repo=self.dropbox_repo,
                            task_id=self.journal.task_id,
                            token_file=self.dropbox_token_file,
                            branch=self.dropbox_branch,
                            public_key=self.journal.public_key,
                        )
                    except JournalError as exc:
                        return {
                            "ok": False,
                            "code": exc.code,
                            "message": exc.message,
                            "freeze": freeze_info,
                            "packet_sig": packet_sig,
                        }
                return {
                    "ok": True,
                    "freeze": freeze_info,
                    "packet_sig": packet_sig,
                    "dropbox_push": push_res,
                }
        return {"ok": False, "code": "UNKNOWN_OP", "message": f"unsupported journal daemon op {op!r}"}

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(self.client_timeout_seconds)
            raw = _read_socket_line(conn)
            if not raw:
                resp = {"ok": False, "code": "EMPTY_REQUEST", "message": "empty socket request"}
            else:
                try:
                    req = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    resp = {"ok": False, "code": "INVALID_JSON", "message": str(exc)}
                else:
                    if not isinstance(req, dict):
                        resp = {"ok": False, "code": "INVALID_JSON", "message": "request must be a JSON object"}
                    else:
                        resp = self._handle_payload(req)
            conn.sendall((canonical_json(resp) + "\n").encode("utf-8"))
        except OSError:
            return
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _bind(self) -> socket.socket:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists() or self.socket_path.is_symlink():
            if self.socket_path.is_socket():
                self.socket_path.unlink()
            else:
                raise JournalError(
                    "SOCKET_PATH_CONFLICT",
                    f"refusing to replace non-socket path {self.socket_path}",
                )
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(str(self.socket_path))
            if os.name == "posix":
                try:
                    os.chmod(self.socket_path, self.socket_mode)
                except OSError:
                    pass
            srv.listen(32)
            srv.settimeout(0.2)
            return srv
        except Exception:
            srv.close()
            raise

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._serve_client(conn)

    def start(self) -> "JournalSocketDaemon":
        self._stop_event.clear()
        self._server_sock = self._bind()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._stop_event.clear()
        self._server_sock = self._bind()
        try:
            self._accept_loop()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        try:
            if self.socket_path.is_socket():
                self.socket_path.unlink()
        except OSError:
            pass

    def __enter__(self) -> "JournalSocketDaemon":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()
