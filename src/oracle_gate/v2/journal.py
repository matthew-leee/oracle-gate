"""Unified Host-Signed Cumulative Tool-Call & File-Hash Journal (SPEC-V2.md §4, REQ-06).

Unifies SPEC §4 (`host_sig` + `genesis`) and v2 wire (`entry_sha256` + `host_signature` +
`"0"*64`) journal verification around a single chain/HMAC & ghost-revert engine.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import pathlib
import subprocess
import uuid
from typing import Any, Callable, Mapping, Sequence

import pathspec

from ..locked_paths import SAFE_GIT_FLAGS
from ..v2_schemas import validate_v2_schema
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
        signer: SignerFn | None = None,
        sandbox_dir: str | pathlib.Path | None = None,
        session_id: str | None = None,
    ) -> None:
        if secret_key is None and signer is None:
            raise JournalError("MISSING_SIGNER", "HostJournal requires either secret_key (HMAC-SHA256) or a custom signer")
        self.path = pathlib.Path(journal_path)
        if sandbox_dir is not None:
            assert_journal_outside_sandbox(self.path, sandbox_dir)
        self.task_id = task_id
        self.session_id = session_id or str(uuid.uuid4())
        self._secret_key = _normalize_key(secret_key) if secret_key is not None else None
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
        if self._signer is not None:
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
    """Verify SPEC §4 HMAC/SHA cumulative journal integrity and flag reverted ghost edits."""

    if secret_key is None and verifier is None:
        raise JournalError("MISSING_VERIFIER", "verify_journal requires either secret_key (HMAC-SHA256) or a custom verifier")

    path = pathlib.Path(journal_path)
    violations: list[dict[str, Any]] = []
    if not path.is_file():
        return {
            "valid": False, "entry_count": 0, "attempts": [], "chain_head_sha256": None,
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

        sig_ok = (
            verifier(_entry_signing_payload(obj), obj["host_sig"])
            if verifier is not None
            else verify_entry_hmac(obj, secret_key)  # type: ignore[arg-type]
        )
        if not sig_ok:
            violations.append({"code": "INVALID_HOST_SIGNATURE", "line": line_no, "message": f"host_sig verification failed at seq {obj['seq']}"})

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
