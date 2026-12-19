"""Hook-free bare fetch and sterile, tree-reconciled archive staging.

Implements SPEC.md §1.4.1(3, 7) plus the Phase-1 P2 checklist:

* ``bare_fetch_refs`` fetches ``refs/heads/main`` and the PR head into a bare
  repository with hooks, fsmonitor, symlinks and local transport disabled.
* ``resolve_refs_heads_main`` resolves ``refs/heads/main`` directly instead of
  trusting the lazily updated ``pr.base.sha``.
* ``export_sterile_archive`` builds ``.tar.zst`` strictly from
  ``git ls-tree -r -z`` + ``git cat-file blob`` so in-tree ``.gitattributes``
  ``export-ignore`` / ``export-subst`` directives are neutralized, and
  reconciles the archive 1:1 against the tree, failing closed with
  ``ARCHIVE_TREE_MISMATCH``.
* ``export_rc_overlay_archive`` overlays PR test blobs onto ``base_sha``.
* ``extract_verified_archive`` verifies SHA-256 and extracts with the Python
  3.12 PEP 706 ``filter="data"`` policy.
"""

from __future__ import annotations

import hashlib
import io
import pathlib
import tarfile
from typing import Any, Sequence

import zstandard

from .locked_paths import (
    SAFE_GIT_FLAGS,
    GitCommandError,
    archive_tree_violations,
    compile_pathspec,
    normalize_repo_path,
    run_git,
)

ARCHIVE_SUFFIX = ".tar.zst"


class ArchiveStageError(RuntimeError):
    """A sterile-archive step failed closed."""

    def __init__(self, code: str, details: Any = None):
        self.code = code
        self.details = details
        if isinstance(details, list) and details:
            first = details[0]
            if isinstance(first, dict):
                summary = f"{code}: {first.get('message', '')}"
            else:
                summary = f"{code}: {first}"
        else:
            summary = code
        super().__init__(summary)


# ---------------------------------------------------------------------------
# Hook-free bare fetch and direct ref resolution
# ---------------------------------------------------------------------------


def _decode(value: bytes) -> str:
    return value.decode("utf-8", "surrogateescape")


def _rev_parse(repo_dir: str | pathlib.Path, rev: str, label: str) -> str:
    completed = run_git(repo_dir, ["rev-parse", "--verify", rev], check=False)
    if completed.returncode != 0:
        raise GitCommandError(
            ["rev-parse", "--verify", rev],
            completed.returncode,
            f"could not resolve {label}: {_decode(completed.stderr).strip()}",
        )
    value = _decode(completed.stdout).strip()
    if not value:
        raise GitCommandError(
            ["rev-parse", "--verify", rev], 1, f"empty {label} resolution"
        )
    return value


def bare_fetch_refs(
    remote_url: str,
    dest_bare_dir: str | pathlib.Path,
    *,
    pr_number: int | None = None,
    extra_refs: Sequence[str] = (),
    allow_local_transport: bool = False,
) -> pathlib.Path:
    """Initialize a bare repo and fetch ``main`` (+ PR head) hook-free."""

    dest = pathlib.Path(dest_bare_dir)
    dest.mkdir(parents=True, exist_ok=True)
    run_git(dest, ["init", "--bare", "-q"])

    refspecs = ["refs/heads/main:refs/heads/main"]
    if pr_number is not None:
        refspecs.append(
            f"refs/pull/{int(pr_number)}/head:refs/pull/{int(pr_number)}/head"
        )
    for ref in extra_refs:
        if isinstance(ref, str) and ref.strip():
            refspecs.append(ref.strip())

    fetch_args: list[str] = []
    if allow_local_transport:
        # SAFE_GIT_FLAGS disables file transport; an explicit later ``-c``
        # override is only used by offline unit tests.
        fetch_args.extend(["-c", "protocol.file.allow=always"])
    fetch_args.extend(
        ["fetch", "--no-tags", "--force", "--prune", str(remote_url), *refspecs]
    )
    run_git(dest, fetch_args)
    return dest


def resolve_refs_heads_main(repo_dir: str | pathlib.Path) -> str:
    return _rev_parse(repo_dir, "refs/heads/main", "refs/heads/main")


def resolve_pr_head_ref(repo_dir: str | pathlib.Path, pr_number: int) -> str:
    return _rev_parse(
        repo_dir,
        f"refs/pull/{int(pr_number)}/head",
        f"refs/pull/{int(pr_number)}/head",
    )


def resolve_tree_sha(repo_dir: str | pathlib.Path, commit_sha: str) -> str:
    return _rev_parse(repo_dir, f"{commit_sha}^{{tree}}", "tree")


# ---------------------------------------------------------------------------
# Tree enumeration and tar construction
# ---------------------------------------------------------------------------


def _ls_tree_entries(
    repo_dir: str | pathlib.Path, sha: str
) -> dict[str, tuple[str, str, str]]:
    completed = run_git(repo_dir, ["ls-tree", "-r", "-z", "--full-tree", sha])
    entries: dict[str, tuple[str, str, str]] = {}
    for record in completed.stdout.split(b"\x00"):
        if not record:
            continue
        try:
            metadata, raw_path = record.split(b"\t", 1)
            mode, object_type, oid = _decode(metadata).split(" ")
        except ValueError as exc:
            raise ArchiveStageError(
                "ARCHIVE_TREE_MISMATCH", "malformed git ls-tree -z output"
            ) from exc
        path = normalize_repo_path(_decode(raw_path))
        entries[path] = (mode, object_type, oid)
    return entries


def _validate_archive_path(path: str) -> None:
    if not path or "\x00" in path or "\\" in path:
        raise ArchiveStageError("UNSAFE_ARCHIVE_PATH", f"unsafe path {path!r}")
    if path.startswith("/"):
        raise ArchiveStageError("UNSAFE_ARCHIVE_PATH", f"absolute path {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ArchiveStageError("UNSAFE_ARCHIVE_PATH", f"unsafe path {path!r}")


def _cat_blob(repo_dir: str | pathlib.Path, oid: str) -> bytes:
    completed = run_git(repo_dir, ["cat-file", "blob", oid], check=False)
    if completed.returncode != 0:
        raise ArchiveStageError(
            "ARCHIVE_TREE_MISMATCH", f"blob {oid} could not be read"
        )
    return completed.stdout


def _tar_payload(
    repo_dir: str | pathlib.Path,
    entries: dict[str, tuple[str, str, str]],
) -> tuple[bytes, list[str]]:
    """Build a deterministic uncompressed tar from tree entries."""

    buffer = io.BytesIO()
    archived: list[str] = []
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(entries):
            mode, object_type, oid = entries[path]
            _validate_archive_path(path)
            if object_type == "commit":
                # Gitlinks (submodules) carry no in-repo blob to export.
                continue
            if object_type != "blob":
                raise ArchiveStageError(
                    "ARCHIVE_TREE_MISMATCH",
                    f"unexpected object type {object_type!r} for {path!r}",
                )
            data = _cat_blob(repo_dir, oid)
            info = tarfile.TarInfo(name=path)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            if mode == "120000":
                info.type = tarfile.SYMTYPE
                info.linkname = _decode(data)
                info.mode = 0o777
                info.size = 0
                tar.addfile(info)
            else:
                info.type = tarfile.REGTYPE
                info.mode = 0o755 if mode in {"100755", "100775"} else 0o644
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            archived.append(path)
    return buffer.getvalue(), archived


def _write_zstd(out_path: str | pathlib.Path, payload: bytes) -> str:
    path = pathlib.Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    compressed = zstandard.ZstdCompressor().compress(payload)
    path.write_bytes(compressed)
    return hashlib.sha256(compressed).hexdigest()


def export_sterile_archive(
    repo_dir: str | pathlib.Path,
    head_sha: str,
    out_path: str | pathlib.Path,
    *,
    verify_git_archive: bool = True,
) -> dict[str, Any]:
    """Export ``sut-source.tar.zst`` strictly from tree blobs."""

    if verify_git_archive:
        violations = archive_tree_violations(repo_dir, head_sha)
        if violations:
            raise ArchiveStageError("ARCHIVE_TREE_MISMATCH", violations)

    entries = _ls_tree_entries(repo_dir, head_sha)
    payload, archived = _tar_payload(repo_dir, entries)
    digest = _write_zstd(out_path, payload)
    tree_sha = resolve_tree_sha(repo_dir, head_sha)
    return {
        "archive_path": str(out_path),
        "sha256": digest,
        "tree_sha": tree_sha,
        "file_count": len(archived),
        "entries": archived,
    }


def export_rc_overlay_archive(
    repo_dir: str | pathlib.Path,
    base_sha: str,
    head_sha: str,
    test_globs: Sequence[str],
    out_path: str | pathlib.Path,
) -> dict[str, Any]:
    """Overlay PR test blobs onto ``base_sha`` for the Reverse-Classical image."""

    test_spec = compile_pathspec(test_globs)
    base_entries = _ls_tree_entries(repo_dir, base_sha)
    head_entries = _ls_tree_entries(repo_dir, head_sha)

    overlaid: dict[str, tuple[str, str, str]] = {}
    overlaid_paths: list[str] = []
    for path, entry in base_entries.items():
        if test_spec.match_file(path):
            # Deleted PR tests are not resurrected from the base revision.
            continue
        overlaid[path] = entry
    for path, entry in head_entries.items():
        if not test_spec.match_file(path):
            continue
        overlaid[path] = entry
        overlaid_paths.append(path)

    payload, archived = _tar_payload(repo_dir, overlaid)
    digest = _write_zstd(out_path, payload)
    return {
        "archive_path": str(out_path),
        "sha256": digest,
        "overlaid_test_paths": sorted(overlaid_paths),
        "file_count": len(archived),
    }


def extract_verified_archive(
    archive_path: str | pathlib.Path,
    expected_sha256: str,
    dest_dir: str | pathlib.Path,
) -> pathlib.Path:
    """Verify the archive SHA-256 then extract with ``filter="data"``."""

    source = pathlib.Path(archive_path)
    data = source.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if not isinstance(expected_sha256, str) or actual != expected_sha256.lower():
        raise ArchiveStageError(
            "ARCHIVE_SHA256_MISMATCH",
            {"expected": expected_sha256, "actual": actual},
        )

    destination = pathlib.Path(dest_dir)
    destination.mkdir(parents=True, exist_ok=True)
    decompressor = zstandard.ZstdDecompressor()
    with decompressor.stream_reader(
        io.BytesIO(data), read_across_frames=True
    ) as reader:
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            # Python 3.12 PEP 706: reject traversal, absolute paths, links and
            # device nodes before extraction.
            tar.extractall(path=destination, filter="data")
    return destination


__all__ = [
    "ARCHIVE_SUFFIX",
    "ArchiveStageError",
    "bare_fetch_refs",
    "export_rc_overlay_archive",
    "export_sterile_archive",
    "extract_verified_archive",
    "resolve_pr_head_ref",
    "resolve_refs_heads_main",
    "resolve_tree_sha",
    "SAFE_GIT_FLAGS",
]
