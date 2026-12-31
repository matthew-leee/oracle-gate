"""Unified Isolated Execution Sandbox (shared by E_strict, QA V1-V6, and Contrastive).

Eliminates duplicated subprocess runners across ``e_strict.py`` and ``qa_check.py``.
Explicitly models:
- ``IsolationBoundary``: ``OCI_CONTAINER`` vs ``HOST_SUBPROCESS`` (never silently conflated)
- ``ResultChannelMode``: ``NONE_UNSTRUCTURED``, ``HOST_PIPE_FD_CLOEXEC``, ``CONTAINER_RESULT_MOUNT``
- Pristine staging, pure-Python git tree hashing, read-only (0555) editable-install PATH shims,
  post-run artifact diffing, and optional before/after FS snapshots for V4 side-effect probes.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import io
import os
import pathlib
import re
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import threading
from typing import Any, Mapping, Sequence

from ...locked_paths import SAFE_GIT_FLAGS
from ...yaml_io import StrictLoadError, load_json_text, sha256_bytes
from . import env_policy as _env_policy
from .env_policy import (
    EStrictError,
    SAFE_PATH_DIRS,
    _finding,
    build_scrubbed_env,
    portable_mkdtemp,
    portable_temp_base,
    verify_scrubbed_runtime_env,
)
from .preflight import _assert_safe_git_config, preflight_candidate_tree

RUNTIME_EDITABLE_BLOCK_MARKER = "ORACLE_EDITABLE_INSTALL_BLOCKED_AT_RUNTIME"

_PY_CLOEXEC_BOOTSTRAP = (
    "import os, runpy, sys\n"
    "_fd_raw = os.environ.pop('ORACLE_HARNESS_RESULT_FD', None)\n"
    "if _fd_raw is not None:\n"
    "    _fd = int(_fd_raw)\n"
    "    os.set_inheritable(_fd, False)\n"
    "    os.environ['ORACLE_HARNESS_RESULT_FD'] = str(_fd)\n"
    "_script = sys.argv[1]\n"
    "sys.argv = sys.argv[1:]\n"
    "runpy.run_path(_script, run_name='__main__')\n"
)

_CONTAINER_SOCKET_BOOTSTRAP = (
    "import os, runpy, socket, sys\n"
    "_sock_path = '/oracle-result/result.sock'\n"
    "_mode = sys.argv[1]\n"
    "_script = sys.argv[2]\n"
    "_cand = sys.argv[3]\n"
    "_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
    "_sock.connect(_sock_path)\n"
    "_ack = _sock.recv(1)\n"
    "if _ack != b'K':\n"
    "    raise SystemExit(119)\n"
    "_fd = _sock.detach()\n"
    "os.environ['ORACLE_HARNESS_RESULT_FD'] = str(_fd)\n"
    "if _mode == 'py':\n"
    "    os.set_inheritable(_fd, False)\n"
    "    sys.argv = [_script, _cand]\n"
    "    runpy.run_path(_script, run_name='__main__')\n"
    "else:\n"
    "    os.set_inheritable(_fd, True)\n"
    "    os.execvp('bash', ['bash', '--noprofile', '--norc', _script, _cand])\n"
)


class _WriteOnceResultSocket:
    """Host-owned write-once Unix domain socket for container structured AC results.

    Accepts at most ONE connection, unlinks ``result.sock`` and closes the listener
    BEFORE sending the 1-byte ``b'K'`` READY ACK, then drains the stream until EOF.
    Never reads any regular file from the shared mount directory.
    """

    def __init__(self, result_dir: pathlib.Path, *, max_bytes: int = 262_144) -> None:
        self.result_dir = result_dir
        self.sock_path = result_dir / "result.sock"
        self.max_bytes = max_bytes
        self.received_bytes = b""
        self.connected = False
        self._tampered_reason: str | None = None
        self._stop = threading.Event()
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o666)
        self._server.listen(1)
        self._server.settimeout(0.05)
        self._orig_stat = self.sock_path.lstat()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _safe_remove_own_socket(self) -> None:
        try:
            st = self.sock_path.lstat()
        except FileNotFoundError:
            if not self.connected:
                self._tampered_reason = "container unlinked result.sock without connecting"
            return
        except OSError:
            return
        if not stat.S_ISSOCK(st.st_mode) or (
            st.st_ino != self._orig_stat.st_ino or st.st_dev != self._orig_stat.st_dev
        ):
            self._tampered_reason = "container replaced result.sock with a non-original file or socket"
            return
        try:
            self.sock_path.unlink()
        except OSError:
            pass

    def _serve(self) -> None:
        conn: socket.socket | None = None
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = self._server.accept()
                    break
                except socket.timeout:
                    continue
                except OSError:
                    break
            try:
                self._server.close()
            except OSError:
                pass
            if conn is None:
                self._safe_remove_own_socket()
                return
            self.connected = True
            self._safe_remove_own_socket()
            try:
                conn.sendall(b"K")
            except OSError:
                return
            chunks: list[bytes] = []
            total = 0
            conn.settimeout(0.2)
            while True:
                try:
                    data = conn.recv(65536)
                except socket.timeout:
                    if self._stop.is_set():
                        break
                    continue
                except OSError:
                    break
                if not data:
                    break
                if total < self.max_bytes:
                    chunks.append(data[: self.max_bytes - total])
                    total += len(data)
            self.received_bytes = b"".join(chunks)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            try:
                self._server.close()
            except OSError:
                pass

    def close_and_collect(self, *, expect_connection: bool = True) -> tuple[bytes, list[dict[str, str]]]:
        self._stop.set()
        self._thread.join(timeout=5.0)
        findings: list[dict[str, str]] = []
        if self._tampered_reason:
            findings.append(
                _finding("result_channel_tampered", "/oracle-result/result.sock", self._tampered_reason)
            )
        elif expect_connection and not self.connected:
            findings.append(
                _finding(
                    "result_channel_tampered",
                    "/oracle-result/result.sock",
                    "container exited cleanly without connecting to write-once result socket",
                )
            )
        try:
            stray = sorted(self.result_dir.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            findings.append(
                _finding(
                    "result_channel_tampered",
                    "/oracle-result",
                    f"unable to inspect container result channel directory: {exc}",
                )
            )
            return b"", findings
        if stray:
            names = ", ".join(p.name for p in stray[:10])
            findings.append(
                _finding(
                    "result_channel_tampered",
                    "/oracle-result",
                    f"unexpected artifact(s) present in container result channel directory: {names}",
                )
            )
        if findings:
            return b"", findings
        return self.received_bytes, findings


class IsolationBoundary(str, enum.Enum):
    """Explicit execution boundary — never conflate same-UID host subprocess with OCI container."""

    OCI_CONTAINER = "oci_container"
    HOST_SUBPROCESS = "host_subprocess"


class ResultChannelMode(str, enum.Enum):
    """Explicit custody mode for verifier structured AC results."""

    NONE_UNSTRUCTURED = "none_unstructured"
    HOST_PIPE_FD_CLOEXEC = "host_pipe_fd_cloexec"
    CONTAINER_WRITE_ONCE_SOCKET = "container_write_once_socket"


@dataclasses.dataclass(frozen=True)
class IsolatedRunOutput:
    """Result of a single isolated verifier execution through the Trusted Execution Substrate."""

    isolation_boundary: IsolationBoundary
    result_channel: ResultChannelMode
    staged_tree_hash: str
    proc: subprocess.CompletedProcess[str]
    timed_out: bool
    pipe_bytes: bytes
    runtime_env_findings: list[dict[str, str]]
    post_run_findings: list[dict[str, str]]
    editable_blocked_clean: bool
    verify_script_mutated: bool
    candidate_before: dict[str, str] = dataclasses.field(default_factory=dict)
    candidate_after: dict[str, str] = dataclasses.field(default_factory=dict)
    tmp_before: dict[str, str] = dataclasses.field(default_factory=dict)
    tmp_after: dict[str, str] = dataclasses.field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure-Python Git tree hashing & safe git archive extraction
# ---------------------------------------------------------------------------


def _safe_git_bin_and_env() -> tuple[str, dict[str, str]]:
    tmp_base = portable_temp_base()
    if _env_policy._is_windows_host():
        git_bin = shutil.which("git") or "git"
        safe_path = str(pathlib.Path(git_bin).resolve().parent) if os.path.isabs(git_bin) else ""
    else:
        git_bin = "git"
        safe_path = os.pathsep.join(SAFE_PATH_DIRS)
    return git_bin, {
        "PATH": safe_path,
        "HOME": tmp_base,
        "TMPDIR": tmp_base,
        "LC_ALL": "C.UTF-8",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1",
    }


def _git_rev_parse(repo_dir: pathlib.Path, rev: str) -> str | None:
    if (repo_dir / ".git").exists():
        _assert_safe_git_config(repo_dir)
    git_bin, git_env = _safe_git_bin_and_env()
    try:
        proc = subprocess.run(
            [git_bin, *SAFE_GIT_FLAGS, "-C", str(repo_dir), "rev-parse", rev],
            env=git_env,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    val = proc.stdout.strip().lower()
    return val if re.fullmatch(r"[0-9a-f]{40}", val) else None


def _directory_tree_digest_40(root: pathlib.Path) -> str:
    """Deterministic fail-closed 40-hex tree digest."""

    hasher = hashlib.sha256()

    def _on_error(exc: OSError) -> None:
        raise EStrictError(
            "UNREADABLE_CANDIDATE_FILE",
            f"failed to traverse candidate tree {root}: {exc}",
        ) from exc

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_error):
        dirnames[:] = [
            d for d in sorted(dirnames) if d not in {".git", "__pycache__", ".pytest_cache"}
        ]
        for filename in sorted(filenames):
            full = pathlib.Path(dirpath) / filename
            rel = str(full.relative_to(root)).replace("\\", "/")
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            if full.is_symlink():
                try:
                    hasher.update(b"symlink:" + os.readlink(full).encode("utf-8", "surrogateescape"))
                except OSError as exc:
                    raise EStrictError(
                        "UNREADABLE_CANDIDATE_FILE",
                        f"failed to read symlink {rel!r}: {exc}",
                    ) from exc
            else:
                try:
                    hasher.update(full.read_bytes())
                except OSError as exc:
                    raise EStrictError(
                        "UNREADABLE_CANDIDATE_FILE",
                        f"failed to read candidate file {rel!r}: {exc}",
                    ) from exc
            hasher.update(b"\n")
    return hasher.hexdigest()[:40]


def _git_tree_sha1_pure_python(root: pathlib.Path) -> str:
    """Compute exact 40-hex Git tree SHA-1 purely in Python (ZERO git subprocess / .git/config)."""

    skip_dirs = {".git", "__pycache__", ".pytest_cache"}

    def _hash_dir(directory: pathlib.Path) -> bytes | None:
        try:
            children = list(directory.iterdir())
        except OSError as exc:
            raise EStrictError(
                "UNREADABLE_CANDIDATE_FILE",
                f"failed to traverse candidate directory {directory}: {exc}",
            ) from exc

        entries: list[tuple[bytes, bytes, bytes]] = []
        for child in children:
            name = child.name
            if name in skip_dirs and child.is_dir() and not child.is_symlink():
                continue
            name_bytes = name.encode("utf-8", "surrogateescape")
            if child.is_symlink():
                try:
                    target_bytes = os.readlink(child).encode("utf-8", "surrogateescape")
                except OSError as exc:
                    raise EStrictError(
                        "UNREADABLE_CANDIDATE_FILE",
                        f"failed to read symlink {child}: {exc}",
                    ) from exc
                blob = b"blob " + str(len(target_bytes)).encode("ascii") + b"\x00" + target_bytes
                entries.append((name_bytes, b"120000 " + name_bytes, hashlib.sha1(blob).digest()))
            elif child.is_dir():
                sub_sha = _hash_dir(child)
                if sub_sha is not None:
                    entries.append((name_bytes + b"/", b"40000 " + name_bytes, sub_sha))
            elif child.is_file():
                try:
                    st = child.lstat()
                    data = child.read_bytes()
                except OSError as exc:
                    raise EStrictError(
                        "UNREADABLE_CANDIDATE_FILE",
                        f"failed to read candidate file {child}: {exc}",
                    ) from exc
                mode = b"100755" if (st.st_mode & 0o111) else b"100644"
                blob = b"blob " + str(len(data)).encode("ascii") + b"\x00" + data
                entries.append((name_bytes, mode + b" " + name_bytes, hashlib.sha1(blob).digest()))

        if not entries:
            return None
        entries.sort(key=lambda item: item[0])
        body = b"".join(header + b"\x00" + digest for _, header, digest in entries)
        tree_obj = b"tree " + str(len(body)).encode("ascii") + b"\x00" + body
        return hashlib.sha1(tree_obj).digest()

    digest = _hash_dir(root)
    if digest is None:
        return hashlib.sha1(b"tree 0\x00").hexdigest()
    return digest.hex()


def _compute_staged_tree_hash(staged_dir: pathlib.Path) -> str:
    return _git_tree_sha1_pure_python(staged_dir)


def _make_temp_tree_writable(root: pathlib.Path) -> None:
    """Ensure freshly copied temp directories/files inside /tmp are owner-writable."""

    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        dp = pathlib.Path(dirpath)
        try:
            os.chmod(dp, dp.stat().st_mode | 0o700)
        except OSError as exc:
            raise EStrictError(
                "TEMP_TREE_CHMOD_FAILED",
                f"could not set owner permissions on temp dir {dp}: {exc}",
            ) from exc
        for fname in filenames:
            fp = dp / fname
            if not fp.is_symlink():
                try:
                    os.chmod(fp, fp.stat().st_mode | 0o600)
                except OSError as exc:
                    raise EStrictError(
                        "TEMP_TREE_CHMOD_FAILED",
                        f"could not set owner permissions on temp file {fp}: {exc}",
                    ) from exc


def _checkout_git_commit(repo_dir: pathlib.Path, commit_sha: str, dest: pathlib.Path) -> None:
    """Safely extract ``commit_sha`` via ``git archive`` without executing candidate `.git/config` filters."""

    _assert_safe_git_config(repo_dir)
    dest.mkdir(parents=True, exist_ok=True)
    git_bin, git_env = _safe_git_bin_and_env()
    proc = subprocess.run(
        [
            git_bin,
            *SAFE_GIT_FLAGS,
            "-c",
            "core.attributesFile=/dev/null",
            "-c",
            "core.autocrlf=false",
            "-c",
            "filter.lfs.smudge=",
            "-c",
            "filter.lfs.clean=",
            "-c",
            "filter.lfs.process=",
            "-C",
            str(repo_dir),
            "archive",
            "--format=tar",
            commit_sha,
        ],
        env=git_env,
        capture_output=True,
        timeout=25,
        check=False,
    )
    if proc.returncode != 0:
        raise EStrictError(
            "GIT_CHECKOUT_FAILED",
            f"failed to extract {commit_sha}: {proc.stderr.decode('utf-8', 'replace').strip()}",
        )
    dest_real = dest.resolve()
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
        for member in tf.getmembers():
            raw_name = member.name.lstrip("./")
            if not raw_name or raw_name == "pax_global_header":
                continue
            target = (dest_real / raw_name).resolve() if not member.issym() else (dest_real / raw_name)
            if not member.issym():
                if target != dest_real and dest_real not in target.parents:
                    raise EStrictError(
                        "GIT_CHECKOUT_TRAVERSAL",
                        f"tar archive member {member.name!r} escapes destination",
                    )
            else:
                parent_real = target.parent.resolve()
                if parent_real != dest_real and dest_real not in parent_real.parents:
                    raise EStrictError(
                        "GIT_CHECKOUT_TRAVERSAL",
                        f"symlink member {member.name!r} escapes destination",
                    )
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.issym():
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                os.symlink(member.linkname, target)
            elif member.isreg():
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                data = extracted.read() if extracted is not None else b""
                target.write_bytes(data)
                os.chmod(target, 0o755 if (member.mode & 0o111) else 0o644)
    _make_temp_tree_writable(dest)


def stage_pristine_tree(src_dir: pathlib.Path, dest_dir: pathlib.Path) -> pathlib.Path:
    """Copy a pristine candidate/workspace tree into an isolated ephemeral directory."""

    shutil.copytree(
        src_dir,
        dest_dir,
        symlinks=False,
        ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache"),
    )
    return dest_dir


# ---------------------------------------------------------------------------
# Runtime Editable-Install PATH Shims & Post-Run Artifact Scanning
# ---------------------------------------------------------------------------


def _create_editable_block_shims(
    shim_dir: pathlib.Path,
    *,
    runtime_shim_dir: str | None = None,
) -> None:
    """Create read-only (0555) runtime wrapper shims blocking editable installs via PATH."""

    shim_dir.mkdir(parents=True, exist_ok=True)
    effective_shim_dir = runtime_shim_dir or str(shim_dir)
    shim_template = f"""#!/bin/sh
TOOL="$(basename "$0")"
SHIM_DIR="{effective_shim_dir}"
BLOCK=0
case "$TOOL" in
  pip|pip3|pipx)
    for arg in "$@"; do
      case "$arg" in
        -e|--editable|--editable=*|*editable_mode*) BLOCK=1 ;;
      esac
    done
    ;;
  conda)
    [ "$1" = "develop" ] && BLOCK=1
    ;;
  python|python3)
    ARGS_ALL=" $* "
    case "$ARGS_ALL" in
      *" -m pip "*" -e "*|*" -m pip "*" --editable"*|*" -m pip "*"editable_mode"*) BLOCK=1 ;;
      *" -m flit "*" -s "*|*" -m flit "*" --symlink"*|*" -m flit "*" --pth-file"*) BLOCK=1 ;;
      *" -m pdm install"*|*" -m pdm sync"*)
        case "$ARGS_ALL" in
          *" --no-editable"*|*" --prod"*) ;;
          *) BLOCK=1 ;;
        esac
        ;;
      *" -m hatch "*" --editable"*) BLOCK=1 ;;
      *"setup.py develop"*) BLOCK=1 ;;
    esac
    ;;
  hatch)
    for arg in "$@"; do
      case "$arg" in
        --editable|--editable=*) BLOCK=1 ;;
      esac
    done
    ;;
  uv)
    if [ "$1" = "sync" ]; then
      NO_ED=0
      for arg in "$@"; do
        [ "$arg" = "--no-editable" ] && NO_ED=1
      done
      [ "$NO_ED" = "0" ] && BLOCK=1
    elif [ "$1" = "pip" ]; then
      for arg in "$@"; do
        case "$arg" in
          -e|--editable|--editable=*|*editable_mode*) BLOCK=1 ;;
        esac
      done
    fi
    ;;
  pdm)
    if [ "$1" = "install" ] || [ "$1" = "sync" ]; then
      SAFE_PDM=0
      for arg in "$@"; do
        case "$arg" in
          --no-editable|--prod|--production) SAFE_PDM=1 ;;
        esac
      done
      [ "$SAFE_PDM" = "0" ] && BLOCK=1
    fi
    ;;
  poetry)
    if [ "$1" = "install" ]; then
      NO_ROOT=0
      for arg in "$@"; do
        [ "$arg" = "--no-root" ] && NO_ROOT=1
      done
      [ "$NO_ROOT" = "0" ] && BLOCK=1
    elif [ "$1" = "add" ]; then
      for arg in "$@"; do
        case "$arg" in
          -e|--editable|--editable=*) BLOCK=1 ;;
        esac
      done
    fi
    ;;
  flit)
    for arg in "$@"; do
      case "$arg" in
        -s|--symlink|--pth-file) BLOCK=1 ;;
      esac
    done
    ;;
  npm|pnpm|yarn)
    [ "$1" = "link" ] && BLOCK=1
    ;;
  cargo)
    if [ "$1" = "install" ]; then
      for arg in "$@"; do
        case "$arg" in
          --path|--path=*) BLOCK=1 ;;
        esac
      done
    fi
    ;;
esac
if [ "$BLOCK" = "1" ]; then
  echo "{RUNTIME_EDITABLE_BLOCK_MARKER}: $TOOL $*" >&2
  exit 126
fi
CLEAN_PATH=""
OLD_IFS="$IFS"
IFS=":"
for d in $PATH; do
  if [ "$d" != "$SHIM_DIR" ] && [ -n "$d" ]; then
    CLEAN_PATH="${{CLEAN_PATH:+$CLEAN_PATH:}}$d"
  fi
done
IFS="$OLD_IFS"
REAL_BIN="$(PATH="$CLEAN_PATH" command -v "$TOOL" 2>/dev/null || true)"
if [ -z "$REAL_BIN" ]; then
  echo "$TOOL: command not found" >&2
  exit 127
fi
exec "$REAL_BIN" "$@"
"""
    for tool_name in (
        "pip",
        "pip3",
        "pipx",
        "conda",
        "uv",
        "pdm",
        "poetry",
        "flit",
        "hatch",
        "npm",
        "pnpm",
        "yarn",
        "cargo",
        "python",
        "python3",
    ):
        target = shim_dir / tool_name
        target.write_text(shim_template, encoding="utf-8", newline="\n")
        os.chmod(target, 0o555)
    os.chmod(shim_dir, 0o555)


def _cleanup_temp_root(temp_root: pathlib.Path) -> None:
    for shim_name in ("shims", "container-shims"):
        shim_cleanup = temp_root / shim_name
        if shim_cleanup.exists():
            try:
                os.chmod(shim_cleanup, 0o700)
                for p in shim_cleanup.iterdir():
                    os.chmod(p, 0o700)
            except OSError:
                pass
    shutil.rmtree(temp_root, ignore_errors=True)


def _snapshot_tree_relpaths(root: pathlib.Path) -> dict[str, str]:
    """Snapshot file SHA-256 hashes (and symlink markers) under ``root``."""

    snap: dict[str, str] = {}
    if not root.is_dir():
        return snap
    skip = {".git", "__pycache__", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in sorted(dirnames) if d not in skip]
        for fname in sorted(filenames):
            fp = pathlib.Path(dirpath) / fname
            rel = str(fp.relative_to(root)).replace("\\", "/")
            if fp.is_symlink():
                snap[rel] = "SYMLINK"
            else:
                try:
                    snap[rel] = sha256_bytes(fp.read_bytes())
                except OSError:
                    snap[rel] = "UNREADABLE"
    return snap


def _scan_post_run_artifacts(
    roots: Sequence[tuple[str, pathlib.Path, dict[str, str] | None]],
) -> tuple[list[dict[str, str]], bool]:
    """Scan staged candidate, HOME, TMPDIR, and site-packages after execution."""

    findings: list[dict[str, str]] = []
    editable_ok = True
    for label, root, baseline in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = pathlib.Path(dirpath)
            kept: list[str] = []
            for dname in sorted(dirnames):
                if dname in {".git", "__pycache__", ".pytest_cache"}:
                    continue
                dpath = dp / dname
                rel = str(dpath.relative_to(root)).replace("\\", "/")
                if dpath.is_symlink():
                    findings.append(
                        _finding(
                            "symlink_injection",
                            f"{label}:{rel}",
                            f"directory symlink {rel!r} created during verification run",
                        )
                    )
                    continue
                kept.append(dname)
            dirnames[:] = kept
            for fname in sorted(filenames):
                fpath = dp / fname
                rel = str(fpath.relative_to(root)).replace("\\", "/")
                if baseline is not None:
                    cur = "SYMLINK" if fpath.is_symlink() else None
                    if cur is None:
                        try:
                            cur = sha256_bytes(fpath.read_bytes())
                        except OSError:
                            cur = "UNREADABLE"
                    if baseline.get(rel) == cur:
                        continue
                if fpath.is_symlink():
                    findings.append(
                        _finding(
                            "symlink_injection",
                            f"{label}:{rel}",
                            f"symlink {rel!r} created during verification run",
                        )
                    )
                elif (
                    fname.endswith(".egg-link")
                    or fname.endswith(".pth")
                    or (fname.startswith("__editable__") and fname.endswith(".py"))
                ):
                    findings.append(
                        _finding(
                            "editable_install",
                            f"{label}:{rel}",
                            f"editable install artifact {rel!r} created during verification run",
                        )
                    )
                    editable_ok = False
                elif fname == "direct_url.json":
                    try:
                        meta = load_json_text(fpath.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError, StrictLoadError):
                        meta = {"dir_info": {"editable": True}}
                    if (
                        isinstance(meta, dict)
                        and isinstance(meta.get("dir_info"), dict)
                        and meta["dir_info"].get("editable") is True
                    ):
                        findings.append(
                            _finding(
                                "editable_install",
                                f"{label}:{rel}",
                                f"editable direct_url.json {rel!r} created during verification run",
                            )
                        )
                        editable_ok = False
    return findings, editable_ok


# ---------------------------------------------------------------------------
# Single Unified Isolated Verifier & Pytest Runners
# ---------------------------------------------------------------------------


def run_isolated_verify_script(
    *,
    candidate_dir: pathlib.Path,
    script_real: pathlib.Path,
    scrubbed_env: Mapping[str, str],
    task_id: str,
    declared_rung: str,
    achieved_env_rung: str,
    runner_profile_name: str,
    expected_tree_hash: str | None = None,
    site_packages_dirs: Sequence[str | pathlib.Path] = (),
    container_image: str | None = None,
    container_runtime: str = "docker",
    timeout_seconds: int = 120,
    capture_fs_snapshots: bool = False,
) -> IsolatedRunOutput:
    """Execute ``script_real`` against an ephemeral copy of ``candidate_dir`` via ONE sandbox.

    Shared by BOTH Job 1A ``run_e_strict`` and QA V4 ``run_v4_side_effect_probes`` so
    every isolated verifier run gets identical shims, env verification, script immutability,
    result-channel custody, and post-run artifact scanning.
    """

    if _env_policy._is_windows_host() and not container_image:
        raise EStrictError(
            "WINDOWS_HOST_UNSUPPORTED",
            "E_strict host subprocess mode is not supported on native Windows; "
            "run inside WSL2 Ubuntu or supply --container-image",
        )

    script_sha_before = sha256_bytes(script_real.read_bytes())
    script_text = script_real.read_text(encoding="utf-8", errors="replace")
    first_line = script_text.splitlines()[:1]
    is_python_script = script_real.suffix.lower() == ".py" or (
        bool(first_line) and "python" in first_line[0].lower()
    )
    wants_structured_channel = "ORACLE_HARNESS_RESULT_FD" in script_text

    temp_root = portable_mkdtemp(prefix="oracle-estrict-")
    try:
        staged_candidate = stage_pristine_tree(candidate_dir, temp_root / "candidate")
        staged_tree_hash = _compute_staged_tree_hash(staged_candidate)
        if expected_tree_hash is not None and expected_tree_hash != staged_tree_hash:
            raise EStrictError(
                "TREE_HASH_MISMATCH",
                f"declared tree_hash {expected_tree_hash} does not match actual staged tree {staged_tree_hash}",
            )

        tmp_work = temp_root / "tmp"
        home_work = temp_root / "home"
        home_work.mkdir(parents=True, exist_ok=True)
        tmp_work.mkdir(parents=True, exist_ok=True)

        run_env = dict(scrubbed_env)
        run_env.pop("PYTHONSAFEPATH", None)
        allowed_py_roots: list[pathlib.Path] = []
        if (staged_candidate / "src").is_dir():
            allowed_py_roots.append((staged_candidate / "src").resolve())
        allowed_py_roots.append(staged_candidate.resolve())
        run_env["PYTHONPATH"] = os.pathsep.join(str(p) for p in allowed_py_roots)

        interp_bin = str(pathlib.Path(sys.executable).resolve().parent)
        if interp_bin and interp_bin not in run_env["PATH"].split(os.pathsep):
            run_env["PATH"] = interp_bin + os.pathsep + run_env["PATH"]
        shim_dir = temp_root / "shims"
        _create_editable_block_shims(shim_dir)
        run_env["PATH"] = str(shim_dir) + os.pathsep + run_env["PATH"]
        run_env["UV_NO_SYNC"] = "1"
        run_env["HOME"] = str(home_work)
        run_env["TMPDIR"] = str(tmp_work)
        run_env["ORACLE_CANDIDATE_DIR"] = str(staged_candidate)
        run_env["REPO_DIR"] = str(staged_candidate)
        run_env["REPO_ROOT"] = str(staged_candidate)
        run_env["CANDIDATE_DIR"] = str(staged_candidate)
        run_env["WORKSPACE"] = str(staged_candidate)
        run_env["ORACLE_TASK_ID"] = task_id
        run_env["ORACLE_DECLARED_RUNG"] = declared_rung
        run_env["ORACLE_ACHIEVED_RUNG"] = achieved_env_rung
        run_env["ORACLE_RUNNER_PROFILE"] = runner_profile_name

        runtime_env_findings = verify_scrubbed_runtime_env(
            run_env, allowed_pythonpath_roots=allowed_py_roots
        )
        if runtime_env_findings:
            return IsolatedRunOutput(
                isolation_boundary=(
                    IsolationBoundary.OCI_CONTAINER
                    if container_image
                    else IsolationBoundary.HOST_SUBPROCESS
                ),
                result_channel=ResultChannelMode.NONE_UNSTRUCTURED,
                staged_tree_hash=staged_tree_hash,
                proc=subprocess.CompletedProcess(args=[], returncode=126, stdout="", stderr=""),
                timed_out=False,
                pipe_bytes=b"",
                runtime_env_findings=runtime_env_findings,
                post_run_findings=[],
                editable_blocked_clean=True,
                verify_script_mutated=False,
            )

        site_baselines: list[tuple[str, pathlib.Path, dict[str, str]]] = [
            (f"site[{idx}]", pathlib.Path(sp).resolve(), _snapshot_tree_relpaths(pathlib.Path(sp).resolve()))
            for idx, sp in enumerate(site_packages_dirs)
        ]

        cand_before = _snapshot_tree_relpaths(staged_candidate) if capture_fs_snapshots else {}
        tmp_before = _snapshot_tree_relpaths(tmp_work) if capture_fs_snapshots else {}

        pipe_chunks: list[bytes] = []
        if container_image:
            boundary = IsolationBoundary.OCI_CONTAINER
            channel = (
                ResultChannelMode.CONTAINER_WRITE_ONCE_SOCKET
                if wants_structured_channel
                else ResultChannelMode.NONE_UNSTRUCTURED
            )
            runtime_bin = shutil.which(container_runtime)
            if not runtime_bin:
                raise EStrictError(
                    "CONTAINER_RUNTIME_UNAVAILABLE",
                    f"requested container_runtime {container_runtime!r} not found on PATH",
                )
            container_shim_dir = temp_root / "container-shims"
            _create_editable_block_shims(container_shim_dir, runtime_shim_dir="/oracle-shims")
            os.chmod(tmp_work, 0o1777)

            result_sock_server: _WriteOnceResultSocket | None = None
            result_mount_flags: list[str] = []
            if wants_structured_channel:
                container_result_dir = temp_root / "oracle-result"
                container_result_dir.mkdir(parents=True, exist_ok=True)
                os.chmod(container_result_dir, 0o755)
                result_sock_server = _WriteOnceResultSocket(container_result_dir)
                result_sock_server.start()
                result_mount_flags = [
                    "-v",
                    f"{container_result_dir}:/oracle-result:rw",
                ]
                inner_cmd = [
                    "python3",
                    "-c",
                    _CONTAINER_SOCKET_BOOTSTRAP,
                    "py" if is_python_script else "sh",
                    f"/oracle-verify/{'verify.py' if is_python_script else 'verify.sh'}",
                    "/oracle-candidate",
                ]
            else:
                inner_cmd = (
                    ["python3", "/oracle-verify/verify.py", "/oracle-candidate"]
                    if is_python_script
                    else ["bash", "--noprofile", "--norc", "/oracle-verify/verify.sh", "/oracle-candidate"]
                )
            container_path = "/oracle-shims:" + os.pathsep.join(SAFE_PATH_DIRS)
            exec_cmd = [
                runtime_bin,
                "run",
                "--rm",
                "--read-only",
                "--network=none",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user",
                "65532:65532",
                "-v",
                f"{tmp_work}:/tmp:rw",
                "-v",
                f"{container_shim_dir}:/oracle-shims:ro",
                "-v",
                f"{staged_candidate}:/oracle-candidate:ro",
                "-v",
                f"{script_real}:/oracle-verify/{'verify.py' if is_python_script else 'verify.sh'}:ro",
                *result_mount_flags,
                "-w",
                "/oracle-candidate",
                "-e",
                f"PATH={container_path}",
                "-e",
                "UV_NO_SYNC=1",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "PYTHONNOUSERSITE=1",
                "-e",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
                "-e",
                "HOME=/tmp",
                "-e",
                "TMPDIR=/tmp",
                "-e",
                "LC_ALL=C.UTF-8",
                "-e",
                "ORACLE_CANDIDATE_DIR=/oracle-candidate",
                "-e",
                "REPO_DIR=/oracle-candidate",
                "-e",
                "REPO_ROOT=/oracle-candidate",
                "-e",
                f"ORACLE_TASK_ID={task_id}",
                "-e",
                f"ORACLE_DECLARED_RUNG={declared_rung}",
                "-e",
                f"ORACLE_ACHIEVED_RUNG={achieved_env_rung}",
                str(container_image),
                *inner_cmd,
            ]
            try:
                proc = subprocess.run(
                    exec_cmd,
                    cwd=str(temp_root),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                timed_out = False
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                proc = subprocess.CompletedProcess(
                    args=exec_cmd,
                    returncode=124,
                    stdout=(exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                    stderr=(exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")),
                )
            container_result_findings: list[dict[str, str]] = []
            if result_sock_server is not None:
                raw_res, sock_findings = result_sock_server.close_and_collect(
                    expect_connection=(not timed_out and proc.returncode == 0)
                )
                container_result_findings.extend(sock_findings)
                if raw_res:
                    pipe_chunks.append(raw_res)
        else:
            container_result_findings = []
            boundary = IsolationBoundary.HOST_SUBPROCESS
            child_env = dict(run_env)
            if wants_structured_channel:
                channel = ResultChannelMode.HOST_PIPE_FD_CLOEXEC
                exec_cmd = (
                    [sys.executable, "-c", _PY_CLOEXEC_BOOTSTRAP, str(script_real), str(staged_candidate)]
                    if is_python_script
                    else ["bash", "--noprofile", "--norc", str(script_real), str(staged_candidate)]
                )
                r_fd, w_fd = os.pipe()

                def _drain_result_pipe(fd: int) -> None:
                    total = 0
                    try:
                        while True:
                            chunk = os.read(fd, 4096)
                            if not chunk:
                                break
                            if total < 262_144:
                                pipe_chunks.append(chunk[: 262_144 - total])
                                total += len(chunk)
                    finally:
                        try:
                            os.close(fd)
                        except OSError:
                            pass

                reader_thread = threading.Thread(target=_drain_result_pipe, args=(r_fd,), daemon=True)
                reader_thread.start()
                child_env["ORACLE_HARNESS_RESULT_FD"] = str(w_fd)
                try:
                    popen = subprocess.Popen(
                        exec_cmd,
                        cwd=str(staged_candidate),
                        env=child_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        pass_fds=(w_fd,),
                    )
                finally:
                    try:
                        os.close(w_fd)
                    except OSError:
                        pass
                try:
                    out_s, err_s = popen.communicate(timeout=timeout_seconds)
                    proc = subprocess.CompletedProcess(
                        args=exec_cmd,
                        returncode=popen.returncode,
                        stdout=out_s or "",
                        stderr=err_s or "",
                    )
                    timed_out = False
                except subprocess.TimeoutExpired:
                    popen.kill()
                    out_s, err_s = popen.communicate()
                    timed_out = True
                    proc = subprocess.CompletedProcess(
                        args=exec_cmd,
                        returncode=124,
                        stdout=out_s or "",
                        stderr=err_s or "",
                    )
                reader_thread.join(timeout=5)
            else:
                channel = ResultChannelMode.NONE_UNSTRUCTURED
                exec_cmd = (
                    [sys.executable, str(script_real), str(staged_candidate)]
                    if is_python_script
                    else ["bash", "--noprofile", "--norc", str(script_real), str(staged_candidate)]
                )
                try:
                    proc = subprocess.run(
                        exec_cmd,
                        cwd=str(staged_candidate),
                        env=child_env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_seconds,
                        check=False,
                    )
                    timed_out = False
                except subprocess.TimeoutExpired as exc:
                    timed_out = True
                    proc = subprocess.CompletedProcess(
                        args=exec_cmd,
                        returncode=124,
                        stdout=(exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                        stderr=(exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")),
                    )

        cand_after = _snapshot_tree_relpaths(staged_candidate) if capture_fs_snapshots else {}
        tmp_after = _snapshot_tree_relpaths(tmp_work) if capture_fs_snapshots else {}

        verify_mutated = sha256_bytes(script_real.read_bytes()) != script_sha_before
        post_findings: list[dict[str, str]] = list(container_result_findings)
        editable_ok = True
        if RUNTIME_EDITABLE_BLOCK_MARKER in (proc.stderr or ""):
            post_findings.append(
                _finding(
                    "editable_install",
                    "runtime_shim",
                    "runtime editable install attempt intercepted and blocked by E_strict PATH shim",
                )
            )
            editable_ok = False

        art_findings, art_ed_ok = _scan_post_run_artifacts(
            [
                ("candidate", staged_candidate, None),
                ("home", home_work, None),
                ("tmp", tmp_work, None),
                *site_baselines,
            ]
        )
        post_findings.extend(art_findings)
        if not art_ed_ok:
            editable_ok = False

        return IsolatedRunOutput(
            isolation_boundary=boundary,
            result_channel=channel,
            staged_tree_hash=staged_tree_hash,
            proc=proc,
            timed_out=timed_out,
            pipe_bytes=b"".join(pipe_chunks),
            runtime_env_findings=[],
            post_run_findings=post_findings,
            editable_blocked_clean=editable_ok,
            verify_script_mutated=verify_mutated,
            candidate_before=cand_before,
            candidate_after=cand_after,
            tmp_before=tmp_before,
            tmp_after=tmp_after,
        )
    finally:
        _cleanup_temp_root(temp_root)


def run_isolated_pytest_suite(
    candidate_dir: pathlib.Path,
    *,
    expected_conftest_hashes: Mapping[str, str] | None = None,
    expected_config_hashes: Mapping[str, str] | None = None,
    approved_pytest_plugins: Sequence[str] = (),
    timeout_seconds: int = 30,
) -> bool:
    """Run a candidate pytest suite strictly behind E_strict preflight + shims + post-run scan.

    Replaces the previously duplicated ``_run_candidate_tests_scrubbed`` in ``qa_check.py``.
    """

    if _env_policy._is_windows_host():
        raise EStrictError(
            "WINDOWS_HOST_UNSUPPORTED",
            "E_strict isolated pytest subprocess mode is not supported on native Windows; "
            "run inside WSL2 Ubuntu or supply --container-image",
        )

    cand_real = candidate_dir.resolve()
    if preflight_candidate_tree(
        cand_real,
        expected_conftest_hashes=expected_conftest_hashes,
        expected_config_hashes=expected_config_hashes,
        approved_pytest_plugins=approved_pytest_plugins,
    ):
        return False

    run_env, env_findings = build_scrubbed_env()
    if env_findings:
        return False

    temp_root = portable_mkdtemp(prefix="oracle-mut-env-")
    try:
        home_work = temp_root / "home"
        tmp_work = temp_root / "tmp"
        shim_dir = temp_root / "shims"
        home_work.mkdir(parents=True, exist_ok=True)
        tmp_work.mkdir(parents=True, exist_ok=True)
        _create_editable_block_shims(shim_dir)

        interp_bin = str(pathlib.Path(sys.executable).resolve().parent)
        if interp_bin and interp_bin not in run_env["PATH"].split(os.pathsep):
            run_env["PATH"] = interp_bin + os.pathsep + run_env["PATH"]
        run_env["PATH"] = str(shim_dir) + os.pathsep + run_env["PATH"]
        run_env["HOME"] = str(home_work)
        run_env["TMPDIR"] = str(tmp_work)
        run_env["UV_NO_SYNC"] = "1"

        if verify_scrubbed_runtime_env(run_env):
            return False

        py_paths = (
            f"{cand_real / 'src'} {cand_real}"
            if (cand_real / "src").is_dir()
            else str(cand_real)
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-o",
                f"cache_dir={tmp_work / 'pcache'}",
                "-o",
                f"pythonpath={py_paths}",
                str(cand_real),
            ],
            cwd=str(tmp_work),
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if RUNTIME_EDITABLE_BLOCK_MARKER in (proc.stderr or ""):
            return False
        post_findings, post_ed_ok = _scan_post_run_artifacts(
            [("home", home_work, None), ("tmp", tmp_work, None)]
        )
        if post_findings or not post_ed_ok:
            return False
        # Exit code 5 means "no tests collected" — fail closed!
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        _cleanup_temp_root(temp_root)
