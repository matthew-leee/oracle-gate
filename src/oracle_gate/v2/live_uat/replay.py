"""Shared pristine-workspace staging & deterministic failure replay across Job 1B modes."""

from __future__ import annotations

import contextlib
import pathlib
import shutil
import subprocess
from typing import Any, Iterator, Mapping, Sequence

from ...yaml_io import canonical_sha256, sha256_text
from ..substrate.env_policy import portable_mkdtemp


def copy_pristine_workspace(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Copy a workspace into a fresh ephemeral dir without dereferencing symlinks or copying VCS/cache state."""

    if src.is_dir():
        shutil.copytree(
            src,
            dst,
            dirs_exist_ok=True,
            symlinks=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".venv"),
        )


@contextlib.contextmanager
def ephemeral_pristine_workspace(src: pathlib.Path, *, prefix: str) -> Iterator[pathlib.Path]:
    """Context manager yielding an isolated copy of ``src`` in ``/tmp`` and removing it on exit."""

    run_dir = portable_mkdtemp(prefix=prefix)
    try:
        copy_pristine_workspace(src, run_dir)
        yield run_dir
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def replay_subprocess_steps_clean(
    *,
    mode: str,
    src_cwd: pathlib.Path,
    steps: Sequence[Mapping[str, Any]],
    first_fail_index: int,
    original_exit_code: int,
    env: Mapping[str, str],
    original_stdout_sha256: str | None = None,
    original_stderr_sha256: str | None = None,
    is_containerized: bool = False,
    default_timeout: float = 30.0,
    prefix: str = "oracle-replay-",
) -> dict[str, Any]:
    """Replay steps ``1..first_fail_index`` in a fresh ephemeral copy of untouched ``src_cwd``.

    Honestly distinguishes host ephemeral workspace replay from actual OCI container replay,
    and matches output/error hashes in addition to exit codes when provided.
    """

    prefix_steps = list(steps[:first_fail_index])
    with ephemeral_pristine_workspace(src_cwd, prefix=prefix) as replay_dir:
        replayed_rc: int | None = None
        replayed_stdout_sha: str | None = None
        replayed_stderr_sha: str | None = None
        for step in prefix_steps:
            rproc = subprocess.run(
                [str(a) for a in (step.get("argv") or [])],
                input=str(step.get("stdin", "")),
                cwd=str(replay_dir),
                env=dict(env),
                capture_output=True,
                text=True,
                timeout=float(step.get("timeout_seconds", default_timeout)),
                check=False,
            )
            replayed_rc = rproc.returncode
            replayed_stdout_sha = sha256_text(rproc.stdout)
            replayed_stderr_sha = sha256_text(rproc.stderr)

    rc_matches = replayed_rc == original_exit_code
    stdout_matches = (
        original_stdout_sha256 is None or replayed_stdout_sha == original_stdout_sha256
    )
    stderr_matches = (
        original_stderr_sha256 is None or replayed_stderr_sha == original_stderr_sha256
    )
    reproduced = bool(rc_matches and stdout_matches and stderr_matches)

    replay_script = {
        "schema_version": "2.0",
        "mode": mode,
        "steps": [
            {"argv": [str(a) for a in (s.get("argv") or [])], "stdin": str(s.get("stdin", ""))}
            for s in prefix_steps
        ],
    }
    return {
        "clean_workspace_replayed": True,
        "clean_container_replayed": bool(is_containerized),
        "replay_isolation_mode": "oci_container" if is_containerized else "host_ephemeral_workspace",
        "reproduced": reproduced,
        "exit_code_matches": rc_matches,
        "stdout_hash_matches": stdout_matches,
        "stderr_hash_matches": stderr_matches,
        "original_exit_code": original_exit_code,
        "replayed_exit_code": replayed_rc,
        "original_stdout_sha256": original_stdout_sha256,
        "replayed_stdout_sha256": replayed_stdout_sha,
        "original_stderr_sha256": original_stderr_sha256,
        "replayed_stderr_sha256": replayed_stderr_sha,
        "replay_script": replay_script,
        "replay_script_sha256": canonical_sha256(replay_script),
    }
