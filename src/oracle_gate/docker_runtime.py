"""Container build/run hardening, secret scrubbing, and offline network orchestrator.

Implements SPEC.md §1.4.2 Steps 1, 2a, and 2b, plus RT-03b and RT-03c controls:
- Zero-secret environment guard and deterministic untrusted env scrubbing.
- Container-only Step 1 ``docker build`` command builder forbidding ``--secret``,
  ``--ssh``, ``--allow``, ``network.host``, host bind mounts, and unauthorized or
  secret-shaped ``--build-arg`` keys.
- Digest-pinned Step 2a trusted image pull/build commands with ``--no-cache`` and
  validated ``sha256:<64-hex>`` ``--iidfile`` image IDs.
- Step 2b SUT and trusted (Grader / Digital Twin) ``docker run`` command builders
  enforcing immutable safety constants (``--network=sut-net|none``,
  ``--no-healthcheck``, ``--security-opt=no-new-privileges:true``, memory/CPU/PID
  limits, zero docker.sock / oracle / UDS mounts on SUT, UDS mount strictly on
  Grader & Twin).
"""

from __future__ import annotations

import fnmatch
import os
import pathlib
import re
import subprocess
import tempfile
import time
from typing import Any, Mapping, Protocol, Sequence

from .constants import DEFAULT_BUDGETS

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DockerRuntimeError(RuntimeError):
    """Base error for container build, pull, network, or runtime orchestration."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class SecretIsolationError(DockerRuntimeError):
    """Raised when a forbidden secret variable reaches an untrusted build/grade stage."""

    def __init__(self, message: str) -> None:
        super().__init__("SECRET_ISOLATION_VIOLATION", message)


class ForbiddenDockerFlagError(DockerRuntimeError):
    """Raised when a prohibited Docker flag, mount, network, or build-arg is used."""

    def __init__(self, message: str) -> None:
        super().__init__("FORBIDDEN_DOCKER_FLAG", message)


class UnpinnedImageError(DockerRuntimeError):
    """Raised when a trusted image reference lacks an immutable SHA-256 digest/ID."""

    def __init__(self, message: str) -> None:
        super().__init__("UNPINNED_IMAGE", message)


class SutBuildError(DockerRuntimeError):
    """Raised when Step 1 untrusted container build fails or times out."""

    def __init__(
        self,
        failure_class: str,
        message: str,
        *,
        service_name: str = "",
        returncode: int | None = None,
        stderr: str = "",
    ) -> None:
        if failure_class not in {"SUT_BUILD_FAILED", "SUT_BUILD_TIMEOUT"}:
            raise ValueError(f"invalid SUT build failure_class: {failure_class!r}")
        self.failure_class = failure_class
        self.service_name = service_name
        self.returncode = returncode
        self.stderr = stderr
        super().__init__(failure_class, message)


# ---------------------------------------------------------------------------
# Zero-Secret Guard & Scrubbing (SPEC.md §1.1, §1.4.2 Steps 1 & 2b, RT-03b)
# ---------------------------------------------------------------------------

SAFE_UNTRUSTED_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "VIRTUAL_CLOCK_ISO",
        "TZ",
    }
)

SAFE_UNTRUSTED_ENV_PREFIXES: tuple[str, ...] = ("LC_",)

FORBIDDEN_UNTRUSTED_ENV_PATTERNS: tuple[str, ...] = (
    "ORACLE_JUDGE_*",
    "AUDITOR_*",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "ORACLE_DISPATCH_*",
    "TWIN_DRIFT_*",
    "*_PRIVATE_KEY",
    "*_API_KEY",
    "*_SECRET*",
    "*_TOKEN*",
    "SECRET_*",
    "PRIVATE_KEY*",
)

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", flags=re.IGNORECASE
)

#: Platform tokens GitHub-hosted runners inject into the *host* runner
#: process environment.  They are runner plumbing, not oracle secrets, so
#: the host-environment zero-secret check must not false-trip on them.
#: They must never reach an untrusted subprocess or container: the scrubber
#: and container-env checks keep treating them as forbidden (``*_TOKEN*``),
#: and they are deliberately absent from the safe allowlist above.
_GHA_RUNNER_PLATFORM_ENV_KEYS: frozenset[str] = frozenset(
    {"ACTIONS_RUNTIME_TOKEN", "ACTIONS_ID_TOKEN_REQUEST_TOKEN"}
)


def is_safe_allowlisted_env_key(key: str) -> bool:
    """Return True if ``key`` is in the explicit safe ambient env allowlist."""
    if not isinstance(key, str) or not key:
        return False
    if key in SAFE_UNTRUSTED_ENV_ALLOWLIST:
        return True
    return any(key.startswith(prefix) for prefix in SAFE_UNTRUSTED_ENV_PREFIXES)


def is_forbidden_secret_env_key(key: str) -> bool:
    """Return True if ``key`` matches any forbidden secret variable pattern."""
    if not isinstance(key, str) or not key:
        return False
    if is_safe_allowlisted_env_key(key):
        return False
    upper = key.strip().upper()
    return any(
        fnmatch.fnmatchcase(upper, pattern.upper())
        for pattern in FORBIDDEN_UNTRUSTED_ENV_PATTERNS
    )


def _has_pem_private_key(value: str) -> bool:
    return isinstance(value, str) and bool(_PEM_PRIVATE_KEY_RE.search(value))


def find_forbidden_secret_vars(
    env: Mapping[str, str],
    *,
    exempt_gha_runner_keys: bool = False,
) -> list[str]:
    """Return sorted env variable names that violate zero-secret isolation."""
    offending: set[str] = set()
    for key, val in env.items():
        if _has_pem_private_key(val):
            offending.add(key)
            continue
        if exempt_gha_runner_keys and isinstance(key, str) and key in _GHA_RUNNER_PLATFORM_ENV_KEYS:
            continue
        if is_forbidden_secret_env_key(key):
            offending.add(key)
    return sorted(offending)


def _is_host_runner_env_check(env: Mapping[str, str] | None, *, stage: str) -> bool:
    """True when ``stage`` inspects the host runner environment itself.

    Container-environment stages (``..._container_env``) and the scrubber's
    own post-check must stay strict: runner platform tokens there would leak
    into an untrusted container.  Every other stage inspects the host
    runner (``env=None`` reads ``os.environ``), where the platform tokens
    are expected plumbing and must not false-trip the zero-secret guard.
    """
    if "container_env" in str(stage):
        return False
    if str(stage) == "scrub_untrusted_env":
        return False
    return True


def assert_zero_secrets(
    env: Mapping[str, str] | None = None,
    *,
    stage: str,
) -> None:
    """Fail closed raising ``SecretIsolationError`` if any secret variable is present.

    When inspecting the host runner environment, the GitHub platform tokens
    in ``_GHA_RUNNER_PLATFORM_ENV_KEYS`` are exempt (stock GitHub-hosted
    runners always inject them).  All other forbidden variables -- including
    every other ``*_TOKEN*`` -- still fail closed, and container-env stages
    stay strict for the platform tokens too.
    """
    target_env: Mapping[str, str] = os.environ if env is None else env
    exempt = _is_host_runner_env_check(env, stage=stage)
    offending = find_forbidden_secret_vars(
        target_env, exempt_gha_runner_keys=exempt
    )
    if offending:
        names = ", ".join(offending)
        raise SecretIsolationError(
            f"stage {stage!r} must execute with ZERO secrets, found forbidden env var(s): {names}"
        )


def scrub_untrusted_env(
    base_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a sterile zero-secret environment for Step 1 and Step 2b subprocesses.

    When ``base_env`` is omitted, only explicit safe-allowlisted variables from
    ``os.environ`` are inherited so ambient runner tokens cannot leak. When
    ``base_env`` or ``extra_env`` is provided, every forbidden secret key (or
    value containing PEM private key material) is stripped.
    """
    scrubbed: dict[str, str] = {}
    if base_env is None:
        for key, val in os.environ.items():
            if (
                isinstance(val, str)
                and key not in _GHA_RUNNER_PLATFORM_ENV_KEYS
                and is_safe_allowlisted_env_key(key)
                and not _has_pem_private_key(val)
            ):
                scrubbed[key] = val
    else:
        for key, val in base_env.items():
            if (
                isinstance(key, str)
                and key not in _GHA_RUNNER_PLATFORM_ENV_KEYS
                and isinstance(val, str)
                and not is_forbidden_secret_env_key(key)
                and not _has_pem_private_key(val)
            ):
                scrubbed[key] = val

    if extra_env is not None:
        for key, val in extra_env.items():
            if (
                isinstance(key, str)
                and key not in _GHA_RUNNER_PLATFORM_ENV_KEYS
                and isinstance(val, str)
                and not is_forbidden_secret_env_key(key)
                and not _has_pem_private_key(val)
            ):
                scrubbed[key] = val

    assert_zero_secrets(scrubbed, stage="scrub_untrusted_env")
    return scrubbed


# ---------------------------------------------------------------------------
# Resource Limits, Digest Validation & Flag Guards
# ---------------------------------------------------------------------------

DEFAULT_RESOURCE_LIMITS: dict[str, Any] = {
    "memory": "2g",
    "cpus": "2.0",
    "pids": 256,
    "build_memory": "4g",
    "build_cpus": "2.0",
    "build_pids": 512,
}

DIGEST_PINNED_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:+-]*@sha256:[0-9a-f]{64}$")
IMAGE_ID_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SAFE_BUILD_ARG_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_SAFE_NETWORK_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_SAFE_CONTAINER_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9_.-]+(:[A-Za-z0-9_.-]+)?$")
_SAFE_SERVICE_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")

ALLOWED_SUT_NETWORKS: frozenset[str] = frozenset({"sut-net", "none"})
FORBIDDEN_NETWORKS: frozenset[str] = frozenset({"host", "bridge"})

_FORBIDDEN_BUILD_FLAG_PREFIXES: tuple[str, ...] = (
    "--secret",
    "--ssh",
    "--allow",
    "--mount",
    "--volume",
    "-v",
    "--privileged",
    "--cap-add",
    "--security-opt",
    "--isolation=host",
)

_FORBIDDEN_SUT_RUN_OPTIONS: frozenset[str] = frozenset(
    {
        "-v",
        "--volume",
        "--mount",
        "--privileged",
        "--cap-add",
        "--pid",
        "--ipc",
        "--userns",
        "--device",
        "--add-host",
        "--network",
        "--net",
        "--security-opt",
    }
)

_FORBIDDEN_MOUNT_SUBSTRINGS: tuple[str, ...] = (
    "docker.sock",
    "/var/run",
    "/run/oracle-uds",
    "oracle-uds",
    "oracle_repo",
    "oracle-repo",
    "private_oracle",
    "redteam",
)


def _resolve_resource_limits(
    resource_limits: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    resolved = dict(DEFAULT_RESOURCE_LIMITS)
    cfg_limits: Mapping[str, Any] | None = None
    if isinstance(config, Mapping):
        sec = config.get("security")
        if isinstance(sec, Mapping) and isinstance(sec.get("resource_limits"), Mapping):
            cfg_limits = sec["resource_limits"]
    for source in (cfg_limits, resource_limits):
        if not isinstance(source, Mapping):
            continue
        for key in DEFAULT_RESOURCE_LIMITS:
            val = source.get(key)
            if val is not None:
                resolved[key] = val
    return resolved


def _resolve_workspace_subpath(
    workspace_dir: str | pathlib.Path,
    rel_path: str,
    *,
    label: str,
) -> pathlib.Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ForbiddenDockerFlagError(f"{label} must be a non-empty relative path")
    if rel_path.strip().startswith("-"):
        raise ForbiddenDockerFlagError(f"{label} must not start with '-': {rel_path!r}")
    root = pathlib.Path(workspace_dir).resolve()
    raw = pathlib.Path(rel_path)
    if raw.is_absolute():
        raise ForbiddenDockerFlagError(
            f"{label} must be relative to workspace, got absolute path {rel_path!r}"
        )
    candidate = (root / raw).resolve()
    if candidate != root and root not in candidate.parents:
        raise ForbiddenDockerFlagError(
            f"{label} {rel_path!r} escapes workspace {str(root)!r}"
        )
    return candidate


def _sanitize_cache_slug(slug: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", slug.strip()).strip("-")
    if not cleaned:
        raise ForbiddenDockerFlagError(f"invalid GHA cache scope slug: {slug!r}")
    return cleaned


def _inspect_extra_build_flags(
    flags: Sequence[str], *, permitted_ulimit: str | None = None
) -> None:
    idx = 0
    while idx < len(flags):
        token = flags[idx]
        stripped = token.strip()
        lower = stripped.lower()
        if lower == "--ulimit":
            nxt_raw = flags[idx + 1] if idx + 1 < len(flags) else None
            if permitted_ulimit is not None and nxt_raw == permitted_ulimit:
                idx += 2
                continue
            raise ForbiddenDockerFlagError(
                f"forbidden docker build flag {stripped!r} is prohibited in Step 1/2a"
            )
        if lower.startswith("--ulimit="):
            raise ForbiddenDockerFlagError(
                f"forbidden docker build flag {stripped!r} is prohibited in Step 1/2a"
            )
        for prefix in _FORBIDDEN_BUILD_FLAG_PREFIXES:
            if lower == prefix or lower.startswith(f"{prefix}="):
                raise ForbiddenDockerFlagError(
                    f"forbidden docker build flag {stripped!r} is prohibited in Step 1/2a"
                )
        if lower.split("=", 1)[0] == "--isolation":
            if lower == "--isolation=host" or (
                lower == "--isolation"
                and idx + 1 < len(flags)
                and flags[idx + 1].strip().lower() == "host"
            ):
                raise ForbiddenDockerFlagError(
                    f"host isolation flag {stripped!r} is prohibited in docker build"
                )
        if lower.split("=", 1)[0] == "--build-context":
            raise ForbiddenDockerFlagError(
                f"forbidden docker build flag {stripped!r} is prohibited in Step 1/2a"
            )
        if "network.host" in lower or lower in {"--network=host", "--net=host"}:
            raise ForbiddenDockerFlagError(
                f"host networking flag {stripped!r} is prohibited in docker build"
            )
        if lower in {"--network", "--net"}:
            nxt = flags[idx + 1].strip().lower() if idx + 1 < len(flags) else ""
            if nxt == "host":
                raise ForbiddenDockerFlagError(
                    "host networking (--network host) is prohibited in docker build"
                )
        idx += 1


def validate_digest_pinned_ref(image_ref: str) -> str:
    """Validate ``image_ref`` carries an immutable ``@sha256:<64-lowercase-hex>`` digest."""
    if not isinstance(image_ref, str) or not image_ref.strip():
        raise UnpinnedImageError("image reference must be a non-empty string")
    cleaned = image_ref.strip()
    if cleaned.startswith("-"):
        raise UnpinnedImageError(f"invalid image reference starting with '-': {cleaned!r}")
    if not DIGEST_PINNED_REF_RE.match(cleaned):
        raise UnpinnedImageError(
            f"trusted image reference {cleaned!r} must be pinned to @sha256:<64-hex>"
        )
    return cleaned


def validate_iidfile_image_id(raw_image_id: str) -> str:
    """Validate an image ID read from ``--iidfile`` matches ``^sha256:[0-9a-f]{64}$``."""
    if not isinstance(raw_image_id, str):
        raise UnpinnedImageError("iidfile image ID must be a string")
    cleaned = raw_image_id.strip()
    if not IMAGE_ID_SHA256_RE.match(cleaned):
        raise UnpinnedImageError(
            f"invalid --iidfile digest {cleaned!r}; expected sha256:<64-lowercase-hex>"
        )
    return cleaned


def read_validated_iidfile(iidfile_path: str | pathlib.Path) -> str:
    """Read and validate an immutable ``sha256:<64-hex>`` image ID from ``iidfile_path``."""
    path = pathlib.Path(iidfile_path)
    if not path.is_file():
        raise UnpinnedImageError(f"--iidfile {str(path)!r} was not created by docker build")
    return validate_iidfile_image_id(path.read_text(encoding="utf-8"))


def _verify_dockerfile_from_digests(dockerfile_path: pathlib.Path) -> None:
    """Verify every external ``FROM`` base image in a trusted Dockerfile is digest-pinned."""
    text = dockerfile_path.read_text(encoding="utf-8")
    stage_aliases: set[str] = {"scratch"}
    logical_lines: list[str] = []
    buf = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
            continue
        buf += stripped
        logical_lines.append(buf)
        buf = ""
    if buf:
        logical_lines.append(buf)

    for line in logical_lines:
        tokens = line.split()
        if not tokens or tokens[0].upper() != "FROM":
            continue
        idx = 1
        while idx < len(tokens) and tokens[idx].startswith("--"):
            idx += 1
        if idx >= len(tokens):
            raise UnpinnedImageError(f"malformed FROM instruction in {str(dockerfile_path)!r}")
        base_ref = tokens[idx]
        if base_ref.lower() not in stage_aliases:
            validate_digest_pinned_ref(base_ref)
        if idx + 2 < len(tokens) and tokens[idx + 1].upper() == "AS":
            stage_aliases.add(tokens[idx + 2].lower())


# ---------------------------------------------------------------------------
# Step 1, Step 2a, and Step 2b Command Builders
# ---------------------------------------------------------------------------


def build_service_image_cmd(
    service: Mapping[str, Any],
    workspace_dir: str | pathlib.Path,
    *,
    iidfile_path: str | pathlib.Path,
    image_tag: str | None = None,
    target_stage: str | None = None,
    resource_limits: Mapping[str, Any] | None = None,
    build_args: Mapping[str, str] | None = None,
    gha_cache: bool = False,
    cache_scope_slug: str | None = None,
    extra_flags: Sequence[str] | None = None,
) -> list[str]:
    """Build Step 1 container-only ``docker build`` argv with zero secrets or host mounts."""
    if not isinstance(service, Mapping):
        raise ForbiddenDockerFlagError("service definition must be a mapping")

    service_name = service.get("name")
    if not isinstance(service_name, str) or not service_name.strip():
        raise ForbiddenDockerFlagError("service.name must be a non-empty string")
    if not _SAFE_SERVICE_NAME_RE.match(service_name):
        raise ForbiddenDockerFlagError(
            f"service.name {service_name!r} must match ^[a-z][a-z0-9_-]{{0,63}}$"
        )

    dockerfile_rel = service.get("dockerfile")
    context_rel = service.get("context")
    dockerfile_path = _resolve_workspace_subpath(
        workspace_dir, str(dockerfile_rel or ""), label="service.dockerfile"
    )
    context_path = _resolve_workspace_subpath(
        workspace_dir, str(context_rel or ""), label="service.context"
    )

    if extra_flags:
        _inspect_extra_build_flags(extra_flags)

    allowed_args_raw = service.get("allowed_build_args") or []
    if not isinstance(allowed_args_raw, Sequence) or isinstance(allowed_args_raw, str):
        raise ForbiddenDockerFlagError("service.allowed_build_args must be a list of strings")
    allowed_build_args = {str(item) for item in allowed_args_raw}

    validated_build_args: list[tuple[str, str]] = []
    if build_args:
        for key, val in sorted(build_args.items()):
            if not isinstance(key, str) or not _SAFE_BUILD_ARG_KEY_RE.match(key):
                raise ForbiddenDockerFlagError(f"invalid build-arg key: {key!r}")
            if not isinstance(val, str):
                raise ForbiddenDockerFlagError(
                    f"build-arg {key!r} value must be a string"
                )
            if is_forbidden_secret_env_key(key) or _has_pem_private_key(val):
                raise SecretIsolationError(
                    f"secret-shaped build-arg {key!r} is forbidden in Step 1 docker build"
                )
            if key not in allowed_build_args:
                raise ForbiddenDockerFlagError(
                    f"build-arg {key!r} is not listed in service {service_name!r} allowed_build_args"
                )
            validated_build_args.append((key, val))

    limits = _resolve_resource_limits(resource_limits)
    effective_target = (
        target_stage if target_stage is not None else service.get("target_stage")
    )

    cmd: list[str] = [
        "docker",
        "build",
        "--file",
        str(dockerfile_path),
    ]
    if isinstance(effective_target, str) and effective_target.strip():
        if effective_target.strip().startswith("-"):
            raise ForbiddenDockerFlagError(f"invalid target_stage: {effective_target!r}")
        cmd.extend(["--target", effective_target.strip()])

    try:
        build_cpus = float(limits["build_cpus"])
        build_pids = int(limits["build_pids"])
    except (TypeError, ValueError) as exc:
        raise ForbiddenDockerFlagError(
            f"invalid build resource limits: {limits!r}"
        ) from exc
    if build_cpus <= 0 or build_pids <= 0:
        raise ForbiddenDockerFlagError(
            f"build resource limits must be positive: {limits!r}"
        )
    cpu_period = 100000
    cpu_quota = max(1000, int(round(build_cpus * cpu_period)))
    ulimit_value = f"nproc={build_pids}:{build_pids}"

    cmd.extend(
        [
            "--iidfile",
            str(iidfile_path),
            "--memory",
            str(limits["build_memory"]),
            "--cpu-period",
            str(cpu_period),
            "--cpu-quota",
            str(cpu_quota),
            "--ulimit",
            ulimit_value,
        ]
    )

    if gha_cache:
        slug = _sanitize_cache_slug(cache_scope_slug or service_name)
        cmd.append(f"--cache-from=type=gha,scope=sut-{slug}")
        cmd.append(f"--cache-to=type=gha,mode=min,scope=sut-{slug}")

    if image_tag is not None:
        cleaned_tag = image_tag.strip()
        if not cleaned_tag or cleaned_tag.startswith("-"):
            raise ForbiddenDockerFlagError(f"invalid image_tag: {image_tag!r}")
        cmd.extend(["--tag", cleaned_tag])

    for key, val in validated_build_args:
        cmd.extend(["--build-arg", f"{key}={val}"])

    if extra_flags:
        cmd.extend(extra_flags)

    cmd.append(str(context_path))
    _inspect_extra_build_flags(cmd[2:-1], permitted_ulimit=ulimit_value)
    return cmd


def pull_digest_pinned_image_cmd(image_ref: str) -> list[str]:
    """Build Step 2a ``docker pull`` argv requiring an ``@sha256:<64-hex>`` digest pin."""
    pinned = validate_digest_pinned_ref(image_ref)
    return ["docker", "pull", pinned]


def build_trusted_image_cmd(
    dockerfile: str | pathlib.Path,
    context: str | pathlib.Path,
    *,
    iidfile_path: str | pathlib.Path,
    base_image_refs: Sequence[str] | None = None,
    image_tag: str | None = None,
    target_stage: str | None = None,
    verify_dockerfile_digests: bool = True,
    extra_flags: Sequence[str] | None = None,
) -> list[str]:
    """Build Step 2a trusted Grader/Twin ``docker build --no-cache --iidfile`` argv."""
    if base_image_refs is not None:
        for ref in base_image_refs:
            validate_digest_pinned_ref(ref)

    dockerfile_path = pathlib.Path(dockerfile)
    if str(dockerfile).strip().startswith("-") or str(context).strip().startswith("-"):
        raise ForbiddenDockerFlagError("dockerfile/context path must not start with '-'")

    if verify_dockerfile_digests and dockerfile_path.is_file():
        _verify_dockerfile_from_digests(dockerfile_path)

    if extra_flags:
        _inspect_extra_build_flags(extra_flags)

    cmd: list[str] = [
        "docker",
        "build",
        "--no-cache",
        "--file",
        str(dockerfile_path),
    ]
    if isinstance(target_stage, str) and target_stage.strip():
        if target_stage.strip().startswith("-"):
            raise ForbiddenDockerFlagError(f"invalid target_stage: {target_stage!r}")
        cmd.extend(["--target", target_stage.strip()])

    cmd.extend(["--iidfile", str(iidfile_path)])

    if image_tag is not None:
        cleaned_tag = image_tag.strip()
        if not cleaned_tag or cleaned_tag.startswith("-"):
            raise ForbiddenDockerFlagError(f"invalid image_tag: {image_tag!r}")
        cmd.extend(["--tag", cleaned_tag])

    if extra_flags:
        cmd.extend(extra_flags)

    cmd.append(str(context))
    _inspect_extra_build_flags(cmd[2:-1])
    return cmd


def _validate_sut_network(network: str) -> str:
    if not isinstance(network, str) or not network.strip():
        raise ForbiddenDockerFlagError("container network must be a non-empty string")
    cleaned = network.strip()
    lower = cleaned.lower()
    if (
        lower in FORBIDDEN_NETWORKS
        or lower.startswith("container:")
        or cleaned not in ALLOWED_SUT_NETWORKS
    ):
        raise ForbiddenDockerFlagError(
            f"network {cleaned!r} is forbidden; Step 2b allows only 'sut-net' or 'none'"
        )
    return cleaned


def _reject_all_sut_mounts(mounts: Sequence[str] | None) -> None:
    if not mounts:
        return
    for spec in mounts:
        lower = str(spec).lower()
        for banned in _FORBIDDEN_MOUNT_SUBSTRINGS:
            if banned in lower:
                raise ForbiddenDockerFlagError(
                    f"forbidden mount {spec!r} targeting protected socket/oracle path ({banned})"
                )
        raise ForbiddenDockerFlagError(
            f"host/volume bind mount {spec!r} is forbidden for SUT containers"
        )


def _validate_case_io_dir(host_dir: str | pathlib.Path, *, label: str) -> str:
    raw = str(host_dir).strip()
    if not raw or raw.startswith("-"):
        raise ForbiddenDockerFlagError(f"invalid {label}: {raw!r}")
    lower = raw.lower()
    for banned in _FORBIDDEN_MOUNT_SUBSTRINGS:
        if banned in lower:
            raise ForbiddenDockerFlagError(
                f"{label} {raw!r} must never reference protected path ({banned})"
            )
    if ":" in raw:
        raise ForbiddenDockerFlagError(f"{label} {raw!r} must not contain ':'")
    return raw


def build_sut_run_cmd(
    image: str,
    *,
    network: str = "sut-net",
    container_name: str | None = None,
    resource_limits: Mapping[str, Any] | None = None,
    container_hardening: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    container_env: Mapping[str, str] | None = None,
    mounts: Sequence[str] | None = None,
    case_input_dir: str | pathlib.Path | None = None,
    case_output_dir: str | pathlib.Path | None = None,
    detach: bool = False,
    rm: bool = True,
    command: Sequence[str] | None = None,
    extra_flags: Sequence[str] | None = None,
) -> list[str]:
    """Build Step 2b untrusted SUT ``docker run`` argv with immutable safety constants."""
    if not isinstance(image, str) or not image.strip() or image.strip().startswith("-"):
        raise ForbiddenDockerFlagError(f"invalid SUT image identifier: {image!r}")

    validated_net = _validate_sut_network(network)
    _reject_all_sut_mounts(mounts)

    if extra_flags:
        for flag in extra_flags:
            low = str(flag).strip().lower()
            option = low.split("=", 1)[0]
            if (
                option in _FORBIDDEN_SUT_RUN_OPTIONS
                or "docker.sock" in low
                or "oracle-uds" in low
            ):
                raise ForbiddenDockerFlagError(
                    f"forbidden extra docker run flag {flag!r} on SUT container"
                )

    limits = _resolve_resource_limits(resource_limits, config)

    hardening: Mapping[str, Any] = {}
    if isinstance(config, Mapping):
        sec = config.get("security")
        if isinstance(sec, Mapping) and isinstance(sec.get("container_hardening"), Mapping):
            hardening = sec["container_hardening"]
    if isinstance(container_hardening, Mapping):
        merged_hardening = dict(hardening)
        merged_hardening.update(container_hardening)
        hardening = merged_hardening

    cmd: list[str] = ["docker", "run"]
    if rm:
        cmd.append("--rm")
    if detach:
        cmd.append("--detach")
    if container_name is not None:
        if not _SAFE_CONTAINER_NAME_RE.match(container_name):
            raise ForbiddenDockerFlagError(f"invalid container_name: {container_name!r}")
        cmd.extend(["--name", container_name])

    # Immutable Constants (SPEC.md §1.4 & §1.4.2 Step 2b -- Always ON).
    cmd.extend(
        [
            f"--network={validated_net}",
            "--no-healthcheck",
            "--security-opt=no-new-privileges:true",
            f"--memory={limits['memory']}",
            f"--cpus={limits['cpus']}",
            f"--pids-limit={limits['pids']}",
        ]
    )

    # Opt-in legacy hardening from base_sha's security.container_hardening.
    non_root_user = hardening.get("non_root_user")
    if isinstance(non_root_user, str) and non_root_user.strip():
        user_spec = non_root_user.strip()
        if not _SAFE_USER_RE.match(user_spec):
            raise ForbiddenDockerFlagError(f"invalid non_root_user: {non_root_user!r}")
        cmd.extend(["--user", user_spec])

    if hardening.get("read_only_rootfs") is True:
        cmd.append("--read-only")

    if hardening.get("cap_drop_all") is True:
        cmd.append("--cap-drop=ALL")

    writable_tmpfs = hardening.get("writable_tmpfs")
    if isinstance(writable_tmpfs, Sequence) and not isinstance(writable_tmpfs, str):
        for tmpfs_spec in writable_tmpfs:
            if not isinstance(tmpfs_spec, str) or not tmpfs_spec.strip():
                raise ForbiddenDockerFlagError("writable_tmpfs entries must be non-empty strings")
            cleaned_tmpfs = tmpfs_spec.strip()
            if cleaned_tmpfs.startswith("-"):
                raise ForbiddenDockerFlagError(f"invalid tmpfs spec: {tmpfs_spec!r}")
            cmd.extend(["--tmpfs", cleaned_tmpfs])

    # Optional isolated per-case CLI I/O mounts (SPEC.md §3.3.1), never docker.sock/UDS/oracle.
    if case_input_dir is not None:
        in_dir = _validate_case_io_dir(case_input_dir, label="case_input_dir")
        cmd.extend(["--volume", f"{in_dir}:/oracle-in:ro"])
    if case_output_dir is not None:
        out_dir = _validate_case_io_dir(case_output_dir, label="case_output_dir")
        cmd.extend(["--volume", f"{out_dir}:/oracle-out:rw"])

    if container_env:
        assert_zero_secrets(container_env, stage="step2b_sut_container_env")
        for key, val in sorted(container_env.items()):
            if not _SAFE_BUILD_ARG_KEY_RE.match(key):
                raise ForbiddenDockerFlagError(f"invalid container env key: {key!r}")
            cmd.extend(["--env", f"{key}={val}"])

    if extra_flags:
        cmd.extend(extra_flags)

    cmd.append(image.strip())
    if command:
        cmd.extend(str(arg) for arg in command)

    return cmd


def build_trusted_run_cmd(
    image_id: str,
    *,
    role: str,
    uds_host_dir: str | pathlib.Path = "/run/oracle-uds",
    network: str = "sut-net",
    container_name: str | None = None,
    resource_limits: Mapping[str, Any] | None = None,
    container_env: Mapping[str, str] | None = None,
    readonly_mounts: Sequence[tuple[str | pathlib.Path, str]] | None = None,
    detach: bool = False,
    rm: bool = True,
    command: Sequence[str] | None = None,
) -> list[str]:
    """Build Step 2b trusted Grader or Digital Twin ``docker run`` argv.

    Requires ``image_id`` to be an immutable ``sha256:<64-hex>`` ID read from
    ``--iidfile`` and mounts ``/run/oracle-uds`` strictly into ``grader`` and
    ``twin`` containers (never ``sut`` or ``chromium``).
    """
    if role not in {"grader", "twin"}:
        raise ForbiddenDockerFlagError(
            f"UDS socket mount is permitted strictly for 'grader' or 'twin', got role={role!r}"
        )
    validated_id = validate_iidfile_image_id(image_id)
    validated_net = _validate_sut_network(network)
    limits = _resolve_resource_limits(resource_limits)

    uds_dir_str = str(uds_host_dir).strip()
    if not uds_dir_str or uds_dir_str.startswith("-") or "docker.sock" in uds_dir_str.lower():
        raise ForbiddenDockerFlagError(f"invalid uds_host_dir: {uds_host_dir!r}")

    cmd: list[str] = ["docker", "run"]
    if rm:
        cmd.append("--rm")
    if detach:
        cmd.append("--detach")
    if container_name is not None:
        if not _SAFE_CONTAINER_NAME_RE.match(container_name):
            raise ForbiddenDockerFlagError(f"invalid container_name: {container_name!r}")
        cmd.extend(["--name", container_name])

    cmd.extend(
        [
            f"--network={validated_net}",
            "--no-healthcheck",
            "--security-opt=no-new-privileges:true",
            f"--memory={limits['memory']}",
            f"--cpus={limits['cpus']}",
            f"--pids-limit={limits['pids']}",
            "--volume",
            f"{uds_dir_str}:/run/oracle-uds",
        ]
    )

    if readonly_mounts:
        for host_src, container_dst in readonly_mounts:
            src_str = str(host_src).strip()
            dst_str = str(container_dst).strip()
            if (
                not src_str
                or not dst_str.startswith("/")
                or "docker.sock" in src_str.lower()
                or "docker.sock" in dst_str.lower()
            ):
                raise ForbiddenDockerFlagError(
                    f"invalid trusted readonly mount: {src_str!r} -> {dst_str!r}"
                )
            cmd.extend(["--volume", f"{src_str}:{dst_str}:ro"])

    if container_env:
        assert_zero_secrets(container_env, stage=f"step2b_{role}_container_env")
        for key, val in sorted(container_env.items()):
            if not _SAFE_BUILD_ARG_KEY_RE.match(key):
                raise ForbiddenDockerFlagError(f"invalid container env key: {key!r}")
            cmd.extend(["--env", f"{key}={val}"])

    cmd.append(validated_id)
    if command:
        cmd.extend(str(arg) for arg in command)
    return cmd


# ---------------------------------------------------------------------------
# Injectable Docker Executor & Step 1 / Step 2b Lifecycle Orchestrator
# ---------------------------------------------------------------------------


class DockerExecutor(Protocol):
    """Protocol abstracting ``docker`` CLI execution for offline/sandbox hosts."""

    def run(
        self,
        cmd: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | pathlib.Path | None = None,
    ) -> subprocess.CompletedProcess[str]: ...


class SubprocessDockerExecutor:
    """Production ``DockerExecutor`` invoking the ``docker`` CLI via ``subprocess.run``."""

    def run(
        self,
        cmd: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        cwd: str | pathlib.Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(cmd),
            env=dict(env) if env is not None else None,
            timeout=timeout,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=False,
        )


def _validate_internal_network_name(name: str) -> str:
    if not isinstance(name, str) or not _SAFE_NETWORK_NAME_RE.match(name):
        raise ForbiddenDockerFlagError(f"invalid internal network name: {name!r}")
    if name.lower() in {"host", "bridge", "none"}:
        raise ForbiddenDockerFlagError(
            f"reserved Docker network name {name!r} cannot be created as --internal"
        )
    return name


class DockerOrchestrator:
    """Orchestrates Step 1 untrusted image builds and Step 2b ``--internal`` networking."""

    def __init__(
        self,
        executor: DockerExecutor | None = None,
        *,
        base_env: Mapping[str, str] | None = None,
    ) -> None:
        self.executor: DockerExecutor = (
            executor if executor is not None else SubprocessDockerExecutor()
        )
        self._base_env = base_env

    def _sterile_env(self, *, stage: str) -> dict[str, str]:
        env = scrub_untrusted_env(self._base_env)
        assert_zero_secrets(env, stage=stage)
        return env

    def create_internal_network(
        self, name: str = "sut-net", *, timeout: float = 30.0
    ) -> subprocess.CompletedProcess[str]:
        """Create an offline ``--internal`` Docker network blocking egress & metadata IPs."""
        valid_name = _validate_internal_network_name(name)
        env = self._sterile_env(stage="step2b_create_network")
        cmd = ["docker", "network", "create", "--internal", valid_name]
        completed = self.executor.run(cmd, env=env, timeout=timeout)
        if completed.returncode != 0:
            raise DockerRuntimeError(
                "DOCKER_NETWORK_CREATE_FAILED",
                f"failed to create --internal network {valid_name!r}: {(completed.stderr or '').strip()}",
            )
        return completed

    def remove_network(
        self, name: str = "sut-net", *, timeout: float = 30.0
    ) -> subprocess.CompletedProcess[str]:
        """Remove an isolated Docker network created for Step 2b."""
        valid_name = _validate_internal_network_name(name)
        env = self._sterile_env(stage="step2b_remove_network")
        cmd = ["docker", "network", "rm", valid_name]
        return self.executor.run(cmd, env=env, timeout=timeout)

    def build_services(
        self,
        workspace_dir: str | pathlib.Path,
        config: Mapping[str, Any],
        *,
        build_unit_test_stage: bool = True,
        rc_workspace_dir: str | pathlib.Path | None = None,
        timeout_seconds: float | None = None,
        gha_cache: bool = False,
        cache_scope_slug: str | None = None,
        iid_dir: str | pathlib.Path | None = None,
    ) -> dict[str, str]:
        """Execute Step 1 container-only ``services[]`` (+ unit-test & RC) builds.

        Enforces ``budgets.max_sut_build_seconds``, zero secrets in subprocess
        ``env``, and maps timeouts to ``SUT_BUILD_TIMEOUT`` and non-zero build
        exit codes to ``SUT_BUILD_FAILED``.
        """
        env = self._sterile_env(stage="step1_build_services")
        limits = _resolve_resource_limits(config=config)

        if timeout_seconds is not None:
            budget_seconds = float(timeout_seconds)
        else:
            budgets = config.get("budgets") if isinstance(config, Mapping) else None
            raw_budget = (
                budgets.get("max_sut_build_seconds")
                if isinstance(budgets, Mapping)
                else None
            )
            default_build = int(DEFAULT_BUDGETS["max_sut_build_seconds"])
            budget_val = int(raw_budget) if isinstance(raw_budget, int) else default_build
            budget_seconds = float(max(60, min(1800, budget_val)))

        services_raw = config.get("services") if isinstance(config, Mapping) else None
        services = [
            svc for svc in (services_raw or []) if isinstance(svc, Mapping)
        ]

        created_temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if iid_dir is None:
            created_temp_dir = tempfile.TemporaryDirectory(prefix="oracle-iid-")
            iid_root = pathlib.Path(created_temp_dir.name)
        else:
            iid_root = pathlib.Path(iid_dir)
            iid_root.mkdir(parents=True, exist_ok=True)

        built_images: dict[str, str] = {}
        started_monotonic = time.monotonic()

        def _remaining_timeout(service_label: str) -> float:
            elapsed = time.monotonic() - started_monotonic
            remaining = budget_seconds - elapsed
            if remaining <= 0:
                raise SutBuildError(
                    "SUT_BUILD_TIMEOUT",
                    f"Step 1 build budget ({budget_seconds}s) exhausted before building {service_label!r}",
                    service_name=service_label,
                )
            return remaining

        def _run_one_build(
            svc: Mapping[str, Any],
            ws: str | pathlib.Path,
            *,
            key_name: str,
            iid_filename: str,
            stage_override: str | None = None,
            use_gha_cache: bool = False,
        ) -> None:
            iid_path = iid_root / iid_filename
            scope = cache_scope_slug if cache_scope_slug else key_name
            cmd = build_service_image_cmd(
                svc,
                ws,
                iidfile_path=iid_path,
                target_stage=stage_override,
                resource_limits=limits,
                gha_cache=use_gha_cache,
                cache_scope_slug=scope,
            )
            rem = _remaining_timeout(key_name)
            try:
                completed = self.executor.run(
                    cmd,
                    env=env,
                    timeout=rem,
                    cwd=ws,
                )
            except subprocess.TimeoutExpired as exc:
                raise SutBuildError(
                    "SUT_BUILD_TIMEOUT",
                    f"Step 1 docker build timed out for {key_name!r} after {rem:.2f}s",
                    service_name=key_name,
                ) from exc

            if completed.returncode != 0:
                raise SutBuildError(
                    "SUT_BUILD_FAILED",
                    f"Step 1 docker build failed for {key_name!r} with exit code {completed.returncode}",
                    service_name=key_name,
                    returncode=completed.returncode,
                    stderr=completed.stderr or "",
                )
            built_images[key_name] = read_validated_iidfile(iid_path)

        try:
            services_by_name: dict[str, Mapping[str, Any]] = {}
            for svc in services:
                name = str(svc.get("name") or "")
                if not _SAFE_SERVICE_NAME_RE.match(name):
                    raise ForbiddenDockerFlagError(
                        f"service.name {name!r} must match ^[a-z][a-z0-9_-]{{0,63}}$"
                    )
                services_by_name[name] = svc
                _run_one_build(
                    svc,
                    workspace_dir,
                    key_name=name,
                    iid_filename=f"service-{name}.iid",
                    use_gha_cache=gha_cache,
                )

            unit_cfg = config.get("unit_tests") if isinstance(config, Mapping) else None
            if isinstance(unit_cfg, Mapping) and isinstance(unit_cfg.get("service"), str):
                ut_service_name = unit_cfg["service"]
                ut_service = services_by_name.get(ut_service_name)
                if ut_service is None:
                    raise SutBuildError(
                        "SUT_BUILD_FAILED",
                        f"unit_tests.service {ut_service_name!r} is not declared in services[]",
                        service_name=ut_service_name,
                    )
                ut_stage = unit_cfg.get("target_stage")
                effective_ut_stage = (
                    ut_stage
                    if isinstance(ut_stage, str) and ut_stage.strip()
                    else ut_service.get("target_stage")
                )

                if build_unit_test_stage:
                    if effective_ut_stage == ut_service.get("target_stage") and ut_service_name in built_images:
                        built_images["unit_tests"] = built_images[ut_service_name]
                    else:
                        _run_one_build(
                            ut_service,
                            workspace_dir,
                            key_name="unit_tests",
                            iid_filename="unit-tests.iid",
                            stage_override=(
                                str(effective_ut_stage)
                                if isinstance(effective_ut_stage, str)
                                else None
                            ),
                            use_gha_cache=gha_cache,
                        )

                if rc_workspace_dir is not None:
                    _run_one_build(
                        ut_service,
                        rc_workspace_dir,
                        key_name="rc-image",
                        iid_filename="rc-image.iid",
                        stage_override=(
                            str(effective_ut_stage)
                            if isinstance(effective_ut_stage, str)
                            else None
                        ),
                        use_gha_cache=False,
                    )

            return built_images
        finally:
            if created_temp_dir is not None:
                created_temp_dir.cleanup()
