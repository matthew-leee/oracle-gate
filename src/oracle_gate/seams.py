"""Pluggable out-of-process runtime seams (SPEC sections 3.3, 3.3.1, 3.3.2, 4.2.1).

Lifecycle per seam: ``prepare(registry_scenario, state_init)`` ->
``invoke(case_input)`` -> ``observe(raw_evidence)`` -> ``reset()``.
The factory at the bottom returns a callable with the exact
``invoke_seam(seam_name, case_payload, case_meta)`` shape consumed by
``hypothesis_grader.grade_contract_holdouts``.

Two execution backends exist for each seam type:

* Docker container mode (production default when a service image id and an
  executor are present): SUT containers run via ``build_sut_run_cmd`` with
  ``--network=none`` (or ``sut-net`` when Twins are attached), per-case
  ``/oracle-in:ro`` / ``/oracle-out:rw`` mounts, and never any host, oracle
  repo, UDS, or docker.sock mount.
* Local subprocess mode (offline / toy execution): the configured command
  runs directly in a scrubbed subprocess, or for HTTP a live local server is
  launched / contacted at ``127.0.0.1`` paired with live Digital Twins over
  UDS and the in-memory role-separated Postgres backend.
"""

from __future__ import annotations

import copy
import http.client
import json
import os
import pathlib
import re
import shlex
import socket
import subprocess
import tempfile
import time
import urllib.parse
from typing import Any, Callable, Mapping, Sequence

from .capabilities import UNSUPPORTED_SEAM_TYPES
from .constants import ALLOWED_FAILURE_CLASSES
from .docker_runtime import (
    DockerOrchestrator,
    SubprocessDockerExecutor,
    assert_zero_secrets,
    build_sut_run_cmd,
    build_trusted_run_cmd,
    scrub_untrusted_env,
    validate_iidfile_image_id,
)
from .postgres_views import (
    DbViewTamperedError,
    UnsupportedCapabilityError,
    check_db_service_config,
    evaluate_db_view_assertions,
    snapshot_oracle_views,
)
from .uds_twin import DigitalTwinServer, TwinAssertionError, TwinUdsClient

_ALLOWED_SET = frozenset(ALLOWED_FAILURE_CLASSES)
_STARTUP_MARKERS = (
    "importerror",
    "modulenotfounderror",
    "syntaxerror",
    "indentationerror",
    "taberror",
    "cannot find module",
    "err_module_not_found",
    "command not found",
    "exec format error",
    "no module named",
)
_SIGNAL_EXITS = frozenset({137, 138, 139, 143})
_UNSUPPORTED_CODE = "UNSUPPORTED_CAPABILITY"


class SeamError(RuntimeError):
    """Fail-closed seam preparation / capability error."""

    def __init__(self, code: str, message: str, *, failure_class: str | None = None):
        self.code = code
        self.failure_class = failure_class or code
        super().__init__(f"{code}: {message}")


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _first(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _truthy(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no"}:
            return False
    if isinstance(value, int) and not isinstance(value, bool):
        return bool(value)
    return None


def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    if isinstance(value, float) and float(value).is_integer():
        return int(value)
    return None


# ---------------------------------------------------------------------------
# Process-health classification (SPEC section 4.2.1)
# ---------------------------------------------------------------------------


def classify_observation(
    observation: Any = None,
    raw: Any = None,
    *,
    crash_is_defect: bool = False,
    red_proof_mode: str | None = None,
    ac_kind: str | None = None,
    change_type: str | None = None,
    expect_json: bool | None = None,
    sut_healthy: Any = None,
    http_status: Any = None,
    exit_code: Any = None,
    timeout: Any = None,
    stderr: str | None = None,
    stdout_text: str | None = None,
    cli_runtime_exception: Any = None,
    expect_status: Any = None,
    **hints: Any,
) -> dict[str, Any]:
    """Classify one raw observation into a fixed failure class.

    Returns a rich mapping with ``failure_class`` (``None`` on a clean
    observation), ``result`` / ``classification`` / ``code`` aliases,
    ``sut_healthy``, ``reason``, and the extracted health fields.
    Precedence mirrors the Red-Proof decision engine: signals and startup
    failures first, then live-SUT HTTP 500 / CLI runtime exceptions gated by
    ``crash_is_defect``, then missing-capability 404 handling.
    """

    obs: dict[str, Any] = {}
    for source in (observation, raw, hints):
        if isinstance(source, Mapping):
            obs.update(dict(source))
    # CompletedProcess-like objects.
    if observation is not None and not isinstance(observation, Mapping):
        rc = getattr(observation, "returncode", None)
        if rc is not None and exit_code is None:
            exit_code = rc
        if stderr is None:
            stderr = getattr(observation, "stderr", None) or ""

    if exit_code is None:
        exit_code = _coerce_int(obs.get("exit_code"))
        if exit_code is None and isinstance(obs.get("stdout"), Mapping):
            exit_code = _coerce_int(obs["stdout"].get("exit_code"))
    else:
        exit_code = _coerce_int(exit_code)

    if http_status is None:
        http_status = _coerce_int(obs.get("http_status"))
        if http_status is None and isinstance(obs.get("response"), Mapping):
            http_status = _coerce_int(obs["response"].get("status"))
        if http_status is None and isinstance(obs.get("status"), int):
            http_status = int(obs["status"])
    else:
        http_status = _coerce_int(http_status)

    if expect_status is None:
        expect_status = hints.get("expected_status")
    expect_status_int = _coerce_int(expect_status)

    healthy = _truthy(sut_healthy)
    if healthy is None:
        healthy = _truthy(obs.get("sut_healthy"))

    stderr_text = stderr if stderr is not None else ""
    if not stderr_text and isinstance(obs.get("stderr"), str):
        stderr_text = obs["stderr"]
    if not stderr_text:
        parts = [
            str(obs.get(key) or "")
            for key in ("stderr", "exception", "error", "exception_type", "stderr_summary", "reason")
        ]
        stderr_text = " ".join(p for p in parts if p)
    stdout_raw = stdout_text
    if stdout_raw is None and isinstance(obs.get("stdout"), Mapping):
        val = obs["stdout"].get("text")
        stdout_raw = val if isinstance(val, str) else None
    if stdout_raw is None and isinstance(obs.get("text"), str):
        stdout_raw = obs["text"]
    stdout_raw = stdout_raw or ""

    timeout_flag = _truthy(timeout)
    if timeout_flag is None:
        timeout_flag = _truthy(obs.get("timeout"))
    if timeout_flag is None and isinstance(obs.get("timeout"), str) and obs["timeout"].strip():
        timeout_flag = True
    if exit_code == 124:
        timeout_flag = True

    lowered = stderr_text.lower()
    startup = exit_code in (126, 127) or any(m in lowered for m in _STARTUP_MARKERS)
    if _truthy(obs.get("boot_crash")) or _truthy(obs.get("startup_failure")):
        startup = True
    signal = (
        (exit_code is not None and (exit_code < 0 or exit_code in _SIGNAL_EXITS))
        or obs.get("oom_killed") is True
    )

    runtime_exc = _truthy(cli_runtime_exception)
    if runtime_exc is None:
        runtime_exc = _truthy(obs.get("cli_runtime_exception"))
    if runtime_exc is None:
        runtime_exc = "traceback (most recent call last)" in lowered and not startup

    if expect_json is None:
        expect_json = _truthy(obs.get("expect_json")) or _truthy(hints.get("json_expected"))
        if expect_json is None:
            expect_json = False

    crash_flag = bool(crash_is_defect or obs.get("crash_is_defect") is True)
    mode = red_proof_mode or obs.get("red_proof_mode")
    kind = ac_kind or obs.get("ac_kind")
    ctype = change_type or obs.get("change_type")

    failure: str | None = None
    reason = ""
    new_healthy = healthy

    response_text = ""
    if isinstance(obs.get("response"), Mapping):
        val = obs["response"].get("text")
        response_text = val if isinstance(val, str) else ""
    if not response_text and isinstance(obs.get("response"), Mapping):
        try:
            response_text = json.dumps(obs["response"].get("json"), sort_keys=True)
        except Exception:
            response_text = ""

    if obs.get("db_view_tampered") is True:
        failure, reason = "DB_VIEW_TAMPERED", "oracle view integrity check failed"
        if new_healthy is None:
            new_healthy = True
    elif timeout_flag:
        failure, reason = "CASE_TIMEOUT", "case timed out"
        new_healthy = False
    elif signal:
        failure, reason = "SUT_CRASH_SIGNAL", "SUT terminated by signal"
        new_healthy = False
    elif startup:
        failure, reason = "HARNESS_OR_STARTUP_FAILURE", "SUT failed to start"
        new_healthy = False
    elif http_status == 500 and expect_status_int != 500:
        if healthy is False:
            failure, reason = "HARNESS_OR_STARTUP_FAILURE", "HTTP 500 on unhealthy SUT"
        elif crash_flag:
            failure, reason = "BEHAVIORAL_ASSERTION_FAILURE", "HTTP 500 on live healthy SUT"
            new_healthy = True
        elif healthy is True:
            failure, reason = "HARNESS_OR_STARTUP_FAILURE", "HTTP 500 without crash_is_defect"
        else:
            failure, reason = "HARNESS_OR_STARTUP_FAILURE", "HTTP 500 without crash_is_defect"
            new_healthy = True
    elif runtime_exc:
        if healthy is False:
            failure, reason = "HARNESS_OR_STARTUP_FAILURE", "CLI runtime exception on unhealthy SUT"
        elif crash_flag:
            failure, reason = "BEHAVIORAL_ASSERTION_FAILURE", "CLI runtime exception on live SUT"
            new_healthy = True
        else:
            failure, reason = "HARNESS_OR_STARTUP_FAILURE", "CLI runtime exception without crash_is_defect"
            if new_healthy is None:
                new_healthy = True
    elif (
        http_status in (404, 501)
        or "not implemented" in (response_text + " " + stderr_text).lower()
        or "notimplemented" in (response_text + " " + stderr_text).lower()
    ) and mode == "missing_capability" and kind != "preserve" and ctype in {"feature", None}:
        if http_status in (404, 501) or "notimplemented" in (response_text + " " + stderr_text).lower():
            failure, reason = "MISSING_CAPABILITY", "capability missing on feature"
            new_healthy = True if new_healthy is None else new_healthy
    elif expect_json and exit_code == 0 and stdout_raw.strip():
        try:
            json.loads(stdout_raw)
        except Exception:
            failure, reason = "SUT_NON_JSON_OUTPUT", "stdout is not parseable JSON"
            if new_healthy is None:
                new_healthy = False
    if failure is None:
        explicit = obs.get("failure_class")
        if isinstance(explicit, str) and explicit.strip().upper() in _ALLOWED_SET:
            cand = explicit.strip().upper()
            # A pre-set crash/harness class only sticks when it agrees with
            # the health signals above; behavioral on an unhealthy SUT and
            # crash classes already handled take precedence.
            if cand == "BEHAVIORAL_ASSERTION_FAILURE" and healthy is False:
                failure, reason = "HARNESS_OR_STARTUP_FAILURE", "behavioral claim on unhealthy SUT"
                new_healthy = False
            elif cand not in {"PASS"}:
                failure, reason = cand, "observation reported a failure class"

    result = failure or "PASS"
    return {
        "failure_class": failure,
        "result": result,
        "classification": result,
        "code": failure or "PASS",
        "sut_healthy": new_healthy,
        "reason": reason,
        "http_status": http_status,
        "exit_code": exit_code,
        "timeout": bool(timeout_flag),
        "cli_runtime_exception": bool(runtime_exc),
        "boot_crash": bool(startup),
        "startup_failure": bool(startup),
        "crash_is_defect": crash_flag,
        "red_proof_mode": mode,
    }


# ---------------------------------------------------------------------------
# Dataset resolution
# ---------------------------------------------------------------------------


def resolve_dataset_path(ref: Any, dataset_roots: Sequence[Any] | None) -> pathlib.Path:
    """Resolve ``ref`` safely inside one of ``dataset_roots`` (no traversal)."""

    if not isinstance(ref, str) or not ref.strip():
        raise SeamError("HARNESS_OR_STARTUP_FAILURE", "dataset_ref must be a non-empty string",
                        failure_class="HARNESS_OR_STARTUP_FAILURE")
    roots: list[pathlib.Path] = []
    for root in dataset_roots or []:
        if root is None:
            continue
        roots.append(pathlib.Path(root).expanduser())
    candidate_raw = pathlib.Path(ref)
    if not roots:
        cand = candidate_raw.resolve() if candidate_raw.is_absolute() else (pathlib.Path.cwd() / candidate_raw).resolve()
        if cand.is_file():
            return cand
        raise SeamError("HARNESS_OR_STARTUP_FAILURE", f"dataset {ref!r} not found",
                        failure_class="HARNESS_OR_STARTUP_FAILURE")
    for root in roots:
        root_resolved = root.resolve()
        cand = candidate_raw if candidate_raw.is_absolute() else root_resolved / candidate_raw
        resolved = cand.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError:
            continue
        if resolved.is_file():
            return resolved
    raise SeamError("HARNESS_OR_STARTUP_FAILURE", f"dataset {ref!r} escapes dataset roots or not found",
                    failure_class="HARNESS_OR_STARTUP_FAILURE")


# ---------------------------------------------------------------------------
# Twin scenario helpers
# ---------------------------------------------------------------------------


def _normalize_twin_spec(spec: Any) -> list[dict[str, Any]]:
    if spec is None:
        return []
    if isinstance(spec, str):
        return [{"twin": None, "registry_scenario": spec}]
    if isinstance(spec, Mapping):
        if any(k in spec for k in ("registry_scenario", "scenario", "twin")) and (
            "registry_scenario" in spec or "scenario" in spec
        ):
            return [dict(spec)]
        # Mapping of twin name -> scenario name / spec.
        out: list[dict[str, Any]] = []
        for twin_name, value in spec.items():
            if isinstance(value, str):
                out.append({"twin": str(twin_name), "registry_scenario": value})
            elif isinstance(value, Mapping):
                entry = dict(value)
                entry.setdefault("twin", str(twin_name))
                out.append(entry)
        return out
    if isinstance(spec, (list, tuple)):
        out2: list[dict[str, Any]] = []
        for item in spec:
            out2.extend(_normalize_twin_spec(item))
        return out2
    return []


def _twin_clients_from(value: Any) -> dict[str, Any]:
    """Accept clients, servers, or a single client/server and normalize."""

    clients: dict[str, Any] = {}
    if value is None:
        return clients
    if isinstance(value, Mapping):
        items = value.items()
    elif isinstance(value, (list, tuple)):
        items = [(None, v) for v in value]
    else:
        items = [(None, value)]
    for key, item in items:
        if isinstance(item, DigitalTwinServer):
            name = getattr(item, "twin_name", None) or (str(key) if key else "twin")
            clients[str(name)] = TwinUdsClient(item.uds_path)
            clients.setdefault("_servers", {})[str(name)] = item  # type: ignore[assignment]
        elif isinstance(item, TwinUdsClient):
            name = str(key) if key else None
            if name is None:
                try:
                    health_name = None
                except Exception:
                    health_name = None
                name = "twin"
            clients[str(name)] = item
        elif item is not None and hasattr(item, "activate_scenario"):
            # Duck-typed client (test doubles).
            clients[str(key) if key else "twin"] = item
        elif item is not None:
            clients[str(key) if key else "twin"] = item
    return clients


# ---------------------------------------------------------------------------
# Seam context
# ---------------------------------------------------------------------------


class SeamContext:
    """Clean context handed to every seam (config, images, Twins, DB, env)."""

    def __init__(
        self,
        config: Mapping[str, Any] | SeamContext | None = None,
        *,
        seam_config: Mapping[str, Any] | None = None,
        seam_name: str | None = None,
        name: str | None = None,
        contract: Mapping[str, Any] | None = None,
        service_image_id: str | None = None,
        service_image_ids: Mapping[str, Any] | None = None,
        images: Mapping[str, Any] | None = None,
        network: str | None = None,
        network_name: str | None = None,
        twin_clients: Any = None,
        twins: Any = None,
        twin_servers: Any = None,
        twin_base_urls: Mapping[str, Any] | None = None,
        postgres_backend: Any = None,
        db_backend: Any = None,
        backend: Any = None,
        postgres_credentials: Any = None,
        credentials: Any = None,
        view_snapshots: Any = None,
        snapshots: Any = None,
        db_snapshots: Any = None,
        dataset_roots: Any = None,
        max_case_timeout_seconds: Any = None,
        timeout_seconds: Any = None,
        env: Mapping[str, str] | None = None,
        base_env: Mapping[str, str] | None = None,
        extra_env: Mapping[str, str] | None = None,
        workspace_dir: str | pathlib.Path | None = None,
        cwd: str | pathlib.Path | None = None,
        sut_workspace_dir: str | pathlib.Path | None = None,
        repo_dir: str | pathlib.Path | None = None,
        executor: Any = None,
        docker_executor: Any = None,
        trusted_images: Any = None,
        network_managed_externally: bool | None = None,
        base_url: str | None = None,
        server_url: str | None = None,
        url: str | None = None,
        state_init: Any = None,
        registry_scenario: Any = None,
        **kwargs: Any,
    ) -> None:
        # A SeamContext passed positionally acts as the base to copy.
        base_ctx: SeamContext | None = config if isinstance(config, SeamContext) else None
        cfg: dict[str, Any] = {}
        if base_ctx is not None:
            cfg = dict(base_ctx.config)
        elif isinstance(config, Mapping):
            cfg = dict(config)

        self.base_context = base_ctx
        self.config: dict[str, Any] = cfg

        # Seam config resolution.
        chosen_name = seam_name or name or kwargs.get("seam") or (base_ctx.name if base_ctx else None)
        seam_cfg: dict[str, Any] = {}
        if seam_config is not None:
            seam_cfg = dict(seam_config)
        elif base_ctx is not None and (
            base_ctx.seam_config and (chosen_name is None or base_ctx.seam_config.get("name") == chosen_name)
        ):
            seam_cfg = dict(base_ctx.seam_config)
        if not seam_cfg and isinstance(cfg.get("runtime_seams"), list):
            seams_list = [s for s in cfg["runtime_seams"] if isinstance(s, Mapping)]
            if chosen_name:
                for entry in seams_list:
                    if entry.get("name") == chosen_name:
                        seam_cfg = dict(entry)
                        break
            elif seams_list:
                seam_cfg = dict(seams_list[0])
        if not seam_cfg and cfg and any(k in cfg for k in ("type", "container_cmd", "service")) and cfg.get("name"):
            seam_cfg = dict(cfg)
        self.seam_config: dict[str, Any] = seam_cfg
        self.runtime_seam = self.seam_config
        self.name: str | None = chosen_name or seam_cfg.get("name") or (base_ctx.name if base_ctx else None)
        self.seam_name = self.name
        self.type: str | None = seam_cfg.get("type") or (base_ctx.type if base_ctx else None)

        self.contract: dict[str, Any] | None = (
            dict(contract) if isinstance(contract, Mapping)
            else dict(kwargs["contract"]) if isinstance(kwargs.get("contract"), Mapping)
            else (dict(base_ctx.contract) if base_ctx and base_ctx.contract else None)
        )

        # Images.
        image_ids: dict[str, str] = {}
        if base_ctx:
            image_ids.update(dict(base_ctx.service_image_ids))
        for src in (service_image_ids, images, kwargs.get("built_images")):
            if isinstance(src, Mapping):
                for k, v in src.items():
                    if isinstance(v, str) and v:
                        image_ids[str(k)] = v
        single_image = service_image_id or kwargs.get("image_id") or kwargs.get("image")
        if base_ctx and base_ctx.service_image_id and single_image is None:
            single_image = base_ctx.service_image_id
        if single_image:
            if self.name and self.name not in image_ids:
                image_ids[self.name] = str(single_image)
            svc = seam_cfg.get("service")
            if isinstance(svc, str) and svc not in image_ids:
                image_ids[str(svc)] = str(single_image)
        self.service_image_id: str | None = str(single_image) if single_image else None
        self.service_image_ids: dict[str, str] = image_ids
        self.images = image_ids
        self.built_images = image_ids

        # Trusted (Step 2a) images only: never Step 1 service images.
        trusted_in = trusted_images if trusted_images is not None else kwargs.get("trusted_images")
        trusted_norm: dict[str, str] = {}
        if base_ctx is not None:
            trusted_norm.update(dict(getattr(base_ctx, "trusted_images", {}) or {}))
        if isinstance(trusted_in, Mapping):
            for t_key, t_val in trusted_in.items():
                if isinstance(t_val, Mapping):
                    raw_id = t_val.get("image_id") or t_val.get("id") or t_val.get("image_ref") or t_val.get("ref")
                else:
                    raw_id = t_val
                if isinstance(raw_id, str) and raw_id.strip():
                    cleaned_id = raw_id.strip()
                    if "@sha256:" in cleaned_id:
                        cleaned_id = "sha256:" + cleaned_id.split("@sha256:", 1)[1]
                    trusted_norm[str(t_key)] = cleaned_id
        elif isinstance(trusted_in, (list, tuple)):
            for idx_i, item in enumerate(trusted_in):
                if isinstance(item, Mapping):
                    raw_id = item.get("image_id") or item.get("id") or item.get("image_ref") or item.get("ref")
                    cname = str(item.get("name") or item.get("role") or f"trusted-{idx_i}")
                elif isinstance(item, str):
                    raw_id, cname = item, f"trusted-{idx_i}"
                else:
                    continue
                if isinstance(raw_id, str) and raw_id.strip():
                    cleaned_id = raw_id.strip()
                    if "@sha256:" in cleaned_id:
                        cleaned_id = "sha256:" + cleaned_id.split("@sha256:", 1)[1]
                    trusted_norm[cname] = cleaned_id
        self.trusted_images: dict[str, str] = trusted_norm

        managed_ext = network_managed_externally
        if managed_ext is None:
            managed_ext = kwargs.get("network_managed_externally")
        if managed_ext is None and base_ctx is not None:
            managed_ext = getattr(base_ctx, "network_managed_externally", False)
        self.network_managed_externally: bool = bool(managed_ext)

        net = network or network_name or kwargs.get("network") or (base_ctx.network if base_ctx else None) or "none"
        self.network: str = str(net)
        self.network_name: str = self.network

        # Twins: clients + optional servers / base URLs.
        raw_twins = twin_clients if twin_clients is not None else twins if twins is not None else kwargs.get("twin_clients")
        if raw_twins is None and base_ctx:
            raw_twins = base_ctx.twin_clients
        clients = _twin_clients_from(raw_twins)
        # Servers dict may have been stashed by the helper.
        self.twin_servers: dict[str, Any] = {}
        if "_servers" in clients:
            self.twin_servers = dict(clients.pop("_servers"))
        if twin_servers is not None:
            if isinstance(twin_servers, Mapping):
                for k, v in twin_servers.items():
                    self.twin_servers[str(k)] = v
                    if isinstance(v, DigitalTwinServer):
                        nm = getattr(v, "twin_name", str(k))
                        clients.setdefault(str(nm), TwinUdsClient(v.uds_path))
                    elif isinstance(v, str) and v.startswith("http"):
                        pass
            else:
                self.twin_servers["twin"] = twin_servers
        if base_ctx:
            for k, v in base_ctx.twin_servers.items():
                self.twin_servers.setdefault(k, v)
        self.twin_clients: dict[str, Any] = clients
        self.twins = clients

        base_urls: dict[str, Any] = {}
        if base_ctx:
            base_urls.update(dict(base_ctx.twin_base_urls))
        if isinstance(twin_base_urls, Mapping):
            base_urls.update({str(k): v for k, v in twin_base_urls.items()})
        for tname, srv in self.twin_servers.items():
            if hasattr(srv, "base_url"):
                base_urls.setdefault(str(tname), getattr(srv, "base_url"))
        if isinstance(kwargs.get("twin_base_urls"), Mapping):
            base_urls.update({str(k): v for k, v in kwargs["twin_base_urls"].items()})
        self.twin_base_urls: dict[str, Any] = base_urls

        # Postgres backend + snapshots.
        bk = postgres_backend if postgres_backend is not None else db_backend if db_backend is not None else backend
        if bk is None:
            bk = kwargs.get("postgres_backend") or kwargs.get("db_backend") or kwargs.get("backend")
        if bk is None and base_ctx is not None:
            bk = base_ctx.postgres_backend
        self.postgres_backend = bk
        self.db_backend = bk
        self.backend = bk
        snaps = view_snapshots if view_snapshots is not None else snapshots if snapshots is not None else db_snapshots
        if snaps is None:
            snaps = kwargs.get("view_snapshots") or kwargs.get("snapshots")
        if snaps is None and base_ctx is not None:
            snaps = base_ctx.view_snapshots
        if snaps is None and bk is not None:
            try:
                snaps = snapshot_oracle_views(bk)
            except Exception as exc:
                raise SeamError(
                    "HARNESS_OR_STARTUP_FAILURE",
                    f"failed to capture oracle view snapshot at initialization: {type(exc).__name__}",
                    failure_class="HARNESS_OR_STARTUP_FAILURE",
                ) from exc
        self.view_snapshots = snaps
        self.snapshots = snaps
        self.db_snapshots = snaps
        creds = postgres_credentials or credentials or kwargs.get("postgres_credentials") or kwargs.get("credentials")
        if creds is None and base_ctx is not None:
            creds = base_ctx.postgres_credentials
        self.postgres_credentials = creds
        self.credentials = creds

        # Timeout.
        timeout_val = max_case_timeout_seconds
        if timeout_val is None:
            timeout_val = timeout_seconds
        if timeout_val is None:
            timeout_val = kwargs.get("max_case_timeout_seconds") or kwargs.get("case_timeout_seconds")
        if timeout_val is None and base_ctx is not None:
            timeout_val = base_ctx.max_case_timeout_seconds
        if timeout_val is None and isinstance(seam_cfg.get("max_case_timeout_seconds"), (int, float)):
            timeout_val = seam_cfg["max_case_timeout_seconds"]
        if timeout_val is None and isinstance(cfg.get("budgets"), Mapping):
            timeout_val = cfg["budgets"].get("max_case_timeout_seconds")
        try:
            self.max_case_timeout_seconds: float = float(timeout_val) if timeout_val is not None else 30.0
        except Exception:
            self.max_case_timeout_seconds = 30.0
        self.case_timeout_seconds = self.max_case_timeout_seconds

        # Dataset roots.
        roots_in = dataset_roots if dataset_roots is not None else kwargs.get("dataset_roots")
        roots: list[pathlib.Path] = []
        if roots_in is None and base_ctx is not None:
            roots = list(base_ctx.dataset_roots)
        else:
            if isinstance(roots_in, (str, pathlib.Path)):
                roots_in = [roots_in]
            for r in roots_in or []:
                if r is not None:
                    roots.append(pathlib.Path(r))
        self.dataset_roots: list[pathlib.Path] = roots

        # Workspace.
        ws = workspace_dir or cwd or sut_workspace_dir or repo_dir or kwargs.get("workspace_dir") or kwargs.get("cwd")
        if ws is None and base_ctx is not None:
            ws = base_ctx.workspace_dir
        self.workspace_dir: pathlib.Path | None = pathlib.Path(ws).expanduser().resolve() if ws else None
        self.cwd = self.workspace_dir
        self.sut_workspace_dir = self.workspace_dir
        self.repo_dir = self.workspace_dir

        # Executor.
        exe = executor or docker_executor or kwargs.get("executor") or kwargs.get("docker_executor")
        if exe is None and base_ctx is not None:
            exe = base_ctx.executor
        self.executor = exe
        self.docker_executor = exe

        # Live HTTP endpoint (local mode).
        live_url = base_url or server_url or url or kwargs.get("base_url") or kwargs.get("server_url")
        if live_url is None and base_ctx is not None:
            live_url = base_ctx.base_url
        self.base_url: str | None = str(live_url) if live_url else None
        self.server_url = self.base_url

        self.state_init = state_init if state_init is not None else kwargs.get("state_init")
        if self.state_init is None and base_ctx is not None:
            self.state_init = base_ctx.state_init
        self.registry_scenario = registry_scenario if registry_scenario is not None else kwargs.get("registry_scenario")
        if self.registry_scenario is None and base_ctx is not None:
            self.registry_scenario = base_ctx.registry_scenario
        regressions_in = kwargs.get("regressions")
        if regressions_in is None and base_ctx is not None:
            regressions_in = getattr(base_ctx, "regressions", None)
        self.regressions: list[dict[str, Any]] = (
            [dict(r) for r in regressions_in if isinstance(r, Mapping)]
            if isinstance(regressions_in, (list, tuple))
            else [dict(regressions_in)] if isinstance(regressions_in, Mapping) else []
        )

        # Scrubbed env: explicit base/extra stripped of every secret shape.
        raw_base = base_env if base_env is not None else env
        if raw_base is None and base_ctx is not None and extra_env is None and env is None and base_env is None:
            self.env: dict[str, str] = dict(base_ctx.env)
            self.base_env = dict(base_ctx.base_env)
        else:
            extra_merged: dict[str, Any] = {}
            if extra_env:
                extra_merged.update(dict(extra_env))
            if isinstance(kwargs.get("extra_env"), Mapping):
                extra_merged.update(dict(kwargs["extra_env"]))
            if isinstance(kwargs.get("env_extra"), Mapping):
                extra_merged.update(dict(kwargs["env_extra"]))
            extra_str = {str(k): str(v) for k, v in extra_merged.items() if v is not None}
            if isinstance(raw_base, Mapping):
                self.env = scrub_untrusted_env({str(k): str(v) for k, v in raw_base.items()}, extra_str or None)
            elif extra_str:
                self.env = scrub_untrusted_env(None, extra_str)
            else:
                self.env = scrub_untrusted_env(None)
            self.base_env = dict(self.env)

    def scrubbed_env(self, extra_env: Mapping[str, Any] | None = None) -> dict[str, str]:
        extra: dict[str, str] = {}
        if extra_env:
            extra.update({str(k): str(v) for k, v in extra_env.items() if v is not None})
        merged = dict(self.env)
        merged.update(extra)
        return scrub_untrusted_env(merged)

    def pythonpath(self, extra_pythonpath: Any = None) -> str | None:
        parts: list[str] = []
        existing = self.env.get("PYTHONPATH")
        if existing:
            parts.append(existing)
        if extra_pythonpath:
            if isinstance(extra_pythonpath, (list, tuple)):
                parts.extend(str(p) for p in extra_pythonpath)
            else:
                parts.append(str(extra_pythonpath))
        if self.workspace_dir is not None:
            src = self.workspace_dir / "src"
            if src.is_dir():
                parts.append(str(src))
            parts.append(str(self.workspace_dir))
        seen: list[str] = []
        for p in parts:
            if p and p not in seen:
                seen.append(p)
        return ":".join(seen) if seen else None


def _validate_seam_type(seam_cfg: Mapping[str, Any]) -> None:
    stype = seam_cfg.get("type")
    if stype in UNSUPPORTED_SEAM_TYPES:
        raise SeamError(
            _UNSUPPORTED_CODE,
            f"runtime seam type {stype!r} is a Phase-2 capability and fails closed in v1.0",
            failure_class="HARNESS_OR_STARTUP_FAILURE",
        )


# ---------------------------------------------------------------------------
# Shared seam base
# ---------------------------------------------------------------------------


class _BaseSeam:
    def __init__(self, context: SeamContext) -> None:
        self.context = context
        self.config = context.config
        self.seam_config = dict(context.seam_config)
        self.name = context.name or self.seam_config.get("name") or "default"
        self.seam_name = self.name
        self.type = context.type or self.seam_config.get("type")
        _validate_seam_type(self.seam_config)
        for _svc in self.seam_config.get("ephemeral_services") or []:
            if isinstance(_svc, Mapping):
                try:
                    check_db_service_config(dict(_svc))
                except UnsupportedCapabilityError as exc:
                    raise SeamError(
                        _UNSUPPORTED_CODE,
                        str(exc),
                        failure_class="HARNESS_OR_STARTUP_FAILURE",
                    ) from exc
        self._prepared = False
        self._state_init: Any = context.state_init
        self._registry_scenario: Any = context.registry_scenario

    # -- contract enrichment -------------------------------------------------
    def _contract_row(self, case_id: str | None) -> tuple[dict[str, Any] | None, str | None, str | None]:
        contract = self.context.contract
        if not case_id:
            return None, None, None
        if not isinstance(contract, Mapping):
            contract = {}
        ac_kinds: dict[str, str] = {}
        packet = contract.get("public_packet")
        if isinstance(packet, Mapping):
            for ac in packet.get("acceptance_criteria") or []:
                if isinstance(ac, Mapping) and isinstance(ac.get("id"), str):
                    ac_kinds[ac["id"]] = str(ac.get("ac_kind") or "")
        change_type = str(contract.get("change_type") or "") or None
        for oracle_key in ("private_oracle_a", "private_oracle_b"):
            oracle = contract.get(oracle_key)
            if not isinstance(oracle, Mapping):
                continue
            for section in ("concrete_cases", "property_generators"):
                for row in oracle.get(section) or []:
                    if isinstance(row, Mapping) and row.get("id") == case_id:
                        ac_id = row.get("ac_id")
                        return dict(row), ac_kinds.get(str(ac_id)) if ac_id else None, change_type
        for row in getattr(self.context, "regressions", []) or []:
            if not isinstance(row, Mapping):
                continue
            unwrapped = row
            if isinstance(row.get("case"), Mapping) and "input" not in row:
                unwrapped = dict(row["case"])
                if "id" not in unwrapped and "id" in row:
                    unwrapped["id"] = row["id"]
            elif isinstance(row.get("property"), Mapping) and "generators" not in row:
                unwrapped = dict(row["property"])
                if "id" not in unwrapped and "id" in row:
                    unwrapped["id"] = row["id"]
            if unwrapped.get("id") == case_id:
                ac_id = unwrapped.get("ac_id")
                return dict(unwrapped), ac_kinds.get(str(ac_id)) if ac_id else None, change_type
        return None, None, change_type

    def _enrich_meta(self, payload: Any, meta: Any) -> dict[str, Any]:
        enriched: dict[str, Any] = dict(meta) if isinstance(meta, Mapping) else {}
        if isinstance(payload, Mapping):
            for key in ("twin_scenario", "dataset_ref", "virtual_clock_env", "replay_mode_args",
                        "db_views", "twin_assertions", "crash_is_defect", "red_proof_mode",
                        "stdin", "clock", "virtual_clock", "env"):
                if key in payload and key not in enriched:
                    enriched[key] = copy.deepcopy(payload[key])
            expect = payload.get("expect")
            if isinstance(expect, Mapping):
                if "db_views" in expect and "db_views" not in enriched:
                    enriched["db_views"] = copy.deepcopy(expect["db_views"])
                if "twin_assertions" in expect and "twin_assertions" not in enriched:
                    enriched["twin_assertions"] = copy.deepcopy(expect["twin_assertions"])
        case_id = None
        for key in ("id", "case_id", "row_id", "property_id", "case"):
            val = enriched.get(key)
            if isinstance(val, str):
                case_id = val
                break
        row, ac_kind, change_type = self._contract_row(case_id)
        if row is not None:
            for key in ("twin_scenario", "dataset_ref", "virtual_clock_env", "replay_mode_args",
                        "crash_is_defect", "red_proof_mode", "ac_id", "seam"):
                if key in row and key not in enriched:
                    enriched[key] = copy.deepcopy(row[key])
            expect = row.get("expect")
            if isinstance(expect, Mapping):
                if "db_views" in expect and "db_views" not in enriched:
                    enriched["db_views"] = copy.deepcopy(expect["db_views"])
                if "twin_assertions" in expect and "twin_assertions" not in enriched:
                    enriched["twin_assertions"] = copy.deepcopy(expect["twin_assertions"])
        if ac_kind and "ac_kind" not in enriched:
            enriched["ac_kind"] = ac_kind
        if change_type and "change_type" not in enriched:
            enriched["change_type"] = change_type
        if row is not None and "registry_adapter" in row and "registry_adapter" not in enriched:
            enriched["registry_adapter"] = copy.deepcopy(row["registry_adapter"])
        return enriched

    # -- twins ---------------------------------------------------------------
    def _target_clients(self, twin_name: Any) -> list[tuple[str, Any]]:
        clients = self.context.twin_clients
        if not clients:
            return []
        if twin_name is None:
            return [(str(k), v) for k, v in clients.items()]
        if str(twin_name) in clients:
            return [(str(twin_name), clients[str(twin_name)])]
        if len(clients) == 1:
            only_key = next(iter(clients))
            return [(str(only_key), clients[only_key])]
        return []

    def _reset_twins(self, names: Sequence[Any] | None = None) -> None:
        clients = self.context.twin_clients
        targets: list[Any] = []
        if names:
            for n in names:
                targets.extend(self._target_clients(n))
        else:
            targets = [(str(k), v) for k, v in clients.items()]
        seen: set[int] = set()
        for _name, client in targets:
            if id(client) in seen:
                continue
            seen.add(id(client))
            reset = getattr(client, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception:
                    pass

    def _activate_twins(self, spec: Any) -> list[dict[str, Any]]:
        entries = _normalize_twin_spec(spec)
        if not entries:
            return []
        # Fresh per-case counts on the targeted twins before activation.
        names = [e.get("twin") for e in entries]
        self._reset_twins(names)
        activations: list[dict[str, Any]] = []
        for entry in entries:
            scenario = entry.get("registry_scenario") or entry.get("scenario") or entry.get("name")
            if not isinstance(scenario, str) or not scenario:
                continue
            params = entry.get("params") if isinstance(entry.get("params"), Mapping) else None
            overrides = entry.get("response_overrides") if isinstance(entry.get("response_overrides"), Mapping) else None
            for twin_name, client in self._target_clients(entry.get("twin")):
                activate = getattr(client, "activate_scenario", None)
                if not callable(activate):
                    continue
                try:
                    if params is not None or overrides is not None:
                        result = activate(scenario, params=params, response_overrides=overrides) if overrides is not None else activate(scenario, params=params)
                    else:
                        result = activate(scenario)
                except TypeError:
                    try:
                        result = activate(scenario)
                    except Exception as exc:
                        activations.append({"twin": twin_name, "registry_scenario": scenario, "error": type(exc).__name__})
                        continue
                except Exception as exc:
                    activations.append({"twin": twin_name, "registry_scenario": scenario, "error": type(exc).__name__})
                    continue
                activations.append({"twin": twin_name, "registry_scenario": scenario, "result": result if isinstance(result, dict) else {}})
        return activations

    def _collect_twin_evidence(self, assertions: Any = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        logs: dict[str, Any] = {}
        # Optional explicit assertion check through the client API first.
        assertion_results: list[Any] = []
        if isinstance(assertions, (list, tuple)) and assertions:
            for _name, client in [(str(k), v) for k, v in self.context.twin_clients.items()]:
                fn = getattr(client, "assert_twin_assertions", None)
                if not callable(fn):
                    continue
                try:
                    assertion_results.append(fn(list(assertions)))
                except TwinAssertionError as exc:
                    assertion_results.append(list(getattr(exc, "results", []) or []))
                except Exception:
                    pass
        for twin_key, client in [(str(k), v) for k, v in self.context.twin_clients.items()]:
            get_calls = getattr(client, "get_calls", None)
            if not callable(get_calls):
                continue
            try:
                snapshot = get_calls()
            except Exception:
                continue
            if not isinstance(snapshot, Mapping):
                continue
            logs[twin_key] = copy.deepcopy(dict(snapshot))
            twin_name = str(snapshot.get("twin_name") or twin_key)
            counts = snapshot.get("counts") if isinstance(snapshot.get("counts"), Mapping) else {}
            for endpoint_id, count in counts.items():
                rows.append({
                    "twin": twin_name,
                    "endpoint_id": str(endpoint_id),
                    "calls": int(count) if isinstance(count, int) else 0,
                    "observed_calls": int(count) if isinstance(count, int) else 0,
                })
            calls_list = snapshot.get("calls")
            if isinstance(calls_list, list) and not counts:
                per_ep: dict[str, int] = {}
                for call in calls_list:
                    if isinstance(call, Mapping) and isinstance(call.get("endpoint_id"), str):
                        per_ep[call["endpoint_id"]] = per_ep.get(call["endpoint_id"], 0) + 1
                for endpoint_id, count in per_ep.items():
                    rows.append({"twin": twin_name, "endpoint_id": endpoint_id,
                                 "calls": count, "observed_calls": count})
        # Fold assertion-check rows (passed flags) in by endpoint when present,
        # but keep raw counts authoritative for the grader's min/max check:
        # rows without a passed flag already carry calls; assertion rows with
        # passed=False are appended only if the endpoint is missing.
        if assertion_results:
            have = {(r.get("twin"), r.get("endpoint_id")) for r in rows}
            for res in assertion_results:
                items: Any = []
                if isinstance(res, Mapping):
                    items = res.get("results") or []
                elif isinstance(res, (list, tuple)):
                    items = list(res)
                for item in items:
                    if isinstance(item, Mapping) and (item.get("twin"), item.get("endpoint_id")) not in have:
                        rows.append(dict(item))
        return rows, logs

    # -- DB views ------------------------------------------------------------
    def _evaluate_db_views(self, assertions: Any, observation: dict[str, Any]) -> None:
        if not isinstance(assertions, (list, tuple)) or not assertions:
            return
        backend = self.context.postgres_backend
        snapshots = self.context.view_snapshots
        if backend is None:
            observation["db_view_results"] = [{"passed": False, "view": str(a.get("view") or "") if isinstance(a, Mapping) else ""} for a in assertions]
            return
        if snapshots is None:
            # No initialization-time baseline: fail closed, never recapture
            # a post-invoke snapshot (the SUT may already have tampered).
            observation["db_view_tampered"] = True
            observation["db_view_results"] = [{"passed": False}]
            return
        try:
            result = evaluate_db_view_assertions(
                backend, snapshots, list(assertions),
                selector_resolver=None, observation=observation, env=None,
            )
        except DbViewTamperedError:
            observation["db_view_tampered"] = True
            observation["db_view_results"] = [{"passed": False}]
            return
        except Exception as exc:
            if "DB_VIEW_TAMPERED" in str(exc) or "tamper" in str(exc).lower():
                observation["db_view_tampered"] = True
            observation["db_view_results"] = [{"passed": False, "error": type(exc).__name__}]
            return
        observation["db_view_results"] = copy.deepcopy(result.get("results") or [])
        if result.get("passed") is False:
            # A failed row assertion is behavioral evidence for the grader;
            # tampering was already handled above via the exception path.
            pass

    # -- lifecycle -----------------------------------------------------------
    def prepare(self, registry_scenario: Any = None, state_init: Any = None, **kwargs: Any) -> dict[str, Any]:
        scenario = registry_scenario if registry_scenario is not None else kwargs.get("twin_scenario", self._registry_scenario)
        activations: list[dict[str, Any]] = []
        if scenario is not None:
            activations = self._activate_twins(scenario)
        init = state_init if state_init is not None else self._state_init
        if callable(init):
            init()
        self._prepared = True
        return {"prepared": True, "seam": self.name, "activations": activations}

    def observe(self, raw_evidence: Any = None, *, case_meta: Mapping[str, Any] | None = None, **hints: Any) -> dict[str, Any]:
        meta = dict(case_meta) if isinstance(case_meta, Mapping) else {}
        obs: dict[str, Any] = {}
        if isinstance(raw_evidence, Mapping):
            obs = copy.deepcopy(dict(raw_evidence))
        elif raw_evidence is not None:
            rc = getattr(raw_evidence, "returncode", None)
            obs = {
                "exit_code": rc,
                "stdout": {"text": getattr(raw_evidence, "stdout", "") or "",
                           "exit_code": rc},
                "stderr": getattr(raw_evidence, "stderr", "") or "",
            }
        merged_meta = {**meta, **{k: v for k, v in hints.items() if k not in ("crash_is_defect", "red_proof_mode", "ac_kind", "change_type", "expect_json", "sut_healthy", "http_status", "exit_code", "timeout", "stderr", "stdout_text", "cli_runtime_exception", "expect_status")}}
        classification = classify_observation(
            obs,
            crash_is_defect=bool(hints.get("crash_is_defect", meta.get("crash_is_defect") is True)),
            red_proof_mode=hints.get("red_proof_mode", meta.get("red_proof_mode")),
            ac_kind=hints.get("ac_kind", meta.get("ac_kind")),
            change_type=hints.get("change_type", meta.get("change_type")),
            expect_json=hints.get("expect_json", meta.get("expect_json")),
            sut_healthy=hints.get("sut_healthy", obs.get("sut_healthy")),
            http_status=hints.get("http_status"),
            exit_code=hints.get("exit_code"),
            timeout=hints.get("timeout"),
            stderr=hints.get("stderr"),
            stdout_text=hints.get("stdout_text"),
            cli_runtime_exception=hints.get("cli_runtime_exception"),
            expect_status=hints.get("expect_status"),
        )
        if classification.get("failure_class"):
            obs["failure_class"] = classification["failure_class"]
        if classification.get("sut_healthy") is not None:
            obs["sut_healthy"] = classification["sut_healthy"]
        if classification.get("http_status") is not None:
            obs["http_status"] = classification["http_status"]
        if classification.get("timeout"):
            obs["timeout"] = True
        if classification.get("cli_runtime_exception"):
            obs["cli_runtime_exception"] = True
        if classification.get("boot_crash"):
            obs["boot_crash"] = True
        obs["_classification"] = {k: classification.get(k) for k in ("failure_class", "reason", "sut_healthy")}
        return obs

    def reset(self, **kwargs: Any) -> dict[str, Any]:
        self._reset_twins()
        if callable(self._state_init):
            try:
                self._state_init()
            except Exception:
                pass
        return {"reset": True, "seam": self.name}

    def _close(self) -> None:
        return None

    def close(self) -> None:
        self._close()

    def stop(self) -> None:
        self._close()

    def shutdown(self) -> None:
        self._close()

    def invoke(self, case_input: Any = None, case_meta: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError


def _build_base_seam_context(args: tuple[Any, ...], kwargs: dict[str, Any], allowed_extra: tuple[str, ...] = ()) -> SeamContext:
    """Resolve the many accepted constructor shapes into one SeamContext."""

    positional_context: SeamContext | None = None
    positional_config: Any = None
    positional_name: str | None = None
    for arg in args:
        if isinstance(arg, SeamContext):
            positional_context = arg
        elif isinstance(arg, str):
            positional_name = arg
        elif isinstance(arg, Mapping):
            positional_config = arg
    ctx_kwargs: dict[str, Any] = {}
    for key in (
        "config", "seam_config", "contract", "service_image_id", "service_image_ids", "images",
        "network", "network_name", "twin_clients", "twins", "twin_servers", "twin_base_urls",
        "postgres_backend", "db_backend", "backend", "postgres_credentials", "credentials",
        "view_snapshots", "snapshots", "db_snapshots", "dataset_roots",
        "max_case_timeout_seconds", "timeout_seconds", "env", "base_env", "extra_env",
        "workspace_dir", "cwd", "sut_workspace_dir", "repo_dir", "executor", "docker_executor",
        "base_url", "server_url", "url", "state_init", "registry_scenario", "built_images", "regressions",
        "trusted_images", "network_managed_externally",
    ):
        if key in kwargs:
            ctx_kwargs[key] = kwargs.pop(key)
    ctx_kwargs.update({k: kwargs.pop(k) for k in allowed_extra if k in kwargs})
    if "seam_name" in kwargs:
        ctx_kwargs["seam_name"] = kwargs.pop("seam_name")
    if "name" in kwargs and positional_name is None:
        ctx_kwargs["name"] = kwargs.pop("name")
    elif "name" in kwargs:
        kwargs.pop("name")
    if positional_context is not None:
        base = positional_context
        if ctx_kwargs:
            return SeamContext(base, seam_name=positional_name or ctx_kwargs.pop("seam_name", None) or ctx_kwargs.pop("name", None), **ctx_kwargs)
        if positional_name:
            return SeamContext(base, seam_name=positional_name)
        return base
    cfg = ctx_kwargs.pop("config", None)
    if cfg is None and positional_config is not None:
        cfg = positional_config
    seam_cfg = ctx_kwargs.pop("seam_config", None)
    # A bare seam mapping passed positionally becomes both config and seam.
    if seam_cfg is None and isinstance(cfg, Mapping) and any(k in cfg for k in ("type", "container_cmd")) and not isinstance(cfg.get("runtime_seams"), list):
        seam_cfg = dict(cfg)
        cfg = {"runtime_seams": [seam_cfg]}
    return SeamContext(cfg, seam_config=seam_cfg, seam_name=positional_name, **ctx_kwargs)


# ---------------------------------------------------------------------------
# Virtual clock / replay / dataset helpers for CLI seams
# ---------------------------------------------------------------------------


def _virtual_clock_assignments(seam_cfg: Mapping[str, Any], meta: Mapping[str, Any], payload: Mapping[str, Any], argv: list[str]) -> dict[str, str]:
    assignments: dict[str, str] = {}
    string_name: str | None = None
    for source in (seam_cfg, meta, payload):
        if not isinstance(source, Mapping):
            continue
        value = source.get("virtual_clock_env")
        if isinstance(value, dict):
            for k, v in value.items():
                if v is not None:
                    assignments[str(k)] = str(v)
        elif isinstance(value, str) and value.strip():
            string_name = value.strip()
    clock_value: str | None = None
    for source in (payload, meta):
        if isinstance(source, Mapping):
            for key in ("virtual_clock", "clock", "evaluated_at", "clock_value", "virtual_clock_value"):
                if isinstance(source.get(key), str) and source[key].strip():
                    clock_value = source[key].strip()
                    break
        if clock_value:
            break
    if clock_value is None:
        for idx, token in enumerate(argv):
            if token in {"--clock", "--virtual-clock"} and idx + 1 < len(argv):
                clock_value = argv[idx + 1]
                break
            if token.startswith("--clock="):
                clock_value = token.split("=", 1)[1]
                break
    if clock_value is None and assignments:
        clock_value = next(iter(assignments.values()))
    if string_name and clock_value:
        assignments.setdefault(string_name, clock_value)
    return assignments


def _command_tokens(value: Any) -> list[str]:
    if isinstance(value, str):
        return shlex.split(value)
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return []


def _merge_argv(container_cmd: Sequence[str], argv: Sequence[str]) -> list[str]:
    cmd = [str(c) for c in container_cmd]
    args = [str(a) for a in argv]
    if not cmd:
        return list(args)
    if not args:
        return list(cmd)
    # Deduplicate a trailing non-flag subcommand token (e.g. "evaluate").
    if cmd[-1] == args[0] and not cmd[-1].startswith("-"):
        return cmd + args[1:]
    return cmd + args


# ---------------------------------------------------------------------------
# CLI seam (SPEC section 3.3.1)
# ---------------------------------------------------------------------------


class CliSeam(_BaseSeam):
    """CLI seam: Docker mode when an image id is present, local otherwise."""

    def __init__(self, *args: Any, local: bool = False, force_local: bool = False, **kwargs: Any) -> None:
        mode = kwargs.pop("mode", None)
        self._force_local = bool(force_local or local or mode == "local")
        super().__init__(_build_base_seam_context(args, kwargs))
        self._docker_image = (
            self.context.service_image_id
            or (self.context.service_image_ids.get(self.name) if self.context.service_image_ids else None)
            or (self.context.service_image_ids.get(str(self.seam_config.get("service"))) if self.context.service_image_ids and self.seam_config.get("service") else None)
            or self.seam_config.get("image_id")
            or self.seam_config.get("service_image_id")
        )
        self.docker_commands: list[list[str]] = []

    # -- payload handling ----------------------------------------------------
    def _prepare_cli_call(self, payload: Any, meta: Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(payload, Mapping):
            data = dict(payload)
        elif isinstance(payload, (list, tuple)):
            data = {"argv": list(payload)}
        elif isinstance(payload, str):
            data = {"argv": shlex.split(payload)}
        elif payload is None:
            data = {}
        else:
            data = {"argv": [str(payload)]}
        if isinstance(data.get("input"), Mapping):
            inner = dict(data.pop("input"))
            for k, v in inner.items():
                data.setdefault(k, v)
        argv: list[str] = []
        raw_argv = data.get("argv") or data.get("args") or data.get("command") or []
        if isinstance(raw_argv, str):
            argv = shlex.split(raw_argv)
        elif isinstance(raw_argv, (list, tuple)):
            argv = [str(a) for a in raw_argv]
        elif raw_argv is not None:
            argv = [str(raw_argv)]

        container_cmd = _command_tokens(
            _first(data, "container_cmd") or self.seam_config.get("container_cmd") or []
        )
        # Virtual clock assignments + replay args.
        assignments = _virtual_clock_assignments(self.seam_config, meta, data, argv)
        replay: list[str] = []
        for source in (meta, data, self.seam_config):
            if isinstance(source, Mapping) and isinstance(source.get("replay_mode_args"), (list, tuple)):
                replay = [str(t) for t in source["replay_mode_args"]]
                break
        clock_value = assignments.get("VIRTUAL_CLOCK_ISO") or next(iter(assignments.values()), None)
        # A clock-ish payload value is the replay value of choice.
        for key in ("virtual_clock", "clock", "evaluated_at"):
            if isinstance(data.get(key), str) and data[key].strip():
                clock_value = data[key].strip()
                break
        if replay and clock_value and replay[0] not in argv:
            extra_replay = list(replay)
            if clock_value not in extra_replay:
                extra_replay.append(str(clock_value))
            argv = argv + extra_replay

        # Dataset handling.
        dataset_ref = _first(data, "dataset_ref", "dataset_path", "dataset_file") or meta.get("dataset_ref")
        dataset_path: pathlib.Path | None = None
        dataset_error: str | None = None
        if dataset_ref:
            roots = list(self.context.dataset_roots)
            if self.context.workspace_dir is not None:
                for cand in (self.context.workspace_dir / "datasets", self.context.workspace_dir):
                    if cand.is_dir() and cand not in roots:
                        roots.append(cand)
            try:
                dataset_path = resolve_dataset_path(str(dataset_ref), roots)
            except SeamError as exc:
                dataset_error = str(exc)
        stdin_value = _first(data, "stdin", "input_text", "stdin_text")
        if stdin_value is None:
            stdin_value = meta.get("stdin")
        stdin_text: str | None = None
        if stdin_value is not None:
            stdin_text = stdin_value if isinstance(stdin_value, str) else json.dumps(stdin_value) if isinstance(stdin_value, (dict, list)) else str(stdin_value)
        extra_env: dict[str, str] = {}
        if isinstance(data.get("env"), Mapping):
            extra_env.update({str(k): str(v) for k, v in data["env"].items() if v is not None})
        if isinstance(meta.get("env"), Mapping):
            extra_env.update({str(k): str(v) for k, v in meta["env"].items() if v is not None})
        extra_env.update(assignments)
        return {
            "data": data,
            "argv": argv,
            "container_cmd": container_cmd,
            "dataset_path": dataset_path,
            "dataset_error": dataset_error,
            "stdin_text": stdin_text,
            "extra_env": extra_env,
            "assignments": assignments,
        }

    def _apply_dataset_to_argv(self, argv: list[str], dataset_path: pathlib.Path, *, docker: bool) -> list[str]:
        target = f"/oracle-in/{dataset_path.name}" if docker else str(dataset_path)
        out = list(argv)
        for idx, token in enumerate(out):
            if token == "--dataset" and idx + 1 < len(out):
                out[idx + 1] = target
                return out
            if token.startswith("--dataset="):
                out[idx] = f"--dataset={target}"
                return out
        out.extend(["--dataset", target])
        return out

    def _finalize_cli_observation(self, *, exit_code: int | None, stdout_text: str, stderr_text: str, meta: Mapping[str, Any], twin_spec: Any, twin_assertions: Any, db_assertions: Any, artifacts: list[str] | None = None, timed_out: bool = False, container_cmd_used: list[str] | None = None) -> dict[str, Any]:
        parsed_json: Any = None
        json_ok = False
        stripped = (stdout_text or "").strip()
        if stripped:
            try:
                parsed_json = json.loads(stripped)
                json_ok = True
            except Exception:
                parsed_json = None
        expect_json = meta.get("expect_json")
        if expect_json is None:
            # CLI toys always emit JSON on success; a failed parse on a
            # successful exit is the SUT_NON_JSON_OUTPUT health class.
            expect_json = True if exit_code == 0 else False
            # Only when the case actually looks at stdout.json semantics:
            expect_obj = meta.get("expect") if isinstance(meta.get("expect"), Mapping) else {}
            if not expect_obj and exit_code == 0 and stripped:
                expect_json = True
        healthy: bool | None
        if timed_out or exit_code in (126, 127) or (exit_code is not None and (exit_code < 0 or exit_code in _SIGNAL_EXITS)):
            healthy = False
        elif any(m in (stderr_text or "").lower() for m in _STARTUP_MARKERS):
            healthy = False
        elif exit_code is not None:
            healthy = True
        else:
            healthy = None
        obs: dict[str, Any] = {
            "exit_code": exit_code,
            "stdout": {"text": stdout_text, "exit_code": exit_code},
            "stderr": stderr_text,
            "sut_healthy": healthy,
        }
        if json_ok:
            obs["stdout"]["json"] = parsed_json
        if artifacts:
            obs["artifacts"] = list(artifacts)
            obs["oracle_out_files"] = list(artifacts)
        if container_cmd_used is not None:
            obs["command"] = list(container_cmd_used)
        observed = self.observe(
            obs,
            case_meta=dict(meta),
            crash_is_defect=meta.get("crash_is_defect") is True,
            red_proof_mode=meta.get("red_proof_mode"),
            ac_kind=meta.get("ac_kind"),
            change_type=meta.get("change_type"),
            expect_json=bool(expect_json),
            sut_healthy=healthy,
            timeout=True if timed_out else None,
            stderr=stderr_text,
            stdout_text=stdout_text,
        )
        # Twin + DB evidence, then reset twins for the next case.
        try:
            if twin_spec is not None:
                observed["twin_activations"] = self._last_activations
            rows, logs = self._collect_twin_evidence(twin_assertions)
            if rows or logs:
                observed["twin_results"] = rows
                observed["twin_call_logs"] = logs
                observed["twin_calls"] = logs
            if db_assertions:
                self._evaluate_db_views(db_assertions, observed)
                if observed.get("db_view_tampered"):
                    observed["failure_class"] = "DB_VIEW_TAMPERED"
        finally:
            self._reset_twins()
        return observed

    def invoke(self, case_input: Any = None, case_meta: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        meta = self._enrich_meta(case_input, case_meta if case_meta is not None else kwargs.get("meta"))
        twin_spec = meta.get("twin_scenario") if "twin_scenario" in meta else None
        self._last_activations = self._activate_twins(twin_spec) if twin_spec is not None else []
        twin_assertions = meta.get("twin_assertions")
        db_assertions = meta.get("db_views")
        prep = self._prepare_cli_call(case_input, meta)
        if prep["dataset_error"]:
            return self._finalize_cli_observation(
                exit_code=127, stdout_text="", stderr_text=str(prep["dataset_error"]),
                meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
                db_assertions=db_assertions,
            )
        use_docker = bool(self._docker_image) and not self._force_local
        timeout = float(self.context.max_case_timeout_seconds)
        if use_docker:
            return self._invoke_docker(prep, meta, twin_spec, twin_assertions, db_assertions, timeout)
        return self._invoke_local(prep, meta, twin_spec, twin_assertions, db_assertions, timeout)

    def _invoke_local(self, prep: dict[str, Any], meta: Mapping[str, Any], twin_spec: Any, twin_assertions: Any, db_assertions: Any, timeout: float) -> dict[str, Any]:
        argv = list(prep["argv"])
        if prep["dataset_path"] is not None:
            argv = self._apply_dataset_to_argv(argv, prep["dataset_path"], docker=False)
        effective = _merge_argv(prep["container_cmd"], argv)
        if not effective:
            return self._finalize_cli_observation(
                exit_code=127, stdout_text="", stderr_text="empty CLI command",
                meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
                db_assertions=db_assertions, container_cmd_used=effective,
            )
        env_dict: dict[str, str] = dict(prep["extra_env"])
        pythonpath = self.context.pythonpath()
        if pythonpath:
            existing_pp = env_dict.get("PYTHONPATH")
            env_dict["PYTHONPATH"] = f"{existing_pp}:{pythonpath}" if existing_pp and pythonpath not in existing_pp else pythonpath
        env = self.context.scrubbed_env(env_dict)
        cwd = str(self.context.workspace_dir) if self.context.workspace_dir and self.context.workspace_dir.is_dir() else None
        try:
            completed = subprocess.run(
                effective,
                input=prep["stdin_text"],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=cwd,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            out_text = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, (bytes, bytearray)) else (exc.stdout or "")
            err_text = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, (bytes, bytearray)) else (exc.stderr or "")
            return self._finalize_cli_observation(
                exit_code=124, stdout_text=out_text or "", stderr_text=err_text or "",
                meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
                db_assertions=db_assertions, timed_out=True, container_cmd_used=effective,
            )
        except OSError as exc:
            return self._finalize_cli_observation(
                exit_code=127, stdout_text="", stderr_text=f"{type(exc).__name__}: {exc}",
                meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
                db_assertions=db_assertions, container_cmd_used=effective,
            )
        return self._finalize_cli_observation(
            exit_code=completed.returncode,
            stdout_text=completed.stdout or "",
            stderr_text=completed.stderr or "",
            meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
            db_assertions=db_assertions, container_cmd_used=effective,
        )

    def _invoke_docker(self, prep: dict[str, Any], meta: Mapping[str, Any], twin_spec: Any, twin_assertions: Any, db_assertions: Any, timeout: float) -> dict[str, Any]:
        executor = self.context.executor or SubprocessDockerExecutor()
        argv = list(prep["argv"])
        network = self.context.network
        if self.context.twin_clients:
            network = "sut-net" if network in {"none", None} else network
        # Per-case isolated IO directories.
        in_root = tempfile.TemporaryDirectory(prefix="oracle-in-")
        out_root = tempfile.TemporaryDirectory(prefix="oracle-out-")
        try:
            in_dir = pathlib.Path(in_root.name)
            out_dir = pathlib.Path(out_root.name)
            if prep["dataset_path"] is not None:
                import shutil as _shutil
                _shutil.copyfile(prep["dataset_path"], in_dir / prep["dataset_path"].name)
                argv = self._apply_dataset_to_argv(argv, prep["dataset_path"], docker=True)
            effective = _merge_argv(prep["container_cmd"], argv)
            env_dict: dict[str, str] = dict(prep["extra_env"])
            pythonpath = self.context.pythonpath()
            if pythonpath and "PYTHONPATH" not in env_dict:
                env_dict["PYTHONPATH"] = pythonpath
            host_env = self.context.scrubbed_env(env_dict)
            container_env = {k: v for k, v in host_env.items() if k in {"VIRTUAL_CLOCK_ISO", "TZ", "LANG", "PYTHONPATH"} or k in prep["extra_env"]}
            try:
                cmd = build_sut_run_cmd(
                    str(self._docker_image),
                    network=network,
                    container_env=container_env or None,
                    case_input_dir=in_dir,
                    case_output_dir=out_dir,
                    command=effective,
                    config=self.context.config if isinstance(self.context.config, Mapping) else None,
                )
            except Exception as exc:
                return self._finalize_cli_observation(
                    exit_code=127, stdout_text="", stderr_text=f"{type(exc).__name__}: {exc}",
                    meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
                    db_assertions=db_assertions, container_cmd_used=effective,
                )
            self.docker_commands.append(list(cmd))
            try:
                try:
                    completed = executor.run(cmd, env=host_env, timeout=timeout, cwd=str(self.context.workspace_dir) if self.context.workspace_dir else None, input=prep["stdin_text"])
                except TypeError:
                    completed = executor.run(cmd, env=host_env, timeout=timeout, cwd=str(self.context.workspace_dir) if self.context.workspace_dir else None)
            except subprocess.TimeoutExpired as exc:
                out_text = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, (bytes, bytearray)) else (exc.stdout or "")
                err_text = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, (bytes, bytearray)) else (exc.stderr or "")
                return self._finalize_cli_observation(
                    exit_code=124, stdout_text=out_text or "", stderr_text=err_text or "",
                    meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
                    db_assertions=db_assertions, timed_out=True, container_cmd_used=effective,
                )
            except Exception as exc:
                return self._finalize_cli_observation(
                    exit_code=127, stdout_text="", stderr_text=f"{type(exc).__name__}: {exc}",
                    meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
                    db_assertions=db_assertions, container_cmd_used=effective,
                )
            artifacts: list[str] = []
            if out_dir.is_dir():
                for path in sorted(out_dir.rglob("*")):
                    if path.is_file():
                        artifacts.append(str(path.relative_to(out_dir)))
            return self._finalize_cli_observation(
                exit_code=completed.returncode,
                stdout_text=completed.stdout or "",
                stderr_text=completed.stderr or "",
                meta=meta, twin_spec=twin_spec, twin_assertions=twin_assertions,
                db_assertions=db_assertions, artifacts=artifacts, container_cmd_used=effective,
            )
        finally:
            in_root.cleanup()
            out_root.cleanup()


class LocalSubprocessCliSeam(CliSeam):
    """Offline CLI seam executing the container command in a local subprocess."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["force_local"] = True
        super().__init__(*args, **kwargs)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _parse_base_url(base_url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlsplit(base_url if "://" in base_url else f"http://{base_url}")
    host = parsed.hostname or "127.0.0.1"
    port = int(parsed.port or 80)
    return host, port


def _http_request(base_url: str, method: str, path: str, *, headers: Mapping[str, Any] | None = None,
                  body: Any = None, timeout: float = 10.0) -> dict[str, Any]:
    host, port = _parse_base_url(base_url)
    hdrs: dict[str, str] = {}
    if headers:
        hdrs.update({str(k): str(v) for k, v in headers.items()})
    encoded: bytes | None = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            encoded = bytes(body)
        elif isinstance(body, str):
            encoded = body.encode("utf-8")
        else:
            encoded = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    if encoded is not None:
        hdrs.setdefault("Content-Length", str(len(encoded)))
    if isinstance(path, str) and path.startswith("http"):
        parsed = urllib.parse.urlsplit(path)
        req_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    else:
        req_path = path if path.startswith("/") or not path else f"/{path}"
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method.upper(), req_path, body=encoded, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        status = int(resp.status)
        resp_headers = {str(k): str(v) for k, v in resp.getheaders()}
    finally:
        conn.close()
    text = raw.decode("utf-8", "replace") if raw else ""
    parsed_json: Any = None
    if text.strip():
        try:
            parsed_json = json.loads(text)
        except Exception:
            parsed_json = None
    return {"status": status, "headers": resp_headers, "text": text, "json": parsed_json}


# ---------------------------------------------------------------------------
# HTTP seam (SPEC section 3.3.2)
# ---------------------------------------------------------------------------


class HttpSeam(_BaseSeam):
    """HTTP seam: Docker multi-service prepare + local/exec invoke paths."""

    def __init__(self, *args: Any, local: bool = False, force_local: bool = False, **kwargs: Any) -> None:
        mode = kwargs.pop("mode", None)
        self._force_local = bool(force_local or local or mode == "local")
        extra_port = kwargs.pop("port", None)
        extra_host = kwargs.pop("host", None)
        super().__init__(_build_base_seam_context(args, kwargs))
        self._port_override = extra_port
        self._host_override = extra_host
        self._process: subprocess.Popen[str] | None = None
        self._launched_port: int | None = None
        self._ready = False
        self.docker_commands: list[list[str]] = []
        self._containers_started: list[str] = []
        self._network_created = False
        self._network_managed_externally = bool(getattr(self.context, "network_managed_externally", False))

    # -- endpoint resolution -------------------------------------------------
    def _seam_port(self) -> int | None:
        if self._port_override:
            return int(self._port_override)
        if self._launched_port:
            return self._launched_port
        if isinstance(self.seam_config.get("port"), int):
            return int(self.seam_config["port"])
        url = self.context.base_url
        if url:
            try:
                return _parse_base_url(url)[1]
            except Exception:
                return None
        return None

    def _base_url(self) -> str | None:
        if self.context.base_url:
            # Rewrite a configured port to the launched ephemeral port.
            if self._launched_port:
                host, _port = _parse_base_url(self.context.base_url)
                return f"http://{host}:{self._launched_port}"
            return self.context.base_url
        port = self._seam_port()
        if port:
            host = self._host_override or "127.0.0.1"
            return f"http://{host}:{port}"
        return None

    def _readiness_cfg(self) -> dict[str, Any]:
        cfg = self.seam_config.get("readiness")
        result: dict[str, Any] = dict(cfg) if isinstance(cfg, Mapping) else {}
        result.setdefault("path", "/healthz")
        result.setdefault("expect_status", 200)
        result.setdefault("timeout_seconds", 30)
        return result

    def _probe_readiness(self, base_url: str | None = None) -> tuple[bool, int | None]:
        url = base_url or self._base_url()
        if not url:
            return False, None
        cfg = self._readiness_cfg()
        try:
            resp = _http_request(url, "GET", str(cfg.get("path") or "/healthz"), timeout=min(5.0, float(self.context.max_case_timeout_seconds)))
        except Exception:
            return False, None
        return int(resp["status"]) == int(cfg.get("expect_status") or 200), int(resp["status"])

    def _poll_readiness(self, timeout_seconds: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while True:
            if self._process is not None and self._process.poll() is not None:
                return False
            ok, _status = self._probe_readiness()
            if ok:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _env_for_server(self) -> dict[str, str]:
        extra: dict[str, str] = {}
        twin_env = self.seam_config.get("env_from_twins")
        if isinstance(twin_env, Mapping):
            for key, value in twin_env.items():
                resolved = str(value)
                # Local replacement: a known twin base URL wins over the
                # docker-network hostname form such as http://twin-x:9001.
                for twin_name, twin_url in self.context.twin_base_urls.items():
                    if str(twin_name) in resolved or str(key) in self.context.twin_base_urls:
                        resolved = str(twin_url)
                        break
                if str(key) in self.context.twin_base_urls:
                    resolved = str(self.context.twin_base_urls[str(key)])
                extra[str(key)] = resolved
        extra.update({str(k): str(v) for k, v in self.context.twin_base_urls.items() if str(k).isupper() and "_" in str(k)})
        pythonpath = self.context.pythonpath()
        if pythonpath:
            extra["PYTHONPATH"] = pythonpath
        return self.context.scrubbed_env(extra)

    def _rewrite_local_cmd(self, cmd: list[str], port: int) -> list[str]:
        out = list(cmd)
        replaced = False
        for idx, token in enumerate(out):
            if token == "--port" and idx + 1 < len(out):
                out[idx + 1] = str(port)
                replaced = True
            elif token.startswith("--port="):
                out[idx] = f"--port={port}"
                replaced = True
            elif token == "--host" and idx + 1 < len(out):
                out[idx + 1] = "127.0.0.1"
            elif token.startswith("--host="):
                out[idx] = "--host=127.0.0.1"
        if not replaced:
            # No explicit port flag: leave the command untouched; its own
            # default port is then recorded from seam config if present.
            pass
        return out

    # -- lifecycle -----------------------------------------------------------
    def prepare(self, registry_scenario: Any = None, state_init: Any = None, **kwargs: Any) -> dict[str, Any]:
        scenario = registry_scenario if registry_scenario is not None else kwargs.get("twin_scenario", self._registry_scenario)
        activations: list[dict[str, Any]] = []
        if scenario is not None:
            activations = self._activate_twins(scenario)
        init = state_init if state_init is not None else self._state_init
        if callable(init):
            init()
        if self._force_local or not self._docker_images_present():
            self._prepare_local()
        else:
            self._prepare_docker()
        self._prepared = True
        return {"prepared": True, "seam": self.name, "activations": activations, "base_url": self._base_url()}

    def _docker_images_present(self) -> bool:
        if self.context.base_url:
            return False
        if self._force_local:
            return False
        return bool(self.context.service_image_ids or self.context.service_image_id)

    def _prepare_local(self) -> None:
        if self._ready:
            return
        base_url = self.context.base_url
        container_cmd = _command_tokens(self.seam_config.get("container_cmd") or [])
        readiness = self._readiness_cfg()
        timeout_seconds = float(readiness.get("timeout_seconds") or 30)
        if container_cmd and not (base_url and self._probe_readiness(base_url)[0]):
            port = _free_port()
            self._launched_port = port
            effective = self._rewrite_local_cmd(container_cmd, port)
            env = self._env_for_server()
            cwd = str(self.context.workspace_dir) if self.context.workspace_dir and self.context.workspace_dir.is_dir() else None
            self._process = subprocess.Popen(
                effective, env=env, cwd=cwd,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            if not self._poll_readiness(timeout_seconds):
                rc = self._process.poll()
                self._close_local_process()
                code = "SUT_STARTUP_TIMEOUT" if rc is None else "SUT_READINESS_FAILED"
                if rc is not None and rc in _SIGNAL_EXITS:
                    code = "SUT_CRASH_SIGNAL"
                raise SeamError(code, f"SUT readiness probe failed for seam {self.name!r}", failure_class=code)
            self._ready = True
            return
        # External live server.
        if base_url:
            if not self._poll_readiness(timeout_seconds):
                raise SeamError("SUT_READINESS_FAILED", f"SUT at {base_url!r} never became ready",
                                failure_class="SUT_READINESS_FAILED")
            self._ready = True
            return
        port = self._seam_port()
        if port:
            if not self._poll_readiness(timeout_seconds):
                raise SeamError("SUT_READINESS_FAILED", f"SUT on port {port} never became ready",
                                failure_class="SUT_READINESS_FAILED")
            self._ready = True
            return
        raise SeamError("SUT_READINESS_FAILED", f"no local HTTP endpoint configured for seam {self.name!r}",
                        failure_class="SUT_READINESS_FAILED")

    def _prepare_docker(self) -> None:
        executor = self.context.executor or SubprocessDockerExecutor()
        # Validate every trusted twin ID before touching Docker: unpinned
        # or malformed IDs fail closed here (UnpinnedImageError propagates).
        for _twin_name, _tid in dict(getattr(self.context, "trusted_images", {}) or {}).items():
            validate_iidfile_image_id(str(_tid))
        orchestrator = DockerOrchestrator(executor, base_env=self.context.scrubbed_env())
        if not bool(getattr(self.context, "network_managed_externally", False)):
            try:
                orchestrator.create_internal_network("sut-net")
                self._network_created = True
            except Exception as exc:
                raise SeamError("HARNESS_OR_STARTUP_FAILURE", f"failed to create sut-net: {exc}",
                                failure_class="HARNESS_OR_STARTUP_FAILURE") from exc
        env = self.context.scrubbed_env()
        images = dict(self.context.service_image_ids)
        creds = self.context.postgres_credentials
        sut_extra_env: dict[str, str] = {}
        if creds is not None and hasattr(creds, "sut_visible_env"):
            try:
                sut_extra_env.update({str(k): str(v) for k, v in dict(creds.sut_visible_env()).items()})
            except Exception:
                pass
        twin_env = self.seam_config.get("env_from_twins")
        if isinstance(twin_env, Mapping):
            sut_extra_env.update({str(k): str(v) for k, v in twin_env.items()})
        # Ephemeral services (e.g. Postgres) first.
        for svc in self.seam_config.get("ephemeral_services") or []:
            if not isinstance(svc, Mapping):
                continue
            image = svc.get("image") or images.get(str(svc.get("name")))
            if not image:
                continue
            cname = f"oracle-{self.name}-{svc.get('name')}"
            cmd = build_sut_run_cmd(str(image), network="sut-net", container_name=cname, detach=True,
                                    container_env=sut_extra_env or None)
            self.docker_commands.append(list(cmd))
            executor.run(cmd, env=env, timeout=self.context.max_case_timeout_seconds)
            self._containers_started.append(cname)
        # Trusted twins: ONLY Step 2a trusted_images (iidfile-validated
        # sha256 IDs). Step 1 service images are never trusted twins.
        for twin_name, image_id in dict(getattr(self.context, "trusted_images", {}) or {}).items():
            cname = f"oracle-{twin_name}"
            cmd = build_trusted_run_cmd(str(image_id), role="twin", network="sut-net",
                                        container_name=cname, detach=True)
            self.docker_commands.append(list(cmd))
            completed = executor.run(cmd, env=env, timeout=self.context.max_case_timeout_seconds)
            if getattr(completed, "returncode", 1) != 0:
                raise SeamError("HARNESS_OR_STARTUP_FAILURE",
                                f"trusted twin container launch failed for {twin_name}: {(getattr(completed, 'stderr', '') or '')[:500]}",
                                failure_class="HARNESS_OR_STARTUP_FAILURE")
            self._containers_started.append(cname)
        # SUT service(s).
        service_name = str(self.seam_config.get("service") or self.name)
        image = images.get(service_name) or images.get(self.name) or self.context.service_image_id
        if image:
            cname = f"oracle-sut-{service_name}"
            cmd = build_sut_run_cmd(
                str(image), network="sut-net", container_name=cname, detach=True,
                container_env=sut_extra_env or None,
                command=_command_tokens(self.seam_config.get("container_cmd") or []) or None,
            )
            self.docker_commands.append(list(cmd))
            executor.run(cmd, env=env, timeout=self.context.max_case_timeout_seconds)
            self._containers_started.append(cname)
        self._ready = True

    def _close_local_process(self) -> None:
        proc = self._process
        self._process = None
        self._ready = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _close(self) -> None:
        self._close_local_process()
        if self._containers_started or self._network_created:
            executor = self.context.executor or SubprocessDockerExecutor()
            env = self.context.scrubbed_env()
            for cname in list(self._containers_started):
                try:
                    executor.run(["docker", "rm", "-f", cname], env=env, timeout=30)
                except Exception:
                    pass
            self._containers_started = []
            if self._network_created:
                try:
                    DockerOrchestrator(executor, base_env=env).remove_network("sut-net")
                except Exception:
                    pass
                self._network_created = False
        self._prepared = False

    # -- invoke --------------------------------------------------------------
    def _request_parts(self, payload: Any) -> tuple[str, str, dict[str, Any], Any, dict[str, Any]]:
        data: dict[str, Any] = {}
        if isinstance(payload, Mapping):
            data = dict(payload)
        elif isinstance(payload, str):
            data = {"method": "GET", "path": payload}
        if isinstance(data.get("request"), Mapping):
            merged = dict(data["request"])
            for k, v in data.items():
                merged.setdefault(k, v)
            data = merged
        if isinstance(data.get("http"), Mapping):
            merged = dict(data["http"])
            for k, v in data.items():
                if k != "http":
                    merged.setdefault(k, v)
            data = merged
        if isinstance(data.get("input"), Mapping) and "method" not in data and "path" not in data:
            inner = dict(data["input"])
            for k, v in data.items():
                if k != "input":
                    inner.setdefault(k, v)
            data = inner
        method = str(data.get("method") or "GET").upper()
        path = str(data.get("path") or data.get("url") or "/")
        headers = dict(data["headers"]) if isinstance(data.get("headers"), Mapping) else {}
        query = data.get("query")
        if isinstance(query, Mapping) and query:
            qs = urllib.parse.urlencode({str(k): str(v) for k, v in query.items()}, doseq=True)
            path = f"{path}?{qs}" if "?" not in path else f"{path}&{qs}"
        elif isinstance(query, str) and query:
            path = f"{path}?{query}" if "?" not in path else f"{path}&{query}"
        body = data.get("body") if "body" in data else data.get("json") if "json" in data else data.get("data")
        return method, path, headers, body, data

    def _health_after_failure(self) -> bool:
        if self._process is not None and self._process.poll() is not None:
            return False
        ok, _status = self._probe_readiness()
        if ok:
            return True
        # A responsive readiness endpoint is the probe; when no readiness
        # path is configured the probe above already used /healthz.
        return False

    def invoke(self, case_input: Any = None, case_meta: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        meta = self._enrich_meta(case_input, case_meta if case_meta is not None else kwargs.get("meta"))
        twin_spec = meta.get("twin_scenario") if "twin_scenario" in meta else None
        activations = self._activate_twins(twin_spec) if twin_spec is not None else []
        twin_assertions = meta.get("twin_assertions")
        db_assertions = meta.get("db_views")
        method, path, headers, body, data = self._request_parts(case_input)
        timeout = float(self.context.max_case_timeout_seconds)
        observation: dict[str, Any] = {}
        try:
            if not self._prepared and not self._ready:
                try:
                    self.prepare(meta.get("twin_scenario_preserve") if False else None)
                except SeamError as exc:
                    observation = {
                        "response": {"status": None, "json": None, "text": "", "headers": {}},
                        "failure_class": exc.failure_class if exc.failure_class in _ALLOWED_SET else "HARNESS_OR_STARTUP_FAILURE",
                        "sut_healthy": False,
                        "code": exc.code,
                        "stderr": str(exc),
                    }
                    return self._finish_http(observation, meta, twin_spec, twin_assertions, db_assertions, activations)
                # Re-activate twins lost by prepare's reset semantics.
                if twin_spec is not None:
                    activations = self._activate_twins(twin_spec)
            if self._docker_images_present() and not self.context.base_url and self._process is None and self._containers_started:
                observation = self._invoke_via_docker_exec(method, path, headers, body, timeout)
            else:
                base_url = self._base_url()
                if not base_url:
                    observation = {
                        "response": {"status": None, "json": None, "text": "", "headers": {}},
                        "sut_healthy": False,
                        "stderr": "no HTTP endpoint configured",
                    }
                else:
                    try:
                        resp = _http_request(base_url, method, path, headers=headers, body=body, timeout=timeout)
                        observation = {
                            "response": resp,
                            "http_status": resp["status"],
                            "sut_healthy": True,
                        }
                        if resp["status"] == 500:
                            observation["sut_healthy"] = self._health_after_failure()
                    except (socket.timeout, TimeoutError) as exc:
                        observation = {
                            "response": {"status": None, "json": None, "text": "", "headers": {}},
                            "timeout": True,
                            "sut_healthy": False,
                            "stderr": str(exc),
                        }
                    except Exception as exc:
                        healthy = self._health_after_failure()
                        rc = self._process.poll() if self._process is not None else None
                        observation = {
                            "response": {"status": None, "json": None, "text": "", "headers": {}},
                            "sut_healthy": healthy,
                            "stderr": f"{type(exc).__name__}: {exc}",
                            "exit_code": rc,
                        }
                        if rc is not None and (rc < 0 or rc in _SIGNAL_EXITS):
                            observation["failure_class"] = "SUT_CRASH_SIGNAL"
                            observation["sut_healthy"] = False
            return self._finish_http(observation, meta, twin_spec, twin_assertions, db_assertions, activations)
        except Exception as exc:  # fail closed as a harness observation
            observation.setdefault("failure_class", "HARNESS_OR_STARTUP_FAILURE")
            observation.setdefault("sut_healthy", False)
            observation.setdefault("stderr", f"{type(exc).__name__}: {exc}")
            return self._finish_http(observation, meta, twin_spec, twin_assertions, db_assertions, activations)

    def _invoke_via_docker_exec(self, method: str, path: str, headers: Mapping[str, Any], body: Any, timeout: float) -> dict[str, Any]:
        executor = self.context.executor or SubprocessDockerExecutor()
        service_name = str(self.seam_config.get("service") or self.name)
        cname = f"oracle-sut-{service_name}"
        port = self._seam_port() or 8080
        body_text = "" if body is None else body if isinstance(body, str) else json.dumps(body)
        script = (
            "import http.client,json,sys\n"
            "m,p,b,h=sys.argv[1],sys.argv[2],sys.argv[3],json.loads(sys.argv[4])\n"
            f"conn=http.client.HTTPConnection('127.0.0.1',{int(port)},timeout=30)\n"
            "conn.request(m,p,body=(b.encode() if b else None),headers=h)\n"
            "r=conn.getresponse();raw=r.read().decode('utf-8','replace')\n"
            "print(json.dumps({'status':r.status,'headers':dict(r.getheaders()),'text':raw}))\n"
        )
        cmd = ["docker", "exec", cname, "python3", "-c", script, method, path, body_text,
               json.dumps({str(k): str(v) for k, v in headers.items()})]
        self.docker_commands.append(list(cmd))
        try:
            completed = executor.run(cmd, env=self.context.scrubbed_env(), timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"response": {"status": None, "json": None, "text": "", "headers": {}}, "timeout": True, "sut_healthy": False}
        except Exception as exc:
            return {"response": {"status": None, "json": None, "text": "", "headers": {}}, "sut_healthy": False, "stderr": str(exc)}
        if completed.returncode != 0:
            return {"response": {"status": None, "json": None, "text": "", "headers": {}},
                    "sut_healthy": False, "stderr": completed.stderr or "", "exit_code": completed.returncode}
        try:
            payload = json.loads((completed.stdout or "").strip())
        except Exception:
            return {"response": {"status": None, "json": None, "text": completed.stdout or "", "headers": {}},
                    "sut_healthy": False, "stderr": completed.stderr or ""}
        text = str(payload.get("text") or "")
        parsed_json: Any = None
        if text.strip():
            try:
                parsed_json = json.loads(text)
            except Exception:
                parsed_json = None
        resp = {"status": payload.get("status"), "headers": payload.get("headers") or {}, "text": text, "json": parsed_json}
        healthy = True
        if resp["status"] == 500:
            healthy = self._health_after_failure() if self.context.base_url else True
        return {"response": resp, "http_status": resp["status"], "sut_healthy": healthy}

    def _finish_http(self, observation: dict[str, Any], meta: Mapping[str, Any], twin_spec: Any,
                     twin_assertions: Any, db_assertions: Any, activations: list[dict[str, Any]]) -> dict[str, Any]:
        obs = dict(observation)
        if activations:
            obs["twin_activations"] = activations
        # Determine the expected status for the 500 guard from the contract row.
        expect_status = None
        expect = meta.get("expect") if isinstance(meta.get("expect"), Mapping) else None
        if isinstance(expect, Mapping):
            spec = expect.get("response.status")
            if isinstance(spec, Mapping) and _coerce_int(spec.get("eq")) == 500:
                expect_status = 500
        try:
            observed = self.observe(
                obs,
                case_meta=dict(meta),
                crash_is_defect=meta.get("crash_is_defect") is True,
                red_proof_mode=meta.get("red_proof_mode"),
                ac_kind=meta.get("ac_kind"),
                change_type=meta.get("change_type"),
                sut_healthy=obs.get("sut_healthy"),
                http_status=obs.get("http_status") or (obs.get("response") or {}).get("status") if isinstance(obs.get("response"), Mapping) else obs.get("http_status"),
                timeout=obs.get("timeout"),
                expect_status=expect_status,
            )
        finally:
            pass
        # Twin + DB evidence before the per-case reset.
        try:
            rows, logs = self._collect_twin_evidence(twin_assertions)
            if rows or logs:
                observed["twin_results"] = rows
                observed["twin_call_logs"] = logs
                observed["twin_calls"] = logs
            if db_assertions:
                self._evaluate_db_views(db_assertions, observed)
                if observed.get("db_view_tampered"):
                    observed["failure_class"] = "DB_VIEW_TAMPERED"
        finally:
            self._reset_twins()
        return observed


class LocalHttpSeam(HttpSeam):
    """Local HTTP seam: live 127.0.0.1 server plus UDS Twins / in-memory DB."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["force_local"] = True
        super().__init__(*args, **kwargs)


# ---------------------------------------------------------------------------
# Factory (SPEC section 3.3)
# ---------------------------------------------------------------------------


class _SeamInvoker:
    """Callable seam dispatcher compatible with ``grade_contract_holdouts``."""

    def __init__(self, seams: dict[str, _BaseSeam], context: SeamContext) -> None:
        self.seams = seams
        self.context = context
        self.config = context.config

    def __call__(self, seam_name: str, case_payload: Any, case_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
        meta = dict(case_meta) if isinstance(case_meta, Mapping) else {}
        seam = self.seams.get(str(seam_name))
        if seam is None and len(self.seams) == 1:
            seam = next(iter(self.seams.values()))
        if seam is None:
            return {
                "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                "sut_healthy": False,
                "code": _UNSUPPORTED_CODE if str(seam_name) in UNSUPPORTED_SEAM_TYPES else "UNKNOWN_SEAM",
                "stderr": f"unknown seam {seam_name!r}",
            }
        try:
            result = seam.invoke(case_payload, meta)
        except SeamError as exc:
            if exc.code == _UNSUPPORTED_CODE:
                raise
            return {
                "failure_class": exc.failure_class if exc.failure_class in _ALLOWED_SET else "HARNESS_OR_STARTUP_FAILURE",
                "sut_healthy": False,
                "code": exc.code,
                "stderr": str(exc),
            }
        except Exception as exc:
            return {
                "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                "sut_healthy": False,
                "stderr": f"{type(exc).__name__}: {exc}",
            }
        return result if isinstance(result, dict) else {"failure_class": "HARNESS_OR_STARTUP_FAILURE", "sut_healthy": False, "value": result}

    def prepare(self, registry_scenario: Any = None, state_init: Any = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, seam in self.seams.items():
            try:
                out[name] = seam.prepare(registry_scenario, state_init)
            except SeamError:
                raise
            except Exception as exc:
                out[name] = {"prepared": False, "error": type(exc).__name__}
        return out

    def reset(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, seam in self.seams.items():
            out[name] = seam.reset()
        return out

    def close(self) -> None:
        for seam in self.seams.values():
            try:
                seam.close()
            except Exception:
                pass

    def stop(self) -> None:
        self.close()

    def shutdown(self) -> None:
        self.close()


def create_seam_invoker(
    config: Any = None,
    *,
    contract: Mapping[str, Any] | None = None,
    context: SeamContext | None = None,
    seam_context: SeamContext | None = None,
    workspace_dir: str | pathlib.Path | None = None,
    dataset_roots: Any = None,
    twin_clients: Any = None,
    twins: Any = None,
    twin_servers: Any = None,
    twin_base_urls: Mapping[str, Any] | None = None,
    postgres_backend: Any = None,
    db_backend: Any = None,
    backend: Any = None,
    view_snapshots: Any = None,
    snapshots: Any = None,
    service_image_id: str | None = None,
    service_image_ids: Mapping[str, str] | None = None,
    built_images: Mapping[str, str] | None = None,
    executor: Any = None,
    docker_executor: Any = None,
    trusted_images: Any = None,
    network_managed_externally: bool | None = None,
    base_url: str | None = None,
    base_urls: Mapping[str, Any] | None = None,
    local: bool | None = None,
    mode: str | None = None,
    force_local: bool = False,
    max_case_timeout_seconds: Any = None,
    env: Mapping[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    state_init: Any = None,
    **kwargs: Any,
) -> _SeamInvoker:
    """Build every configured seam and return a grader-compatible invoker.

    ``config`` may be a full ``oracle.config.yaml`` mapping, a single seam
    mapping, a ``{seam_name: seam_config}`` mapping, or a ``SeamContext``.
    Phase-2 seam types (``browser`` / ``library``) fail closed with
    ``UNSUPPORTED_CAPABILITY``.
    """

    base_ctx: SeamContext | None = context or seam_context
    cfg: Any = config
    if base_ctx is not None and cfg is None:
        cfg = base_ctx.config
    if isinstance(cfg, SeamContext):
        base_ctx = cfg
        cfg = cfg.config

    seam_configs: dict[str, dict[str, Any]] = {}
    if isinstance(cfg, Mapping) and isinstance(cfg.get("runtime_seams"), list):
        for entry in cfg["runtime_seams"]:
            if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
                seam_configs[str(entry["name"])] = dict(entry)
    elif isinstance(cfg, Mapping) and cfg and all(isinstance(v, Mapping) for v in cfg.values()) and any(
        isinstance(v, Mapping) and "type" in v for v in cfg.values()
    ):
        for name, entry in cfg.items():
            if isinstance(entry, Mapping):
                seam_cfg = dict(entry)
                seam_cfg.setdefault("name", str(name))
                seam_configs[str(name)] = seam_cfg
    elif isinstance(cfg, Mapping) and cfg and ("type" in cfg or "container_cmd" in cfg):
        seam_cfg = dict(cfg)
        seam_configs[str(seam_cfg.get("name") or "default")] = seam_cfg
    if base_ctx is not None and base_ctx.seam_config and not seam_configs:
        seam_configs[str(base_ctx.name or base_ctx.seam_config.get("name") or "default")] = dict(base_ctx.seam_config)
    if not seam_configs and isinstance(kwargs.get("seam_config"), Mapping):
        seam_cfg = dict(kwargs["seam_config"])
        seam_configs[str(seam_cfg.get("name") or "default")] = seam_cfg
    if not seam_configs:
        seam_configs["default"] = {"name": "default", "type": "cli", "service": "default"}

    # Fail closed on every Phase-2 seam before building anything.
    violations = []
    if isinstance(cfg, Mapping):
        from .capabilities import check_unsupported_capabilities as _check_caps
        for v in _check_caps(dict(cfg) if isinstance(cfg, Mapping) else {}):
            if v.get("code") == _UNSUPPORTED_CODE:
                violations.append(v)
    for seam_cfg in seam_configs.values():
        _validate_seam_type(seam_cfg)
    if violations:
        raise SeamError(_UNSUPPORTED_CODE, str(violations[0].get("message") or "unsupported capability"),
                        failure_class="HARNESS_OR_STARTUP_FAILURE")

    use_local = bool(force_local or (mode == "local" if mode else False) or (local is True))
    if local is None and mode is None and not force_local:
        # Docker only when an executor was explicitly supplied; otherwise the
        # offline local backend is the safe default for this host.
        use_local = executor is None and docker_executor is None and kwargs.get("executor") is None

    shared_ctx_kwargs: dict[str, Any] = {}
    if contract is not None or kwargs.get("contract") is not None:
        shared_ctx_kwargs["contract"] = contract or kwargs.get("contract")
    if kwargs.get("regressions") is not None:
        shared_ctx_kwargs["regressions"] = kwargs.get("regressions")
    if twin_clients is not None:
        shared_ctx_kwargs["twin_clients"] = twin_clients
    if twins is not None:
        shared_ctx_kwargs.setdefault("twin_clients", twins)
    if twin_servers is not None:
        shared_ctx_kwargs["twin_servers"] = twin_servers
    if twin_base_urls is not None:
        shared_ctx_kwargs["twin_base_urls"] = twin_base_urls
    bk = postgres_backend or db_backend or backend or kwargs.get("postgres_backend")
    if bk is not None:
        shared_ctx_kwargs["postgres_backend"] = bk
    if view_snapshots is not None:
        shared_ctx_kwargs["view_snapshots"] = view_snapshots
    if snapshots is not None:
        shared_ctx_kwargs.setdefault("view_snapshots", snapshots)
    if service_image_id:
        shared_ctx_kwargs["service_image_id"] = service_image_id
    if service_image_ids:
        shared_ctx_kwargs["service_image_ids"] = service_image_ids
    if built_images:
        shared_ctx_kwargs.setdefault("service_image_ids", built_images)
    if executor is not None:
        shared_ctx_kwargs["executor"] = executor
    if docker_executor is not None:
        shared_ctx_kwargs.setdefault("executor", docker_executor)
    if trusted_images is not None:
        shared_ctx_kwargs["trusted_images"] = trusted_images
    elif kwargs.get("trusted_images") is not None:
        shared_ctx_kwargs["trusted_images"] = kwargs.get("trusted_images")
    _managed_ext = network_managed_externally if network_managed_externally is not None else kwargs.get("network_managed_externally")
    if _managed_ext is not None:
        shared_ctx_kwargs["network_managed_externally"] = bool(_managed_ext)
    if workspace_dir is not None:
        shared_ctx_kwargs["workspace_dir"] = workspace_dir
    if dataset_roots is not None:
        shared_ctx_kwargs["dataset_roots"] = dataset_roots
    if max_case_timeout_seconds is not None:
        shared_ctx_kwargs["max_case_timeout_seconds"] = max_case_timeout_seconds
    if env is not None:
        shared_ctx_kwargs["env"] = env
    if base_env is not None:
        shared_ctx_kwargs.setdefault("env", base_env)
    if extra_env is not None:
        shared_ctx_kwargs["extra_env"] = extra_env
    if state_init is not None:
        shared_ctx_kwargs["state_init"] = state_init
    if base_url is not None:
        shared_ctx_kwargs["base_url"] = base_url

    full_cfg = dict(cfg) if isinstance(cfg, Mapping) and "runtime_seams" in cfg else {"runtime_seams": list(seam_configs.values())}
    if base_ctx is not None and cfg is None:
        full_cfg = dict(base_ctx.config)

    seams: dict[str, _BaseSeam] = {}
    root_context = SeamContext(base_ctx, config=full_cfg, **shared_ctx_kwargs) if base_ctx is not None else SeamContext(full_cfg, **shared_ctx_kwargs)
    for seam_name, seam_cfg in seam_configs.items():
        seam_type = seam_cfg.get("type")
        per_base = base_urls.get(seam_name) if isinstance(base_urls, Mapping) else None
        per_kwargs = dict(shared_ctx_kwargs)
        if per_base:
            per_kwargs["base_url"] = per_base
        seam_ctx = SeamContext(root_context, seam_name=seam_name, seam_config=seam_cfg, **per_kwargs)
        # SeamContext(base) keeps the base seam_config when names match; force ours.
        seam_ctx.seam_config = dict(seam_cfg)
        seam_ctx.runtime_seam = seam_ctx.seam_config
        seam_ctx.name = seam_name
        seam_ctx.seam_name = seam_name
        seam_ctx.type = seam_type
        if seam_type == "cli":
            seams[seam_name] = LocalSubprocessCliSeam(seam_ctx) if use_local else CliSeam(seam_ctx)
        elif seam_type == "http":
            seams[seam_name] = LocalHttpSeam(seam_ctx) if use_local else HttpSeam(seam_ctx)
        else:
            _validate_seam_type(seam_cfg)
            seams[seam_name] = LocalSubprocessCliSeam(seam_ctx)
    invoker = _SeamInvoker(seams, root_context)
    return invoker


__all__ = [
    "CliSeam",
    "HttpSeam",
    "LocalHttpSeam",
    "LocalSubprocessCliSeam",
    "SeamContext",
    "SeamError",
    "classify_observation",
    "create_seam_invoker",
    "resolve_dataset_path",
]
