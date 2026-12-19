"""UDS-controlled Digital Twin server and control client.

Implements SPEC.md §1.4.2 (Step 2b), §3.3.2, and RT-03c:
- Validates Twin behavior models against ``twin-registry.schema.json`` and
  response payloads/overrides against vendored JSON Schemas or OpenAPI 3.x specs.
- Runs two strictly separated planes in one process:
  1. TCP Data Plane (``ThreadingHTTPServer`` on ``sut-net``): serves declared
     Twin endpoints with fault schedules, vendor-schema-validated overrides,
     optional stateful CRUD persistence, and optional HMAC-SHA256 webhook
     signatures while returning HTTP ``404`` for ANY ``/_oracle*`` path.
  2. UDS Control Plane (``ThreadingUnixStreamServer`` on
     ``/run/oracle-uds/<twin_name>.sock``): serves ``/_oracle/health``,
     ``/_oracle/scenario``, ``/_oracle/reset``, and ``/_oracle/calls`` strictly
     over ``AF_UNIX`` (invisible to SUT containers).
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import hmac
import http.client
import http.server
import json
import os
import pathlib
import re
import socket
import socketserver
import threading
import urllib.parse
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator, FormatChecker
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from .schemas import validate_schema
from .yaml_io import load_structured_file

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class TwinError(RuntimeError):
    """Base error for Digital Twin server and UDS control operations."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class TwinRegistryValidationError(TwinError):
    """Raised when a Twin registry model fails ``twin-registry.schema.json``."""

    def __init__(self, message: str, *, errors: list[dict[str, Any]] | None = None) -> None:
        self.errors = errors or []
        super().__init__("INVALID_TWIN_REGISTRY", message)


class TwinControlError(TwinError):
    """Raised when a UDS control request fails or returns an HTTP error status."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 500,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.status_code = status_code
        self.payload = payload or {}
        super().__init__(code, message)


class VendorSchemaViolationError(TwinControlError):
    """Raised when a Twin response override violates the vendored vendor schema."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            "VENDOR_SCHEMA_VIOLATION",
            message,
            status_code=status_code,
            payload=payload,
        )


class TwinAssertionError(TwinError):
    """Raised when observed Twin endpoint call counts violate assertions."""

    def __init__(
        self,
        message: str,
        *,
        results: list[dict[str, Any]] | None = None,
    ) -> None:
        self.results = results or []
        super().__init__("TWIN_ASSERTION_FAILED", message)


# ---------------------------------------------------------------------------
# Vendor JSON Schema / OpenAPI 3.x Validation Helpers
# ---------------------------------------------------------------------------

_PATH_PARAM_TOKEN_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _compile_path_template(template: str) -> tuple[re.Pattern[str], bool]:
    """Compile an endpoint path (exact or ``/v1/items/{id}``) to a regex."""
    has_params = "{" in template and "}" in template
    if not has_params:
        return re.compile("^" + re.escape(template) + "$"), False
    parts: list[str] = ["^"]
    cursor = 0
    for match in _PATH_PARAM_TOKEN_RE.finditer(template):
        parts.append(re.escape(template[cursor : match.start()]))
        param_name = match.group(1)
        parts.append(f"(?P<{param_name}>[^/]+)")
        cursor = match.end()
    parts.append(re.escape(template[cursor:]))
    parts.append("$")
    return re.compile("".join(parts)), True


def _collection_key_for_template(template: str) -> str:
    """Group ``/v1/orders`` and ``/v1/orders/{id}`` into the same stateful bucket."""
    stripped = _PATH_PARAM_TOKEN_RE.sub("", template).rstrip("/")
    while "//" in stripped:
        stripped = stripped.replace("//", "/")
    return stripped or "/"


def _resolve_json_pointer(doc: Mapping[str, Any], pointer: str) -> Any:
    cleaned = pointer
    if cleaned.startswith("#"):
        cleaned = cleaned[1:]
    if not cleaned or cleaned == "/":
        return doc
    if not cleaned.startswith("/"):
        raise KeyError(f"invalid JSON pointer: {pointer!r}")
    current: Any = doc
    for raw_part in cleaned.lstrip("/").split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(current, str) and part.isdigit():
            current = current[int(part)]
        else:
            raise KeyError(f"JSON pointer {pointer!r} not found at segment {part!r}")
    return current


def _extract_endpoint_subschema(
    vendor_doc: Mapping[str, Any],
    endpoint: Mapping[str, Any],
    status_code: int,
) -> Mapping[str, Any] | None:
    """Locate the JSON Schema governing ``endpoint`` inside ``vendor_doc``."""
    resp_schema = endpoint.get("response_schema")
    if isinstance(resp_schema, Mapping):
        return resp_schema
    if isinstance(resp_schema, str) and resp_schema.strip():
        ref_str = resp_schema.strip()
        if ref_str.startswith("#/"):
            target = _resolve_json_pointer(vendor_doc, ref_str)
            if isinstance(target, Mapping):
                return target
            raise VendorSchemaViolationError(
                f"response_schema pointer {ref_str!r} does not resolve to an object schema"
            )
        components = vendor_doc.get("components")
        if isinstance(components, Mapping):
            schemas = components.get("schemas")
            if isinstance(schemas, Mapping) and isinstance(schemas.get(ref_str), Mapping):
                return schemas[ref_str]
        defs = vendor_doc.get("$defs") or vendor_doc.get("definitions")
        if isinstance(defs, Mapping) and isinstance(defs.get(ref_str), Mapping):
            return defs[ref_str]
        raise VendorSchemaViolationError(
            f"response_schema {ref_str!r} was not found in vendor_schema"
        )

    # OpenAPI 3.x paths lookup.
    paths = vendor_doc.get("paths")
    if isinstance(paths, Mapping):
        ep_path = str(endpoint.get("path", ""))
        ep_method = str(endpoint.get("method", "GET")).lower()
        path_item = paths.get(ep_path)
        if isinstance(path_item, Mapping):
            op_item = path_item.get(ep_method)
            if isinstance(op_item, Mapping):
                responses = op_item.get("responses")
                if isinstance(responses, Mapping):
                    resp_obj = (
                        responses.get(str(status_code))
                        or responses.get(status_code)  # type: ignore[arg-type]
                        or responses.get("200")
                        or responses.get("201")
                        or responses.get("default")
                    )
                    if isinstance(resp_obj, Mapping):
                        content = resp_obj.get("content")
                        if isinstance(content, Mapping):
                            app_json = content.get("application/json")
                            if isinstance(app_json, Mapping) and isinstance(
                                app_json.get("schema"), Mapping
                            ):
                                return app_json["schema"]
        return None

    # Plain JSON Schema document at root.
    if "openapi" not in vendor_doc and any(
        key in vendor_doc
        for key in ("type", "properties", "oneOf", "anyOf", "allOf", "$ref", "required")
    ):
        return vendor_doc

    return None


def _unwrap_override_entry(
    raw_override: Any,
    default_status: int,
    subschema: Mapping[str, Any] | None,
) -> tuple[int, Any, dict[str, str]]:
    """Support either direct body overrides or ``{status, body, headers}`` envelopes."""
    if isinstance(raw_override, Mapping) and "body" in raw_override:
        keys = set(raw_override.keys())
        schema_props = (
            subschema.get("properties")
            if isinstance(subschema, Mapping) and isinstance(subschema.get("properties"), Mapping)
            else {}
        )
        status_candidate = raw_override.get("status", default_status)
        if (
            keys <= {"status", "body", "headers"}
            and "body" not in schema_props
            and isinstance(status_candidate, int)
            and not isinstance(status_candidate, bool)
            and 100 <= status_candidate <= 599
        ):
            raw_headers = raw_override.get("headers")
            headers = (
                {str(k): str(v) for k, v in raw_headers.items()}
                if isinstance(raw_headers, Mapping)
                else {}
            )
            return status_candidate, raw_override["body"], headers
    return default_status, raw_override, {}


def validate_payload_against_vendor_schema(
    vendor_doc: Mapping[str, Any],
    endpoint: Mapping[str, Any],
    payload: Any,
    *,
    status_code: int = 200,
) -> None:
    """Validate ``payload`` against ``vendor_doc`` for ``endpoint`` offline."""
    subschema = _extract_endpoint_subschema(vendor_doc, endpoint, status_code)
    if subschema is None:
        raise VendorSchemaViolationError(
            f"endpoint {endpoint.get('id')!r} has no resolved vendor_schema subschema "
            f"for status {status_code}",
            payload={
                "error": "VENDOR_SCHEMA_VIOLATION",
                "endpoint_id": endpoint.get("id"),
                "status_code": status_code,
                "message": "no resolved vendor_schema subschema for endpoint",
            },
        )

    doc_id = str(
        vendor_doc.get("$id")
        or "https://oracle-gate.local/vendor-schema.json"
    )
    root_with_id = dict(vendor_doc)
    root_with_id["$id"] = doc_id

    wrapped_schema: dict[str, Any] = dict(subschema)
    wrapped_schema.setdefault("$id", doc_id)
    for shared_key in ("components", "$defs", "definitions"):
        if shared_key in vendor_doc and shared_key not in wrapped_schema:
            wrapped_schema[shared_key] = vendor_doc[shared_key]

    registry = Registry().with_resources(
        [
            (
                doc_id,
                Resource.from_contents(root_with_id, default_specification=DRAFT202012),
            )
        ]
    )
    validator = Draft202012Validator(
        wrapped_schema,
        registry=registry,
        format_checker=FormatChecker(),
    )
    errors = sorted(
        validator.iter_errors(payload),
        key=lambda err: (list(err.absolute_path), list(err.absolute_schema_path)),
    )
    if errors:
        first = errors[0]
        ptr = "/" + "/".join(str(p) for p in first.absolute_path) if first.absolute_path else "/"
        raise VendorSchemaViolationError(
            f"endpoint {endpoint.get('id')!r} override violated vendor_schema at {ptr}: {first.message}",
            payload={
                "error": "VENDOR_SCHEMA_VIOLATION",
                "endpoint_id": endpoint.get("id"),
                "path": ptr,
                "message": first.message,
            },
        )


def _is_oracle_control_path(raw_path: str) -> bool:
    """Detect ``/_oracle`` control paths including percent-encoded or double-slash variants."""
    parsed = urllib.parse.urlsplit(raw_path)
    unquoted = urllib.parse.unquote(parsed.path or "")
    collapsed = re.sub(r"/+", "/", unquoted)
    if collapsed == "/_oracle" or collapsed.startswith("/_oracle/"):
        return True
    first_seg = collapsed.lstrip("/").split("/", 1)[0]
    return first_seg.lower().startswith("_oracle")


# ---------------------------------------------------------------------------
# Separated TCP Data Plane & UDS Control Plane Servers
# ---------------------------------------------------------------------------


class _TwinThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _TwinUnixStreamServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _validate_vendor_schema_path(
    raw_path: str | pathlib.Path,
    *,
    base_dir: pathlib.Path | None,
    registry_root: pathlib.Path | None,
) -> pathlib.Path:
    text = str(raw_path).strip()
    if not text:
        raise TwinRegistryValidationError("vendor_schema path must be a non-empty string")
    normalized = text.replace("\\", "/")
    if ".." in pathlib.PurePosixPath(normalized).parts or ".." in normalized.split("/"):
        raise TwinRegistryValidationError(
            f"vendor_schema path {text!r} must not contain '..' traversal segments"
        )
    candidate = pathlib.Path(normalized)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    elif base_dir is not None:
        resolved = (base_dir / candidate).resolve()
    else:
        resolved = candidate.resolve()
    if registry_root is not None:
        root = registry_root.resolve()
        if resolved != root and root not in resolved.parents:
            raise TwinRegistryValidationError(
                f"vendor_schema path {text!r} escapes registry_root {str(root)!r}"
            )
    if base_dir is not None and not candidate.is_absolute():
        root = base_dir.resolve()
        if resolved != root and root not in resolved.parents:
            raise TwinRegistryValidationError(
                f"vendor_schema path {text!r} escapes registry directory {str(root)!r}"
            )
    return resolved


class DigitalTwinServer:
    """In-process Digital Twin with separated TCP Data Plane and UDS Control Plane."""

    def __init__(
        self,
        registry_model: Mapping[str, Any] | str | pathlib.Path,
        *,
        vendor_schema: Mapping[str, Any] | str | pathlib.Path | None = None,
        registry_base_dir: str | pathlib.Path | None = None,
        registry_root: str | pathlib.Path | None = None,
        uds_path: str | pathlib.Path | None = None,
        data_host: str = "127.0.0.1",
        data_port: int | None = None,
        hmac_secret: str | bytes | None = None,
        initial_scenario: str | None = None,
    ) -> None:
        explicit_root = (
            pathlib.Path(registry_root)
            if registry_root is not None
            else (pathlib.Path(registry_base_dir) if registry_base_dir is not None else None)
        )
        base_dir = (
            pathlib.Path(registry_base_dir)
            if registry_base_dir is not None
            else explicit_root
        )
        if isinstance(registry_model, (str, pathlib.Path)):
            reg_path = pathlib.Path(registry_model)
            if base_dir is None:
                base_dir = reg_path.parent
            loaded_model = load_structured_file(reg_path)
        else:
            loaded_model = copy.deepcopy(dict(registry_model))

        validation = validate_schema("twin-registry", loaded_model)
        if not validation["valid"]:
            first_msg = validation["errors"][0]["message"] if validation["errors"] else "invalid"
            raise TwinRegistryValidationError(
                f"Twin registry model failed schema validation: {first_msg}",
                errors=validation["errors"],
            )

        self.model: dict[str, Any] = dict(loaded_model)
        self.twin_name: str = str(self.model["twin_name"])

        if vendor_schema is None:
            vendor_path = _validate_vendor_schema_path(
                self.model["vendor_schema"],
                base_dir=base_dir,
                registry_root=explicit_root,
            )
            loaded_vendor = load_structured_file(vendor_path)
        elif isinstance(vendor_schema, (str, pathlib.Path)):
            vendor_path = _validate_vendor_schema_path(
                vendor_schema,
                base_dir=base_dir,
                registry_root=explicit_root,
            )
            loaded_vendor = load_structured_file(vendor_path)
        else:
            loaded_vendor = copy.deepcopy(dict(vendor_schema))

        if not isinstance(loaded_vendor, Mapping):
            raise TwinRegistryValidationError("vendor_schema must load to a JSON/YAML object")
        self.vendor_schema: dict[str, Any] = dict(loaded_vendor)

        self._data_host = data_host
        self._configured_data_port = (
            int(data_port) if data_port is not None else int(self.model["data_port"])
        )
        self.uds_path = pathlib.Path(
            uds_path
            if uds_path is not None
            else f"/run/oracle-uds/{self.twin_name}.sock"
        )
        self._hmac_secret_bytes: bytes | None = (
            hmac_secret.encode("utf-8")
            if isinstance(hmac_secret, str)
            else (bytes(hmac_secret) if isinstance(hmac_secret, (bytes, bytearray)) else None)
        )

        # Index endpoints (exact match before parameterized path templates).
        self._endpoints_by_id: dict[str, dict[str, Any]] = {}
        compiled_endpoints: list[tuple[bool, re.Pattern[str], dict[str, Any], str]] = []
        for ep in self.model["endpoints"]:
            ep_dict = dict(ep)
            ep_id = str(ep_dict["id"])
            if ep_id in self._endpoints_by_id:
                raise TwinRegistryValidationError(f"duplicate endpoint id: {ep_id!r}")
            self._endpoints_by_id[ep_id] = ep_dict
            regex, has_params = _compile_path_template(str(ep_dict["path"]))
            coll_key = _collection_key_for_template(str(ep_dict["path"]))
            compiled_endpoints.append((has_params, regex, ep_dict, coll_key))
        compiled_endpoints.sort(key=lambda item: item[0])
        self._compiled_endpoints = compiled_endpoints

        scenarios: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in self.model["scenarios"].items()
        }
        self._scenarios = scenarios
        if initial_scenario is not None:
            if initial_scenario not in self._scenarios:
                raise TwinRegistryValidationError(
                    f"initial_scenario {initial_scenario!r} not in scenarios"
                )
            self._default_scenario = initial_scenario
        elif "default" in self._scenarios:
            self._default_scenario = "default"
        else:
            self._default_scenario = next(iter(self._scenarios.keys()))

        # Pre-validate all static scenario response_overrides against vendor_schema.
        for scen_name, scen_def in self._scenarios.items():
            overrides = scen_def.get("response_overrides")
            if overrides is not None:
                self._validate_overrides_map(overrides, context=f"scenario:{scen_name}")

        self._lock = threading.RLock()
        self._active_scenario: str = self._default_scenario
        self._active_params: dict[str, Any] = dict(
            self._scenarios[self._default_scenario].get("params") or {}
        )
        self._inline_overrides: dict[str, Any] = {}
        self._scenario_call_counts: dict[str, int] = {
            ep_id: 0 for ep_id in self._endpoints_by_id
        }
        self._total_call_counts: dict[str, int] = {
            ep_id: 0 for ep_id in self._endpoints_by_id
        }
        self._call_log: list[dict[str, Any]] = []
        self._state_store: dict[str, dict[str, Any]] = {}
        self._state_seq: int = 0

        self._data_server: _TwinThreadingHTTPServer | None = None
        self._uds_server: _TwinUnixStreamServer | None = None
        self._data_thread: threading.Thread | None = None
        self._uds_thread: threading.Thread | None = None

    # -- Properties ----------------------------------------------------------

    @property
    def data_port(self) -> int:
        if self._data_server is not None:
            return int(self._data_server.server_address[1])
        return self._configured_data_port

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self._data_host in {"0.0.0.0", ""} else self._data_host
        return f"http://{host}:{self.data_port}"

    @property
    def active_scenario(self) -> str:
        with self._lock:
            return self._active_scenario

    # -- Lifecycle -----------------------------------------------------------

    def start(self) -> "DigitalTwinServer":
        if self._data_server is not None or self._uds_server is not None:
            return self

        self.uds_path.parent.mkdir(parents=True, exist_ok=True)
        if self.uds_path.exists() or self.uds_path.is_socket():
            self.uds_path.unlink()

        twin = self

        class _DataPlaneHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _dispatch(self) -> None:
                twin._handle_data_request(self)

            do_GET = _dispatch
            do_POST = _dispatch
            do_PUT = _dispatch
            do_PATCH = _dispatch
            do_DELETE = _dispatch
            do_HEAD = _dispatch
            do_OPTIONS = _dispatch

        class _ControlPlaneHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def address_string(self) -> str:
                return "unix-domain-socket"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _dispatch(self) -> None:
                twin._handle_control_request(self)

            do_GET = _dispatch
            do_POST = _dispatch
            do_PUT = _dispatch
            do_DELETE = _dispatch

        self._data_server = _TwinThreadingHTTPServer(
            (self._data_host, self._configured_data_port),
            _DataPlaneHandler,
        )
        try:
            self._uds_server = _TwinUnixStreamServer(
                str(self.uds_path),
                _ControlPlaneHandler,
            )
            os.chmod(self.uds_path, 0o600)
        except Exception:
            self._data_server.server_close()
            self._data_server = None
            raise

        self._data_thread = threading.Thread(
            target=self._data_server.serve_forever,
            kwargs={"poll_interval": 0.02},
            name=f"twin-data-{self.twin_name}",
            daemon=True,
        )
        self._uds_thread = threading.Thread(
            target=self._uds_server.serve_forever,
            kwargs={"poll_interval": 0.02},
            name=f"twin-uds-{self.twin_name}",
            daemon=True,
        )
        self._data_thread.start()
        self._uds_thread.start()
        return self

    def stop(self) -> None:
        if self._uds_server is not None:
            try:
                self._uds_server.shutdown()
            finally:
                self._uds_server.server_close()
                self._uds_server = None
        if self._uds_thread is not None:
            self._uds_thread.join(timeout=2.0)
            self._uds_thread = None

        if self._data_server is not None:
            try:
                self._data_server.shutdown()
            finally:
                self._data_server.server_close()
                self._data_server = None
        if self._data_thread is not None:
            self._data_thread.join(timeout=2.0)
            self._data_thread = None

        try:
            if self.uds_path.exists() or self.uds_path.is_socket():
                self.uds_path.unlink()
        except OSError:
            pass

    def __enter__(self) -> "DigitalTwinServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    # -- Validation & Internal Helpers --------------------------------------

    def _validate_overrides_map(
        self, overrides: Any, *, context: str
    ) -> dict[str, Any]:
        if not isinstance(overrides, Mapping):
            raise VendorSchemaViolationError(
                f"{context}: response_overrides must be an object mapping endpoint_id -> override",
                payload={"error": "VENDOR_SCHEMA_VIOLATION", "message": "response_overrides must be an object"},
            )
        cleaned: dict[str, Any] = {}
        for ep_id, raw_val in overrides.items():
            endpoint = self._endpoints_by_id.get(str(ep_id))
            if endpoint is None:
                raise VendorSchemaViolationError(
                    f"{context}: unknown endpoint_id {ep_id!r} in response_overrides",
                    payload={"error": "VENDOR_SCHEMA_VIOLATION", "endpoint_id": str(ep_id)},
                )
            default_status = int(endpoint.get("success_status", 200))
            subschema = _extract_endpoint_subschema(self.vendor_schema, endpoint, default_status)
            status_code, body, _headers = _unwrap_override_entry(
                raw_val, default_status, subschema
            )
            validate_payload_against_vendor_schema(
                self.vendor_schema,
                endpoint,
                body,
                status_code=status_code,
            )
            cleaned[str(ep_id)] = copy.deepcopy(raw_val)
        return cleaned

    @staticmethod
    def _read_request_bytes(handler: http.server.BaseHTTPRequestHandler) -> bytes:
        raw_len = handler.headers.get("Content-Length")
        if not raw_len:
            return b""
        try:
            length = int(raw_len)
        except ValueError:
            return b""
        if length <= 0:
            return b""
        return handler.rfile.read(length)

    @staticmethod
    def _send_json(
        handler: http.server.BaseHTTPRequestHandler,
        status: int,
        payload: Any,
        *,
        extra_headers: Mapping[str, str] | None = None,
        head_only: bool = False,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(raw)))
        handler.send_header("Connection", "close")
        if extra_headers:
            for h_key, h_val in extra_headers.items():
                handler.send_header(h_key, h_val)
        handler.end_headers()
        if not head_only:
            handler.wfile.write(raw)
            handler.wfile.flush()

    def _resolve_param_value(self, raw: Any, params: Mapping[str, Any]) -> Any:
        if isinstance(raw, str) and raw.startswith("$params."):
            key = raw[len("$params.") :]
            return params.get(key)
        return raw

    def _evaluate_fault_schedule(
        self,
        endpoint: Mapping[str, Any],
        scen_def: Mapping[str, Any],
        params: Mapping[str, Any],
        scen_call_index: int,
    ) -> tuple[int, Any, dict[str, str]] | None:
        schedule = scen_def.get("fault_schedule")
        ep_id = str(endpoint["id"])
        if isinstance(schedule, Sequence) and not isinstance(schedule, str):
            for entry in schedule:
                if not isinstance(entry, Mapping):
                    continue
                target_ep = entry.get("endpoint_id")
                if target_ep is not None and str(target_ep) != ep_id:
                    continue

                fault_status = int(self._resolve_param_value(entry.get("status", 503), params) or 503)
                fault_body = entry.get("body", {"error": "simulated_fault", "status": fault_status})
                raw_headers = entry.get("headers")
                headers = (
                    {str(k): str(v) for k, v in raw_headers.items()}
                    if isinstance(raw_headers, Mapping)
                    else {}
                )

                if "at_call" in entry:
                    at_val = self._resolve_param_value(entry["at_call"], params)
                    if isinstance(at_val, int) and scen_call_index == at_val:
                        return fault_status, copy.deepcopy(fault_body), headers
                elif "at_calls" in entry and isinstance(entry["at_calls"], Sequence):
                    if scen_call_index in entry["at_calls"]:
                        return fault_status, copy.deepcopy(fault_body), headers
                elif "fail_count" in entry or "until_call" in entry or "first_n_calls" in entry:
                    key = (
                        "fail_count"
                        if "fail_count" in entry
                        else ("until_call" if "until_call" in entry else "first_n_calls")
                    )
                    raw_limit = entry[key]
                    if key == "fail_count" and "fail_count" in params and not (
                        isinstance(raw_limit, str) and raw_limit.startswith("$params.")
                    ):
                        limit_val = params["fail_count"]
                    else:
                        limit_val = self._resolve_param_value(raw_limit, params)
                    if isinstance(limit_val, int) and not isinstance(limit_val, bool) and scen_call_index <= limit_val:
                        return fault_status, copy.deepcopy(fault_body), headers

        # Also support scenarios parameterized strictly via params.fail_count when fault_schedule is empty.
        if not schedule and "fail_count" in params:
            fc = params.get("fail_count")
            if isinstance(fc, int) and not isinstance(fc, bool) and scen_call_index <= fc:
                fault_status = int(params.get("fault_status", 503))
                return fault_status, {"error": "simulated_fault", "status": fault_status}, {}

        return None

    def _effective_hmac_secret(
        self, endpoint: Mapping[str, Any], scen_def: Mapping[str, Any]
    ) -> bytes | None:
        for container in (scen_def, endpoint):
            for key in ("hmac_secret", "webhook_hmac_secret"):
                val = container.get(key)
                if isinstance(val, str) and val:
                    return val.encode("utf-8")
        return self._hmac_secret_bytes

    def _match_endpoint(
        self, method: str, clean_path: str
    ) -> tuple[dict[str, Any], dict[str, str], str] | None:
        upper_method = method.upper()
        for _has_params, regex, ep_dict, coll_key in self._compiled_endpoints:
            ep_method = str(ep_dict["method"]).upper()
            if ep_method != upper_method and not (upper_method == "HEAD" and ep_method == "GET"):
                continue
            match = regex.match(clean_path)
            if match is not None:
                return ep_dict, match.groupdict(), coll_key
        return None

    # -- TCP Data Plane Handler ---------------------------------------------

    def _handle_data_request(self, handler: http.server.BaseHTTPRequestHandler) -> None:
        raw_path = handler.path
        _req_bytes = self._read_request_bytes(handler)

        # RT-03c HARD SECURITY INVARIANT: Control plane NEVER exists on TCP data port!
        if _is_oracle_control_path(raw_path):
            self._send_json(
                handler,
                404,
                {"error": "not found"},
                head_only=(handler.command == "HEAD"),
            )
            return

        parsed_url = urllib.parse.urlsplit(raw_path)
        clean_path = parsed_url.path or "/"
        matched = self._match_endpoint(handler.command, clean_path)
        if matched is None:
            self._send_json(
                handler,
                404,
                {"error": "endpoint not found", "path": clean_path},
                head_only=(handler.command == "HEAD"),
            )
            return

        endpoint, path_params, coll_key = matched
        ep_id = str(endpoint["id"])
        req_json: Any = None
        if _req_bytes:
            try:
                req_json = json.loads(_req_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                req_json = None

        with self._lock:
            self._scenario_call_counts[ep_id] = self._scenario_call_counts.get(ep_id, 0) + 1
            self._total_call_counts[ep_id] = self._total_call_counts.get(ep_id, 0) + 1
            scen_call_idx = self._scenario_call_counts[ep_id]
            total_call_idx = self._total_call_counts[ep_id]

            scen_def = self._scenarios[self._active_scenario]
            params = dict(self._active_params)

            fault = self._evaluate_fault_schedule(endpoint, scen_def, params, scen_call_idx)
            if fault is not None:
                status_code, resp_body, resp_headers = fault
            else:
                default_status = int(endpoint.get("success_status", 200))
                subschema = _extract_endpoint_subschema(
                    self.vendor_schema, endpoint, default_status
                )
                scen_overrides = scen_def.get("response_overrides")
                is_stateful = bool(scen_def.get("stateful") or endpoint.get("stateful"))

                if ep_id in self._inline_overrides:
                    status_code, resp_body, resp_headers = _unwrap_override_entry(
                        copy.deepcopy(self._inline_overrides[ep_id]),
                        default_status,
                        subschema,
                    )
                elif isinstance(scen_overrides, Mapping) and ep_id in scen_overrides:
                    status_code, resp_body, resp_headers = _unwrap_override_entry(
                        copy.deepcopy(scen_overrides[ep_id]),
                        default_status,
                        subschema,
                    )
                elif is_stateful:
                    status_code, resp_body, resp_headers = self._handle_stateful_op(
                        handler.command.upper(),
                        endpoint,
                        coll_key,
                        path_params,
                        req_json,
                        default_status,
                    )
                elif "default_response" in endpoint:
                    status_code = default_status
                    resp_body = copy.deepcopy(endpoint["default_response"])
                    resp_headers = {}
                else:
                    status_code = default_status
                    resp_body = {"ok": True, "endpoint_id": ep_id}
                    resp_headers = {}

            hmac_secret = self._effective_hmac_secret(endpoint, scen_def)
            if hmac_secret is not None:
                serialized = json.dumps(
                    resp_body, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")
                digest = hmac.new(hmac_secret, serialized, hashlib.sha256).hexdigest()
                resp_headers = dict(resp_headers)
                resp_headers["X-Oracle-Twin-Signature"] = f"sha256={digest}"

            incoming_sig = handler.headers.get("X-Oracle-Twin-Signature")
            sig_valid: bool | None = None
            if incoming_sig is not None and hmac_secret is not None:
                expected_in = (
                    "sha256="
                    + hmac.new(hmac_secret, _req_bytes, hashlib.sha256).hexdigest()
                )
                sig_valid = hmac.compare_digest(incoming_sig.strip(), expected_in)

            record: dict[str, Any] = {
                "endpoint_id": ep_id,
                "method": handler.command.upper(),
                "path": raw_path,
                "status": status_code,
                "timestamp": _utc_now_iso(),
                "call_index": total_call_idx,
            }
            if sig_valid is not None:
                record["request_signature_valid"] = sig_valid
            self._call_log.append(record)

        self._send_json(
            handler,
            status_code,
            resp_body,
            extra_headers=resp_headers,
            head_only=(handler.command == "HEAD"),
        )

    def _handle_stateful_op(
        self,
        method: str,
        endpoint: Mapping[str, Any],
        coll_key: str,
        path_params: Mapping[str, str],
        req_json: Any,
        default_status: int,
    ) -> tuple[int, Any, dict[str, str]]:
        bucket = self._state_store.setdefault(coll_key, {})
        param_id = next(iter(path_params.values()), None)

        if method in {"POST", "PUT", "PATCH"}:
            payload_obj: dict[str, Any] = (
                copy.deepcopy(dict(req_json)) if isinstance(req_json, Mapping) else {"value": req_json}
            )
            if param_id is not None:
                item_id = str(param_id)
                payload_obj.setdefault("id", item_id)
            elif "id" in payload_obj and payload_obj["id"] is not None:
                item_id = str(payload_obj["id"])
            else:
                self._state_seq += 1
                item_id = f"item-{self._state_seq}"
                payload_obj["id"] = item_id

            if method == "PATCH" and item_id in bucket and isinstance(bucket[item_id], dict):
                merged = copy.deepcopy(bucket[item_id])
                merged.update(payload_obj)
                bucket[item_id] = merged
                return default_status, copy.deepcopy(merged), {}

            bucket[item_id] = payload_obj
            return default_status, copy.deepcopy(payload_obj), {}

        if method == "DELETE":
            if param_id is not None and str(param_id) in bucket:
                removed = bucket.pop(str(param_id))
                return default_status, {"deleted": True, "item": removed}, {}
            return 404, {"error": "not_found"}, {}

        # GET / HEAD
        if param_id is not None:
            key = str(param_id)
            if key in bucket:
                return default_status, copy.deepcopy(bucket[key]), {}
            if "default_response" in endpoint:
                return default_status, copy.deepcopy(endpoint["default_response"]), {}
            return 404, {"error": "not_found", "id": key}, {}

        items_list = [copy.deepcopy(val) for val in bucket.values()]
        default_resp = endpoint.get("default_response")
        if isinstance(default_resp, Mapping) and "items" in default_resp:
            wrapped = copy.deepcopy(dict(default_resp))
            wrapped["items"] = items_list
            return default_status, wrapped, {}
        return default_status, items_list, {}

    # -- UDS Control Plane Handler ------------------------------------------

    def _handle_control_request(self, handler: http.server.BaseHTTPRequestHandler) -> None:
        raw_bytes = self._read_request_bytes(handler)
        parsed = urllib.parse.urlsplit(handler.path)
        route = parsed.path

        if handler.command == "GET" and route == "/_oracle/health":
            with self._lock:
                payload = {
                    "status": "ok",
                    "twin_name": self.twin_name,
                    "active_scenario": self._active_scenario,
                }
            self._send_json(handler, 200, payload)
            return

        if handler.command == "GET" and route == "/_oracle/calls":
            with self._lock:
                payload = {
                    "twin_name": self.twin_name,
                    "counts": dict(self._total_call_counts),
                    "calls": list(self._call_log),
                }
            self._send_json(handler, 200, payload)
            return

        if handler.command == "POST" and route == "/_oracle/reset":
            with self._lock:
                self._active_scenario = self._default_scenario
                self._active_params = dict(
                    self._scenarios[self._default_scenario].get("params") or {}
                )
                self._inline_overrides = {}
                self._scenario_call_counts = {
                    ep_id: 0 for ep_id in self._endpoints_by_id
                }
                self._total_call_counts = {
                    ep_id: 0 for ep_id in self._endpoints_by_id
                }
                self._call_log.clear()
                self._state_store.clear()
                self._state_seq = 0
            self._send_json(
                handler,
                200,
                {"status": "reset", "twin_name": self.twin_name},
            )
            return

        if handler.command == "POST" and route == "/_oracle/scenario":
            try:
                body = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(
                    handler,
                    400,
                    {"error": "INVALID_JSON", "message": str(exc)},
                )
                return

            if not isinstance(body, Mapping):
                self._send_json(
                    handler,
                    400,
                    {"error": "INVALID_PAYLOAD", "message": "scenario request must be a JSON object"},
                )
                return

            scen_name = body.get("registry_scenario")
            if not isinstance(scen_name, str) or scen_name not in self._scenarios:
                self._send_json(
                    handler,
                    400,
                    {
                        "error": "UNKNOWN_SCENARIO",
                        "message": f"unknown registry_scenario {scen_name!r}",
                    },
                )
                return

            raw_params = body.get("params")
            if raw_params is not None and not isinstance(raw_params, Mapping):
                self._send_json(
                    handler,
                    400,
                    {"error": "INVALID_PARAMS", "message": "params must be an object"},
                )
                return

            raw_overrides = body.get("response_overrides")
            validated_overrides: dict[str, Any] = {}
            if raw_overrides is not None:
                try:
                    validated_overrides = self._validate_overrides_map(
                        raw_overrides, context=f"activate:{scen_name}"
                    )
                except VendorSchemaViolationError as exc:
                    err_payload = exc.payload or {
                        "error": "VENDOR_SCHEMA_VIOLATION",
                        "message": str(exc),
                    }
                    err_payload.setdefault("error", "VENDOR_SCHEMA_VIOLATION")
                    err_payload.setdefault("message", str(exc))
                    self._send_json(handler, 400, err_payload)
                    return

            with self._lock:
                scen_defaults = dict(self._scenarios[scen_name].get("params") or {})
                if isinstance(raw_params, Mapping):
                    scen_defaults.update(raw_params)
                self._active_scenario = scen_name
                self._active_params = scen_defaults
                self._inline_overrides = validated_overrides
                self._scenario_call_counts = {
                    ep_id: 0 for ep_id in self._endpoints_by_id
                }

            self._send_json(
                handler,
                200,
                {
                    "status": "activated",
                    "twin_name": self.twin_name,
                    "registry_scenario": scen_name,
                    "params": scen_defaults,
                },
            )
            return

        self._send_json(handler, 404, {"error": "unknown control endpoint", "path": route})


# ---------------------------------------------------------------------------
# UDS Control Client (Grader -> Twin over AF_UNIX)
# ---------------------------------------------------------------------------


class _UnixHTTPConnection(http.client.HTTPConnection):
    """``HTTPConnection`` connecting exclusively over ``AF_UNIX`` ``SOCK_STREAM``."""

    def __init__(self, uds_path: str | pathlib.Path, *, timeout: float = 5.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self.uds_path = str(uds_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not None:
            sock.settimeout(self.timeout)
        sock.connect(self.uds_path)
        self.sock = sock


class TwinAssertionResults(list):  # type: ignore[type-arg]
    """Per-endpoint assertion rows with mapping-style summary access.

    Behaves as the list of result rows (indexable, iterable) while also
    exposing ``["passed"]`` / ``["results"]`` / ``["counts"]`` mapping
    access and a ``passed`` attribute for dict-style callers.
    """

    @property
    def passed(self) -> bool:
        return all(bool(row.get("passed")) for row in self if isinstance(row, Mapping))

    @property
    def results(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self if isinstance(row, Mapping)]

    @property
    def counts(self) -> dict[str, int]:
        return {
            str(row.get("endpoint_id")): int(row.get("observed_calls") or 0)
            for row in self
            if isinstance(row, Mapping)
        }

    def __getitem__(self, key: Any) -> Any:  # type: ignore[override]
        if isinstance(key, str):
            if key == "passed":
                return self.passed
            if key in {"results", "assertions", "rows"}:
                return self.results
            if key == "counts":
                return self.counts
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except (KeyError, IndexError, TypeError):
            return default

    def keys(self):  # type: ignore[no-untyped-def]
        return ["passed", "results", "counts"]


class TwinUdsClient:
    """Trusted Grader control client communicating with a Digital Twin over UDS."""

    def __init__(
        self, uds_path: str | pathlib.Path, *, timeout: float = 5.0
    ) -> None:
        self.uds_path = pathlib.Path(uds_path)
        self.timeout = timeout

    def _request_json(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        conn = _UnixHTTPConnection(self.uds_path, timeout=self.timeout)
        try:
            encoded: bytes | None = None
            headers = {"Host": "oracle-uds"}
            if body is not None:
                encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
                headers["Content-Type"] = "application/json"
                headers["Content-Length"] = str(len(encoded))
            conn.request(method, path, body=encoded, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
        except OSError as exc:
            raise TwinControlError(
                "TWIN_UDS_CONNECTION_FAILED",
                f"failed UDS request {method} {path} on {str(self.uds_path)!r}: {exc}",
            ) from exc
        finally:
            conn.close()

        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TwinControlError(
                "TWIN_UDS_INVALID_JSON",
                f"non-JSON response ({status}) from Twin UDS {path}",
                status_code=status,
            ) from exc

        payload = parsed if isinstance(parsed, dict) else {"data": parsed}
        if status >= 400:
            err_code = str(payload.get("error") or "TWIN_CONTROL_HTTP_ERROR")
            msg = str(payload.get("message") or f"HTTP {status} from Twin UDS {path}")
            if err_code == "VENDOR_SCHEMA_VIOLATION":
                raise VendorSchemaViolationError(
                    msg, status_code=status, payload=payload
                )
            raise TwinControlError(
                err_code, msg, status_code=status, payload=payload
            )
        return payload

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/_oracle/health")

    def activate_scenario(
        self,
        registry_scenario: str,
        params: Mapping[str, Any] | None = None,
        response_overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        req_body: dict[str, Any] = {"registry_scenario": registry_scenario}
        if params is not None:
            req_body["params"] = dict(params)
        if response_overrides is not None:
            req_body["response_overrides"] = dict(response_overrides)
        return self._request_json("POST", "/_oracle/scenario", req_body)

    def reset(self) -> dict[str, Any]:
        return self._request_json("POST", "/_oracle/reset", {})

    def get_calls(self) -> dict[str, Any]:
        return self._request_json("GET", "/_oracle/calls")

    def assert_twin_assertions(
        self,
        twin_assertions: Sequence[Mapping[str, Any]],
    ) -> TwinAssertionResults:
        """Verify ``min_calls`` and optional ``max_calls`` per ``endpoint_id``."""
        snapshot = self.get_calls()
        twin_name = str(snapshot.get("twin_name", ""))
        counts = snapshot.get("counts")
        counts_map = counts if isinstance(counts, Mapping) else {}

        results: list[dict[str, Any]] = []
        failures: list[str] = []

        for item in twin_assertions:
            target_twin = item.get("twin")
            if isinstance(target_twin, str) and twin_name and target_twin != twin_name:
                continue

            ep_id = str(item["endpoint_id"])
            min_calls = int(item.get("min_calls", 0))
            raw_max = item.get("max_calls")
            max_calls = int(raw_max) if raw_max is not None else None
            observed = int(counts_map.get(ep_id, 0))

            passed = observed >= min_calls and (
                max_calls is None or observed <= max_calls
            )
            row = {
                "twin": twin_name,
                "endpoint_id": ep_id,
                "observed_calls": observed,
                "min_calls": min_calls,
                "max_calls": max_calls,
                "passed": passed,
            }
            results.append(row)
            if not passed:
                bound_desc = f"min={min_calls}" + (
                    f", max={max_calls}" if max_calls is not None else ""
                )
                failures.append(
                    f"{twin_name}:{ep_id} observed {observed} call(s), expected {bound_desc}"
                )

        if failures:
            raise TwinAssertionError(
                "; ".join(failures),
                results=results,
            )
        return TwinAssertionResults(results)
