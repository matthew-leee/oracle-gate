"""Role-separated Postgres oracle views with parameterized assertions.

Implements SPEC.md SS3.3.2 (parts 1-4) and RT-03e:
- Three strictly separated roles (``oracle_admin``, ``sut_app``,
  ``oracle_ro``) provisioned with distinct CSPRNG passwords; the admin and
  read-only passwords are never exposed to the SUT.
- Pre-assertion view integrity verification (OID, owner, definition hash,
  non-superuser SUT role) failing closed with ``DB_VIEW_TAMPERED``.
- A parameterized SQL compiler: every assertion value compiles to a
  ``$1, $2, ...`` bind placeholder with zero string interpolation of values,
  and every column is whitelisted against ``allowed_columns`` first.
- A production ``docker exec`` + ``psql`` backend and a faithful offline
  SQLite-backed in-memory backend that enforces the same role separation
  (``sut_app`` receives ``PermissionError`` for view DDL in ``oracle_views``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import pathlib
import re
import secrets
import sqlite3
import subprocess
import threading
from typing import Any, Mapping, Protocol, Sequence

from .expr_eval import UnsupportedCapabilityError, evaluate_matcher, resolve_selector
from .schemas import validate_schema

__all__ = [
    "CompiledDbQuery",
    "DbViewAssertionError",
    "DbViewTamperedError",
    "DockerPsqlBackend",
    "InMemoryRoleSeparatedPostgres",
    "InvalidDbColumnError",
    "PostgresBackend",
    "RoleSeparatedCredentials",
    "UnsupportedCapabilityError",
    "ViewSnapshot",
    "check_db_service_config",
    "compile_db_view_query",
    "evaluate_db_view_assertions",
    "generate_role_setup_sql",
    "generate_view_creation_sql",
    "normalize_view_definition",
    "snapshot_oracle_views",
    "verify_view_integrity",
]

_VIEW_FQN_RE = re.compile(r"^oracle_views\.[a-z_][a-z0-9_]*$")
_COLUMN_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
_ORDER_BY_RE = re.compile(r"^([a-z_][a-z0-9_]*)(?:[ ]+(asc|desc|ASC|DESC))?$")
_SQL_DDL_IN_ORACLE_VIEWS_RE = re.compile(
    r"\b(CREATE(?:\s+OR\s+REPLACE)?\s+VIEW|ALTER\s+VIEW|DROP\s+VIEW)\b[^;]*\boracle_views\b",
    re.IGNORECASE,
)
_SELECTOR_PREFIXES = ("$response.", "$stdout.", "$gen.", "$exit_code", "$status", "$stdout")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DbViewAssertionError(ValueError):
    """A DB view assertion is malformed or failed schema validation."""

    def __init__(self, message: str, *, code: str = "INVALID_DB_VIEW_ASSERTION") -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class InvalidDbColumnError(DbViewAssertionError):
    """A ``where`` / ``order_by`` column is absent from ``allowed_columns``."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="INVALID_DB_COLUMN")


class DbViewTamperedError(RuntimeError):
    """An oracle view or role changed after the integrity snapshot."""

    def __init__(self, message: str = "DB_VIEW_TAMPERED") -> None:
        self.code = "DB_VIEW_TAMPERED"
        text = str(message)
        if "DB_VIEW_TAMPERED" not in text:
            text = f"DB_VIEW_TAMPERED: {text}"
        super().__init__(text)


# ---------------------------------------------------------------------------
# Service config gate (SPEC SS3.3.2 part 3)
# ---------------------------------------------------------------------------


def _is_truthy_superuser_flag(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "on"}
    return False


def _contains_superuser_requirement(node: Any) -> bool:
    if isinstance(node, Mapping):
        if _is_truthy_superuser_flag(node.get("sut_requires_superuser")):
            return True
        return any(_contains_superuser_requirement(v) for v in node.values())
    if isinstance(node, (list, tuple)):
        return any(_contains_superuser_requirement(v) for v in node)
    return False


def check_db_service_config(service_cfg: Any) -> bool:
    """Fail closed with ``UNSUPPORTED_CAPABILITY`` for superuser SUT configs.

    Accepts a single ephemeral-service mapping or a larger config document;
    any nested ``sut_requires_superuser: true`` triggers the failure.
    Returns ``True`` when the configuration is acceptable.
    """

    if _contains_superuser_requirement(service_cfg):
        raise UnsupportedCapabilityError(
            "UNSUPPORTED_CAPABILITY: sut_requires_superuser is true; the DB-view "
            "seam fails closed rather than running a forgeable superuser SUT role"
        )
    return True


# ---------------------------------------------------------------------------
# Role-separated credentials and SQL generators
# ---------------------------------------------------------------------------


def _fresh_password() -> str:
    return secrets.token_urlsafe(24)


@dataclasses.dataclass(frozen=True)
class RoleSeparatedCredentials:
    """Per-run CSPRNG passwords for the three Postgres roles."""

    oracle_admin_password: str
    sut_app_password: str
    oracle_ro_password: str

    def __post_init__(self) -> None:
        values = (
            self.oracle_admin_password,
            self.sut_app_password,
            self.oracle_ro_password,
        )
        if any(not isinstance(v, str) or not v for v in values):
            raise ValueError("all three role passwords must be non-empty strings")
        if len(set(values)) != 3:
            raise ValueError("role passwords must be three distinct values")

    @classmethod
    def generate(cls) -> "RoleSeparatedCredentials":
        passwords = [_fresh_password() for _ in range(3)]
        while len(set(passwords)) != 3:  # pragma: no cover - astronomically unlikely
            passwords = [_fresh_password() for _ in range(3)]
        return cls(
            oracle_admin_password=passwords[0],
            sut_app_password=passwords[1],
            oracle_ro_password=passwords[2],
        )

    # --- convenient aliases ------------------------------------------------
    @property
    def admin_password(self) -> str:
        return self.oracle_admin_password

    @property
    def sut_password(self) -> str:
        return self.sut_app_password

    @property
    def ro_password(self) -> str:
        return self.oracle_ro_password

    @property
    def passwords(self) -> dict[str, str]:
        return {
            "oracle_admin": self.oracle_admin_password,
            "sut_app": self.sut_app_password,
            "oracle_ro": self.oracle_ro_password,
        }

    def password_for_role(self, role: str) -> str:
        mapping = {
            "oracle_admin": self.oracle_admin_password,
            "sut_app": self.sut_app_password,
            "oracle_ro": self.oracle_ro_password,
        }
        try:
            return mapping[role]
        except KeyError:
            raise KeyError(f"unknown role {role!r}") from None

    def sut_visible_env(self) -> dict[str, str]:
        """Environment safe to expose to the SUT: only the ``sut_app`` password."""
        return {"PGPASSWORD": self.sut_app_password}


def _sql_literal(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _coerce_credentials(value: Any) -> RoleSeparatedCredentials:
    if isinstance(value, RoleSeparatedCredentials):
        return value
    if isinstance(value, Mapping):
        return RoleSeparatedCredentials(
            oracle_admin_password=str(
                value.get("oracle_admin_password") or value.get("oracle_admin") or ""
            ),
            sut_app_password=str(value.get("sut_app_password") or value.get("sut_app") or ""),
            oracle_ro_password=str(
                value.get("oracle_ro_password") or value.get("oracle_ro") or ""
            ),
        )
    return RoleSeparatedCredentials.generate()


def generate_role_setup_sql(credentials: Any = None) -> str:
    """Emit role/schema provisioning SQL for ``oracle_views``.

    ``sut_app`` is explicitly ``LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE
    NOINHERIT``; ``oracle_admin`` owns the ``oracle_views`` schema; and
    ``oracle_ro`` receives only ``USAGE`` + ``SELECT`` on ``oracle_views``.
    """

    creds = _coerce_credentials(credentials)
    lines = [
        "CREATE ROLE oracle_admin WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD "
        + _sql_literal(creds.oracle_admin_password)
        + ";",
        "CREATE ROLE sut_app WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD "
        + _sql_literal(creds.sut_app_password)
        + ";",
        "CREATE ROLE oracle_ro WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD "
        + _sql_literal(creds.oracle_ro_password)
        + ";",
        "CREATE SCHEMA oracle_views AUTHORIZATION oracle_admin;",
        "ALTER SCHEMA oracle_views OWNER TO oracle_admin;",
        "REVOKE ALL ON SCHEMA oracle_views FROM PUBLIC, sut_app;",
        "GRANT USAGE ON SCHEMA oracle_views TO oracle_ro;",
        "GRANT SELECT ON ALL TABLES IN SCHEMA oracle_views TO oracle_ro;",
        "REVOKE ALL ON SCHEMA oracle_views FROM PUBLIC;",
        "REVOKE ALL ON SCHEMA public FROM PUBLIC, oracle_ro;",
        "REVOKE CREATE ON SCHEMA public FROM PUBLIC;",
        "ALTER DEFAULT PRIVILEGES FOR ROLE sut_app IN SCHEMA public "
        "GRANT SELECT ON TABLES TO oracle_admin;",
    ]
    return "\n".join(lines) + "\n"


def normalize_view_definition(definition: str) -> str:
    """Collapse whitespace and trailing semicolons for stable hashing."""

    text = str(definition).strip()
    while text.endswith(";"):
        text = text[:-1].strip()
    return " ".join(text.split())


def definition_sha256(definition: str) -> str:
    return hashlib.sha256(normalize_view_definition(definition).encode("utf-8")).hexdigest()


def _normalize_view_fqn(name: str) -> str:
    raw = str(name).strip().strip('"')
    if _VIEW_FQN_RE.match(raw):
        return raw
    candidate = raw if raw.startswith("oracle_views.") else f"oracle_views.{raw}"
    candidate = candidate.strip('"')
    # Allow a bare view name with an optional quoted schema prefix.
    bare = candidate.split(".")[-1].strip('"')
    candidate = f"oracle_views.{bare}"
    if not _VIEW_FQN_RE.match(candidate):
        raise DbViewAssertionError(f"invalid oracle view name {name!r}")
    return candidate


def _strip_create_view_prefix(definition: str) -> str:
    text = str(definition).strip()
    match = re.match(
        r"CREATE(?:\s+OR\s+REPLACE)?\s+VIEW\s+(?:\"?oracle_views\"?\s*\.\s*)?"
        r"(?:\"?[A-Za-z_][A-Za-z0-9_]*\"?)\s+AS\s+",
        text,
        re.IGNORECASE,
    )
    if match:
        return text[match.end() :].strip()
    return text


def generate_view_creation_sql(views: Any = None, credentials: Any = None) -> str:
    """Emit ``CREATE VIEW`` SQL owned by ``oracle_admin`` plus RO grants.

    Accepts ``{view_fqn: definition}``, an iterable of ``(name, definition)``
    pairs / dicts, or (view definitions, credentials) in either order when
    the first argument is a credentials object/mapping and the second holds
    the definitions.
    """

    # Tolerate (credentials, views) ordering.
    if isinstance(views, (RoleSeparatedCredentials,)) and credentials is not None:
        views, credentials = credentials, views
    del credentials  # Grants reference role names only; passwords stay out.

    items: list[tuple[str, str]] = []
    if isinstance(views, Mapping):
        items = [(str(k), str(v)) for k, v in views.items()]
    elif isinstance(views, (list, tuple)):
        for entry in views:
            if isinstance(entry, Mapping):
                name = entry.get("view") or entry.get("name") or entry.get("view_fqn")
                definition = entry.get("definition") or entry.get("sql") or entry.get("query")
                if name is not None and definition is not None:
                    items.append((str(name), str(definition)))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                items.append((str(entry[0]), str(entry[1])))
    elif views is not None:
        raise DbViewAssertionError("view definitions must be a mapping or a sequence")

    lines = ["SET ROLE oracle_admin;"]
    for raw_name, raw_definition in items:
        fqn = _normalize_view_fqn(raw_name)
        body = _strip_create_view_prefix(raw_definition)
        while body.endswith(";"):
            body = body[:-1].rstrip()
        schema, view = fqn.split(".", 1)
        lines.append(f'CREATE OR REPLACE VIEW "{schema}"."{view}" AS {body};')
        lines.append(f'GRANT SELECT ON "{schema}"."{view}" TO oracle_ro;')
    lines.append("RESET ROLE;")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# View snapshots and integrity verification
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ViewSnapshot:
    """Integrity snapshot of one ``oracle_views`` view at initialization."""

    view_fqn: str
    oid: int
    owner: str
    definition_sha256: str
    columns: tuple[str, ...] = ()

    @property
    def view(self) -> str:
        return self.view_fqn

    @property
    def definition_hash(self) -> str:
        return self.definition_sha256


def _snapshot_from_entry(entry: Any) -> ViewSnapshot:
    if isinstance(entry, ViewSnapshot):
        return entry
    if isinstance(entry, Mapping):
        fqn = str(entry.get("view_fqn") or entry.get("view") or entry.get("name") or "")
        view_hash = entry.get("definition_sha256") or entry.get("definition_hash")
        if not view_hash and entry.get("definition"):
            view_hash = definition_sha256(str(entry["definition"]))
        columns_raw = entry.get("columns") or []
        columns = tuple(str(c) for c in columns_raw) if isinstance(columns_raw, (list, tuple)) else ()
        return ViewSnapshot(
            view_fqn=fqn,
            oid=int(entry.get("oid") or 0),
            owner=str(entry.get("owner") or entry.get("view_owner") or ""),
            definition_sha256=str(view_hash or ""),
            columns=columns,
        )
    raise DbViewAssertionError(f"cannot build a view snapshot from {type(entry).__name__}")


def _backend_list_views(backend: Any) -> list[Any]:
    for method_name in ("list_views", "list_oracle_views", "get_views"):
        method = getattr(backend, method_name, None)
        if callable(method):
            result = method()
            return list(result) if result is not None else []
    views_attr = getattr(backend, "views", None)
    if isinstance(views_attr, Mapping):
        entries: list[Any] = []
        for fqn, value in views_attr.items():
            if isinstance(value, Mapping):
                merged = dict(value)
                merged.setdefault("view_fqn", fqn)
                entries.append(merged)
            else:
                entries.append(value)
        return entries
    if isinstance(views_attr, (list, tuple)):
        return list(views_attr)
    raise DbViewAssertionError(
        "backend does not expose oracle views (expected list_views() or a views mapping)"
    )


def _backend_get_view(backend: Any, view_fqn: str) -> Mapping[str, Any] | None:
    for method_name in ("get_view", "get_view_info", "view_info"):
        method = getattr(backend, method_name, None)
        if callable(method):
            try:
                found = method(view_fqn)
            except TypeError:
                continue
            if found is None:
                return None
            if isinstance(found, ViewSnapshot):
                return {
                    "view_fqn": found.view_fqn,
                    "oid": found.oid,
                    "owner": found.owner,
                    "definition_sha256": found.definition_sha256,
                    "columns": list(found.columns),
                }
            if isinstance(found, Mapping):
                return found
            return None
    for entry in _backend_list_views(backend):
        snap = _snapshot_from_entry(entry) if not isinstance(entry, Mapping) else None
        candidate_fqn = (
            snap.view_fqn
            if snap is not None
            else str(entry.get("view_fqn") or entry.get("view") or "")
        )
        if candidate_fqn == view_fqn:
            if isinstance(entry, Mapping):
                return entry
            return {
                "view_fqn": snap.view_fqn,  # type: ignore[union-attr]
                "oid": snap.oid,  # type: ignore[union-attr]
                "owner": snap.owner,  # type: ignore[union-attr]
                "definition_sha256": snap.definition_sha256,  # type: ignore[union-attr]
                "columns": list(snap.columns),  # type: ignore[union-attr]
            }
    return None


def _backend_role_is_superuser(backend: Any, role: str) -> bool | None:
    for method_name in ("get_role", "role_info", "get_role_info", "is_superuser"):
        method = getattr(backend, method_name, None)
        if callable(method):
            try:
                found = method(role)
            except TypeError:
                continue
            if isinstance(found, bool):
                return found
            if isinstance(found, Mapping):
                if "rolsuper" in found:
                    return bool(found["rolsuper"])
                if "is_superuser" in found:
                    return bool(found["is_superuser"])
                if "superuser" in found:
                    return bool(found["superuser"])
            if found is None:
                continue
    roles_attr = getattr(backend, "roles", None)
    if isinstance(roles_attr, Mapping) and role in roles_attr:
        value = roles_attr[role]
        if isinstance(value, bool):
            return value
        if isinstance(value, Mapping):
            return bool(value.get("rolsuper", value.get("is_superuser", False)))
    return None


def snapshot_oracle_views(backend: Any) -> dict[str, ViewSnapshot]:
    """Record OID/owner/definition-hash/columns for every oracle view."""

    dedicated = getattr(backend, "snapshot_oracle_views", None)
    # Avoid recursing into this very function on custom backends that reuse
    # the name with a compatible signature.
    snapshots: dict[str, ViewSnapshot] = {}
    if callable(dedicated) and getattr(backend, "_oracle_snapshot_self", False) is not True:
        try:
            produced = dedicated()
        except TypeError:
            produced = None
        if isinstance(produced, Mapping) and produced:
            for fqn, entry in produced.items():
                snap = _snapshot_from_entry(entry)
                snapshots[str(fqn)] = snap
            if snapshots:
                return snapshots
    for entry in _backend_list_views(backend):
        snap = _snapshot_from_entry(entry)
        if snap.view_fqn:
            snapshots[snap.view_fqn] = snap
    return snapshots


def _coerce_snapshot(snapshots: Any, view_fqn: str) -> ViewSnapshot:
    if isinstance(snapshots, ViewSnapshot):
        return snapshots
    if isinstance(snapshots, Mapping):
        if view_fqn in snapshots:
            return _snapshot_from_entry(snapshots[view_fqn])
        # A single {view_fqn: entry} style mapping value match.
        for value in snapshots.values():
            if isinstance(value, ViewSnapshot) and value.view_fqn == view_fqn:
                return value
    raise DbViewTamperedError(
        f"DB_VIEW_TAMPERED: no integrity snapshot recorded for {view_fqn}"
    )


def verify_view_integrity(backend: Any, snapshots: Any, view_fqn: str) -> bool:
    """Verify one view against its snapshot, failing closed on any tamper.

    Checks ``sut_app`` is not a superuser, the view exists with
    ``relkind == 'v'``, and OID / owner (``oracle_admin``) / definition hash
    all match the snapshot taken at initialization.
    """

    snapshot = _coerce_snapshot(snapshots, view_fqn)

    sut_super = _backend_role_is_superuser(backend, "sut_app")
    if sut_super is True:
        raise DbViewTamperedError("DB_VIEW_TAMPERED: sut_app has rolsuper=true")

    current = _backend_get_view(backend, view_fqn)
    if current is None:
        raise DbViewTamperedError(f"DB_VIEW_TAMPERED: view {view_fqn} is missing or dropped")

    relkind = current.get("relkind")
    if relkind is not None and str(relkind) != "v":
        raise DbViewTamperedError(
            f"DB_VIEW_TAMPERED: {view_fqn} relkind={relkind!r}, expected 'v'"
        )

    current_oid = current.get("oid")
    if current_oid is None or int(current_oid) != int(snapshot.oid):
        raise DbViewTamperedError(
            f"DB_VIEW_TAMPERED: {view_fqn} OID changed "
            f"(snapshot={snapshot.oid}, current={current_oid!r})"
        )

    current_owner = str(current.get("owner") or current.get("view_owner") or "")
    if current_owner != "oracle_admin" or current_owner != snapshot.owner:
        raise DbViewTamperedError(
            f"DB_VIEW_TAMPERED: {view_fqn} owner changed "
            f"(snapshot={snapshot.owner!r}, current={current_owner!r})"
        )

    current_hash = current.get("definition_sha256") or current.get("definition_hash")
    if not current_hash and current.get("definition"):
        current_hash = definition_sha256(str(current["definition"]))
    if not current_hash or str(current_hash) != snapshot.definition_sha256:
        raise DbViewTamperedError(
            f"DB_VIEW_TAMPERED: {view_fqn} definition hash changed"
        )
    return True


# ---------------------------------------------------------------------------
# Parameterized SQL compiler
# ---------------------------------------------------------------------------


class CompiledDbQuery(tuple):  # type: ignore[type-arg]
    """A ``(sql, params)`` tuple also exposing attribute/dict-style access."""

    def __new__(cls, sql: str, params: Sequence[Any], view: str = "") -> "CompiledDbQuery":
        self = super().__new__(cls, (sql, list(params)))
        self.sql = sql
        self.params = list(params)
        self.view = view
        return self

    def __getitem__(self, key: Any) -> Any:  # type: ignore[override]
        if isinstance(key, str):
            if key in ("sql", "query", "text"):
                return self.sql
            if key in ("params", "binds", "parameters"):
                return self.params
            if key == "view":
                return self.view
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def keys(self):  # type: ignore[no-untyped-def]
        return ["sql", "params", "view"]


def _resolve_bind_value(
    value: Any,
    *,
    selector_resolver: Any,
    observation: Mapping[str, Any] | None,
    env: Mapping[str, Any] | None,
) -> Any:
    if isinstance(value, str) and value.startswith("$"):
        if isinstance(selector_resolver, Mapping):
            if value in selector_resolver:
                return selector_resolver[value]
            stripped = value[1:]
            if stripped in selector_resolver:
                return selector_resolver[stripped]
        if callable(selector_resolver):
            for args in (
                (value,),
                (value, observation or {}),
                (value, observation or {}, env or {}),
            ):
                try:
                    resolved = selector_resolver(*args)
                    break
                except TypeError:
                    continue
            else:  # pragma: no cover - defensive
                raise DbViewAssertionError(f"selector_resolver rejected {value!r}")
            if isinstance(resolved, tuple) and len(resolved) == 2 and isinstance(resolved[0], bool):
                found, actual = resolved
                if not found:
                    raise DbViewAssertionError(f"unresolved selector {value!r}")
                return actual
            if resolved is None:
                raise DbViewAssertionError(f"unresolved selector {value!r}")
            return resolved
        obs: Mapping[str, Any] = observation or {}
        if isinstance(selector_resolver, Mapping):
            obs = selector_resolver
        found, actual = resolve_selector(value, obs, env=env)
        if not found:
            raise DbViewAssertionError(f"unresolved selector {value!r}")
        return actual
    if isinstance(value, list):
        return [
            _resolve_bind_value(
                item, selector_resolver=selector_resolver, observation=observation, env=env
            )
            for item in value
        ]
    if isinstance(value, Mapping):
        if set(value.keys()) == {"expr"}:
            raise DbViewAssertionError("expr operands cannot be compiled to SQL binds")
        return {
            key: _resolve_bind_value(
                sub, selector_resolver=selector_resolver, observation=observation, env=env
            )
            for key, sub in value.items()
        }
    return value


def _allowed_columns_for(
    allowed_columns: Any, view_fqn: str
) -> tuple[str, ...]:
    if allowed_columns is None:
        raise DbViewAssertionError(
            "allowed_columns is required to whitelist where/order_by columns"
        )
    if isinstance(allowed_columns, ViewSnapshot):
        return tuple(allowed_columns.columns)
    if isinstance(allowed_columns, Mapping):
        # Either {view_fqn: columns|snapshot} or a {column: type} mapping.
        if view_fqn in allowed_columns:
            return _allowed_columns_for(allowed_columns[view_fqn], view_fqn)
        keys = [str(k) for k in allowed_columns.keys()]
        if keys and all(_COLUMN_RE.match(k) for k in keys):
            return tuple(keys)
        raise DbViewAssertionError(
            f"no allowed_columns recorded for view {view_fqn}"
        )
    if isinstance(allowed_columns, (list, tuple, set, frozenset)):
        return tuple(str(c) for c in allowed_columns)
    raise DbViewAssertionError("allowed_columns must be a sequence of column names")


_COMPARISON_OPS = {
    "eq": "=",
    "neq": "<>",
    "lt": "<",
    "lte": "<=",
    "gt": ">",
    "gte": ">=",
}


def _compile_matcher(
    column: str,
    matcher: Any,
    params: list[Any],
    *,
    selector_resolver: Any,
    observation: Mapping[str, Any] | None,
    env: Mapping[str, Any] | None,
) -> str:
    quoted = '"' + column + '"'

    def bind(raw: Any) -> str:
        resolved = _resolve_bind_value(
            raw, selector_resolver=selector_resolver, observation=observation, env=env
        )
        params.append(resolved)
        return f"${len(params)}"

    def compile_node(node: Any) -> str:
        if not isinstance(node, Mapping) or not node:
            raise DbViewAssertionError(f"matcher for column {column!r} must be a non-empty object")
        fragments: list[str] = []
        for op, spec in node.items():
            if op == "all":
                subs = spec if isinstance(spec, (list, tuple)) else [spec]
                joined = " AND ".join(f"({compile_node(sub)})" for sub in subs)
                fragments.append(f"({joined})" if joined else "(TRUE)")
            elif op == "any":
                subs = spec if isinstance(spec, (list, tuple)) else [spec]
                joined = " OR ".join(f"({compile_node(sub)})" for sub in subs)
                fragments.append(f"({joined})" if joined else "(FALSE)")
            elif op == "not":
                fragments.append(f"(NOT ({compile_node(spec)}))")
            elif op in _COMPARISON_OPS:
                resolved = _resolve_bind_value(
                    spec,
                    selector_resolver=selector_resolver,
                    observation=observation,
                    env=env,
                )
                if resolved is None:
                    fragments.append(
                        f"{quoted} IS NULL" if op == "eq" else f"{quoted} IS NOT NULL"
                    )
                else:
                    params.append(resolved)
                    fragments.append(f"{quoted} {_COMPARISON_OPS[op]} ${len(params)}")
            elif op in {"in", "not_in"}:
                resolved = _resolve_bind_value(
                    spec,
                    selector_resolver=selector_resolver,
                    observation=observation,
                    env=env,
                )
                if not isinstance(resolved, (list, tuple)):
                    raise DbViewAssertionError(f"{op} requires a list value for {column!r}")
                if not resolved:
                    fragments.append("(FALSE)" if op == "in" else "(TRUE)")
                else:
                    placeholders: list[str] = []
                    for item in resolved:
                        params.append(item)
                        placeholders.append(f"${len(params)}")
                    keyword = "IN" if op == "in" else "NOT IN"
                    fragments.append(f"{quoted} {keyword} ({', '.join(placeholders)})")
            elif op == "contains":
                resolved = _resolve_bind_value(
                    spec,
                    selector_resolver=selector_resolver,
                    observation=observation,
                    env=env,
                )
                text = "" if resolved is None else str(resolved)
                params.append(f"%{text}%")
                fragments.append(f"{quoted} LIKE ${len(params)}")
            elif op == "approx":
                if isinstance(spec, Mapping) and "value" in spec:
                    actual_spec = spec["value"]
                    tol = spec.get("tol", 1e-9)
                    resolved_tol = _resolve_bind_value(
                        tol,
                        selector_resolver=selector_resolver,
                        observation=observation,
                        env=env,
                    )
                    resolved_val = _resolve_bind_value(
                        actual_spec,
                        selector_resolver=selector_resolver,
                        observation=observation,
                        env=env,
                    )
                    params.append(resolved_val)
                    val_ph = f"${len(params)}"
                    params.append(resolved_tol)
                    tol_ph = f"${len(params)}"
                    fragments.append(f"ABS({quoted} - {val_ph}) <= {tol_ph}")
                else:
                    fragments.append(f"{quoted} = {bind(spec)}")
            else:
                raise DbViewAssertionError(
                    f"matcher {op!r} for column {column!r} cannot compile to a SQL bind"
                )
        return " AND ".join(fragments) if fragments else "(TRUE)"

    return compile_node(matcher)


def compile_db_view_query(
    assertion: Mapping[str, Any],
    allowed_columns: Any = None,
    *,
    selector_resolver: Any = None,
    observation: Mapping[str, Any] | None = None,
    env: Mapping[str, Any] | None = None,
    snapshots: Any = None,
) -> CompiledDbQuery:
    """Compile one DB view assertion to ``(sql, params)`` with ``$n`` binds.

    Validates the assertion against ``db-view-assertion.schema.json`` and
    the ``oracle_views.<view>`` name pattern, whitelists every ``where`` and
    ``order_by`` column against ``allowed_columns`` (fail closed), and places
    every value in the params list -- values never appear in the SQL text.
    """

    if not isinstance(assertion, Mapping):
        raise DbViewAssertionError("DB view assertion must be an object")
    validation = validate_schema("db-view-assertion", dict(assertion))
    if not validation["valid"]:
        first = validation["errors"][0]["message"] if validation["errors"] else "invalid"
        raise DbViewAssertionError(f"DB view assertion failed schema validation: {first}")

    view_fqn = str(assertion.get("view") or "")
    if not _VIEW_FQN_RE.match(view_fqn):
        raise DbViewAssertionError(f"invalid oracle view name {view_fqn!r}")

    allowed_source: Any = allowed_columns
    if allowed_source is None and snapshots is not None:
        allowed_source = snapshots
    allowed = _allowed_columns_for(allowed_source, view_fqn)
    allowed_set = set(allowed)

    params: list[Any] = []
    where_fragments: list[str] = []
    where_clause = assertion.get("where") or {}

    # Whitelist every column up front (where + order_by) before resolving
    # any bind value, so unknown columns always fail closed first.
    if isinstance(where_clause, Mapping):
        for column in where_clause.keys():
            col = str(column)
            if not _COLUMN_RE.match(col) or col not in allowed_set:
                raise InvalidDbColumnError(
                    f"column {col!r} is not in allowed_columns for {view_fqn}"
                )
    for entry in assertion.get("order_by") or []:
        match = _ORDER_BY_RE.match(str(entry))
        if not match:
            raise DbViewAssertionError(f"invalid order_by entry {entry!r}")
        if match.group(1) not in allowed_set:
            raise InvalidDbColumnError(
                f"order_by column {match.group(1)!r} is not in allowed_columns for {view_fqn}"
            )

    if isinstance(where_clause, Mapping):
        for column in sorted(where_clause.keys()):
            col = str(column)
            where_fragments.append(
                _compile_matcher(
                    col,
                    where_clause[column],
                    params,
                    selector_resolver=selector_resolver,
                    observation=observation,
                    env=env,
                )
            )

    order_fragments: list[str] = []
    for entry in assertion.get("order_by") or []:
        match = _ORDER_BY_RE.match(str(entry))
        if not match:
            raise DbViewAssertionError(f"invalid order_by entry {entry!r}")
        col = match.group(1)
        if col not in allowed_set:
            raise InvalidDbColumnError(
                f"order_by column {col!r} is not in allowed_columns for {view_fqn}"
            )
        direction = (match.group(2) or "ASC").upper()
        order_fragments.append(f'"{col}" {direction}')

    schema, view = view_fqn.split(".", 1)
    sql = f'SELECT * FROM "{schema}"."{view}"'
    if where_fragments:
        sql += " WHERE " + " AND ".join(f"({frag})" for frag in where_fragments)
    if order_fragments:
        sql += " ORDER BY " + ", ".join(order_fragments)
    return CompiledDbQuery(sql, params, view_fqn)


# ---------------------------------------------------------------------------
# Backend protocol
# ---------------------------------------------------------------------------


class PostgresBackend(Protocol):
    """Minimal surface the assertion evaluator needs from any backend."""

    def list_views(self) -> list[Mapping[str, Any]]: ...

    def get_view(self, view_fqn: str) -> Mapping[str, Any] | None: ...

    def get_role(self, role: str) -> Mapping[str, Any] | None: ...

    def execute_query(
        self, sql: str, params: Sequence[Any] | None = None, *, role: str = "oracle_ro"
    ) -> list[dict[str, Any]]: ...


# ---------------------------------------------------------------------------
# Faithful offline SQLite-backed backend
# ---------------------------------------------------------------------------


def _sqlite_table_name(view_fqn: str) -> str:
    return "_view_" + re.sub(r"[^A-Za-z0-9_]", "_", view_fqn)


def _sqlite_quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


class InMemoryRoleSeparatedPostgres:
    """SQLite-backed stand-in enforcing Postgres role separation offline.

    View rows live in real SQLite tables; OID / owner / definition hash and
    role superuser flags are tracked synthetically so tamper detection and
    the ``PermissionError`` enforcement for ``sut_app`` DDL behave exactly
    as in production. Instances are safe for deterministic offline tests.
    """

    def __init__(
        self,
        credentials: Any = None,
        views: Mapping[str, Any] | None = None,
        *,
        tables: Mapping[str, Any] | None = None,
    ) -> None:
        self.credentials: RoleSeparatedCredentials = _coerce_credentials(credentials)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._next_oid = 16384
        with self._lock:
            self._conn.execute(
                "CREATE TABLE _oracle_roles (rolname TEXT PRIMARY KEY, rolsuper INTEGER NOT NULL)"
            )
            self._conn.execute(
                "CREATE TABLE _oracle_views ("
                "view_fqn TEXT PRIMARY KEY, oid INTEGER NOT NULL, owner TEXT NOT NULL,"
                " definition TEXT NOT NULL, definition_sha256 TEXT NOT NULL,"
                " columns_json TEXT NOT NULL, relkind TEXT NOT NULL)"
            )
            for role, superuser in (
                ("oracle_admin", 1),
                ("sut_app", 0),
                ("oracle_ro", 0),
            ):
                self._conn.execute(
                    "INSERT INTO _oracle_roles (rolname, rolsuper) VALUES (?, ?)",
                    (role, superuser),
                )
            self._conn.commit()
        combined: dict[str, Any] = {}
        if views:
            combined.update(dict(views))
        if tables:
            combined.update(dict(tables))
        for fqn, spec in combined.items():
            self._install_view(fqn, spec)

    # -- view registration (admin only) -------------------------------------
    def _next_oid_value(self) -> int:
        oid = self._next_oid
        self._next_oid += 1
        return oid

    def _install_view(self, view_fqn: str, spec: Any) -> dict[str, Any]:
        fqn = _normalize_view_fqn(view_fqn)
        definition = ""
        columns: list[str] = []
        rows: list[Mapping[str, Any]] = []
        if isinstance(spec, str):
            definition = spec
        elif isinstance(spec, Mapping):
            definition = str(
                spec.get("definition") or spec.get("sql") or spec.get("query") or ""
            )
            cols = spec.get("columns") or []
            columns = [str(c) for c in cols] if isinstance(cols, (list, tuple)) else []
            raw_rows = spec.get("rows") or spec.get("data") or []
            rows = [dict(r) for r in raw_rows if isinstance(r, Mapping)]
        elif isinstance(spec, (list, tuple)):
            rows = [dict(r) for r in spec if isinstance(r, Mapping)]
        if not definition:
            definition = f"SELECT * FROM {fqn}"
        if not columns:
            columns = []
            for row in rows:
                for key in row.keys():
                    if str(key) not in columns:
                        columns.append(str(key))
        if not columns:
            columns = ["id"]
        definition = _strip_create_view_prefix(definition)
        view_hash = definition_sha256(definition)
        table = _sqlite_table_name(fqn)
        with self._lock:
            existing = self._conn.execute(
                "SELECT oid FROM _oracle_views WHERE view_fqn = ?", (fqn,)
            ).fetchone()
            oid = int(existing["oid"]) if existing else self._next_oid_value()
            self._conn.execute(f"DROP TABLE IF EXISTS {_sqlite_quote_ident(table)}")
            column_sql = ", ".join(
                f"{_sqlite_quote_ident(col)}" for col in columns
            )
            self._conn.execute(
                f"CREATE TABLE {_sqlite_quote_ident(table)} ({column_sql})"
            )
            for row in rows:
                present = [c for c in columns if c in row]
                if present:
                    placeholders = ", ".join("?" for _ in present)
                    col_list = ", ".join(_sqlite_quote_ident(c) for c in present)
                    self._conn.execute(
                        f"INSERT INTO {_sqlite_quote_ident(table)} ({col_list}) "
                        f"VALUES ({placeholders})",
                        [row[c] for c in present],
                    )
            self._conn.execute(
                "INSERT OR REPLACE INTO _oracle_views "
                "(view_fqn, oid, owner, definition, definition_sha256, columns_json, relkind) "
                "VALUES (?, ?, 'oracle_admin', ?, ?, ?, 'v')",
                (fqn, oid, definition, view_hash, json.dumps(columns)),
            )
            self._conn.commit()
        return self.get_view(fqn) or {}

    def create_view(
        self,
        view_fqn: str,
        definition: str = "",
        *,
        columns: Sequence[str] | None = None,
        rows: Sequence[Mapping[str, Any]] | None = None,
        role: str = "oracle_admin",
        spec: Any = None,
    ) -> dict[str, Any]:
        """Create/replace a view; only ``oracle_admin`` may do so."""

        if role != "oracle_admin":
            raise PermissionError(
                f"permission denied: role {role!r} cannot CREATE VIEW in oracle_views"
            )
        payload: Any = spec
        if payload is None:
            payload = {
                "definition": definition,
                "columns": list(columns or []),
                "rows": [dict(r) for r in (rows or [])],
            }
        return self._install_view(view_fqn, payload)

    # ``CREATE OR REPLACE VIEW``-style helper used by tamper tests.
    def replace_view(
        self, view_fqn: str, definition: str, *, role: str = "oracle_admin"
    ) -> dict[str, Any]:
        if role != "oracle_admin":
            raise PermissionError(
                f"permission denied: role {role!r} cannot ALTER VIEW in oracle_views"
            )
        current = self.get_view(view_fqn)
        columns = list(current["columns"]) if current else []
        rows = self._view_rows(view_fqn)
        return self._install_view(
            view_fqn, {"definition": definition, "columns": columns, "rows": rows}
        )

    def tamper_view(self, view_fqn: str, definition: str) -> dict[str, Any]:
        """Test helper: rewrite a definition while keeping its OID."""
        return self.replace_view(view_fqn, definition, role="oracle_admin")

    def drop_view(self, view_fqn: str, *, role: str = "oracle_admin") -> bool:
        if role != "oracle_admin":
            raise PermissionError(
                f"permission denied: role {role!r} cannot DROP VIEW in oracle_views"
            )
        fqn = _normalize_view_fqn(view_fqn)
        table = _sqlite_table_name(fqn)
        with self._lock:
            self._conn.execute(
                "DELETE FROM _oracle_views WHERE view_fqn = ?", (fqn,)
            )
            self._conn.execute(
                f"DROP TABLE IF EXISTS {_sqlite_quote_ident(table)}"
            )
            self._conn.commit()
        return True

    def insert_row(
        self, view_fqn: str, row: Mapping[str, Any], *, role: str = "oracle_admin"
    ) -> None:
        if role == "oracle_ro":
            raise PermissionError("permission denied: oracle_ro is read-only")
        fqn = _normalize_view_fqn(view_fqn)
        info = self.get_view(fqn)
        if info is None:
            raise KeyError(f"unknown view {fqn}")
        columns = [c for c in info["columns"] if c in row]
        if not columns:
            return
        table = _sqlite_table_name(fqn)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO {_sqlite_quote_ident(table)} "
                f"({', '.join(_sqlite_quote_ident(c) for c in columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})",
                [row[c] for c in columns],
            )
            self._conn.commit()

    # Alias matching common test vocabulary.
    add_row = insert_row
    seed_row = insert_row

    def _view_rows(self, view_fqn: str) -> list[dict[str, Any]]:
        table = _sqlite_table_name(_normalize_view_fqn(view_fqn))
        with self._lock:
            try:
                cursor = self._conn.execute(
                    f"SELECT * FROM {_sqlite_quote_ident(table)}"
                )
            except sqlite3.Error:
                return []
            return [dict(row) for row in cursor.fetchall()]

    # -- catalog accessors ----------------------------------------------------
    def list_views(self) -> list[dict[str, Any]]:
        with self._lock:
            cursor = self._conn.execute(
                "SELECT view_fqn, oid, owner, definition, definition_sha256,"
                " columns_json, relkind FROM _oracle_views ORDER BY view_fqn"
            )
            result: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                result.append(
                    {
                        "view_fqn": row["view_fqn"],
                        "oid": int(row["oid"]),
                        "owner": row["owner"],
                        "definition": row["definition"],
                        "definition_sha256": row["definition_sha256"],
                        "columns": list(json.loads(row["columns_json"])),
                        "relkind": row["relkind"],
                    }
                )
            return result

    def get_view(self, view_fqn: str) -> dict[str, Any] | None:
        fqn = _normalize_view_fqn(view_fqn) if "." not in str(view_fqn) else str(view_fqn)
        with self._lock:
            row = self._conn.execute(
                "SELECT view_fqn, oid, owner, definition, definition_sha256,"
                " columns_json, relkind FROM _oracle_views WHERE view_fqn = ?",
                (fqn,),
            ).fetchone()
        if row is None:
            return None
        return {
            "view_fqn": row["view_fqn"],
            "oid": int(row["oid"]),
            "owner": row["owner"],
            "definition": row["definition"],
            "definition_sha256": row["definition_sha256"],
            "columns": list(json.loads(row["columns_json"])),
            "relkind": row["relkind"],
        }

    def get_role(self, role: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT rolname, rolsuper FROM _oracle_roles WHERE rolname = ?",
                (role,),
            ).fetchone()
        if row is None:
            return None
        return {"rolname": row["rolname"], "rolsuper": bool(row["rolsuper"])}

    @property
    def roles(self) -> dict[str, dict[str, Any]]:  # pragma: no cover - convenience
        result: dict[str, dict[str, Any]] = {}
        for role in ("oracle_admin", "sut_app", "oracle_ro"):
            info = self.get_role(role)
            if info:
                result[role] = info
        return result

    def set_role_superuser(self, role: str, superuser: bool) -> None:
        """Test helper simulating a tampered catalog role flag."""
        with self._lock:
            self._conn.execute(
                "UPDATE _oracle_roles SET rolsuper = ? WHERE rolname = ?",
                (1 if superuser else 0, role),
            )
            self._conn.commit()

    # -- statement / query execution -------------------------------------------
    def execute_statement(self, sql: str, *, role: str = "oracle_admin") -> Any:
        """Execute DDL with role enforcement identical to production."""

        statement = str(sql).strip()
        ddl = _SQL_DDL_IN_ORACLE_VIEWS_RE.search(statement)
        if ddl and role != "oracle_admin":
            raise PermissionError(
                f"permission denied for view DDL in oracle_views for role {role!r}: "
                f"{ddl.group(1).upper()}"
            )
        if ddl:
            verb = re.sub(r"\s+", " ", ddl.group(1).upper())
            name_match = re.search(
                r"(?:\"?oracle_views\"?\s*\.\s*)\"?([A-Za-z_][A-Za-z0-9_]*)\"?",
                statement,
            )
            if not name_match:
                raise ValueError(f"cannot parse view name from statement: {statement!r}")
            fqn = f"oracle_views.{name_match.group(1)}"
            if verb.startswith("DROP"):
                self.drop_view(fqn, role="oracle_admin")
                return None
            as_match = re.search(r"\bAS\b(.*)$", statement, re.IGNORECASE | re.DOTALL)
            definition = as_match.group(1) if as_match else statement
            if verb.startswith("ALTER"):
                return self.replace_view(fqn, definition.strip(), role="oracle_admin")
            current = self.get_view(fqn)
            columns = list(current["columns"]) if current else []
            rows = self._view_rows(fqn) if current else []
            return self._install_view(
                fqn, {"definition": definition, "columns": columns, "rows": rows}
            )
        if role == "oracle_ro" and re.match(
            r"\s*(INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)\b", statement, re.IGNORECASE
        ):
            raise PermissionError("permission denied: oracle_ro is read-only")
        return self.execute_query(statement, role=role if role != "sut_app" else "oracle_admin") \
            if statement.upper().startswith("SELECT") else None

    # Generic alias some callers use.
    def execute(self, sql: str, params: Sequence[Any] | None = None, *, role: str = "oracle_admin") -> Any:
        if _SQL_DDL_IN_ORACLE_VIEWS_RE.search(str(sql)):
            return self.execute_statement(sql, role=role)
        return self.execute_query(sql, params, role=role)

    def execute_query(
        self,
        sql: str,
        params: Sequence[Any] | None = None,
        *,
        role: str = "oracle_ro",
    ) -> list[dict[str, Any]]:
        """Run a compiled ``$n``-bind SELECT as ``role`` against SQLite."""

        if role == "sut_app" and "oracle_views" in str(sql):
            raise PermissionError(
                "permission denied: sut_app has no privileges on oracle_views"
            )
        if role not in {"oracle_admin", "oracle_ro", "sut_app"}:
            raise PermissionError(f"permission denied: unknown role {role!r}")

        translated = str(sql)
        # FROM "oracle_views"."v_x" / oracle_views.v_x -> sqlite table.
        def _replace_from(match: re.Match[str]) -> str:
            fqn = f"oracle_views.{match.group(1)}"
            return f'FROM {_sqlite_quote_ident(_sqlite_table_name(fqn))}'

        translated = re.sub(
            r'FROM\s+"oracle_views"\."([A-Za-z_][A-Za-z0-9_]*)"',
            _replace_from,
            translated,
            flags=re.IGNORECASE,
        )
        translated = re.sub(
            r"FROM\s+oracle_views\.([A-Za-z_][A-Za-z0-9_]*)",
            _replace_from,
            translated,
            flags=re.IGNORECASE,
        )

        ordered_params: list[Any] = list(params or [])

        def _bind_repl(match: re.Match[str]) -> str:
            idx = int(match.group(1)) - 1
            bind_values.append(ordered_params[idx])
            return "?"

        bind_values: list[Any] = []
        translated = re.sub(r"\$([0-9]+)", _bind_repl, translated)
        with self._lock:
            cursor = self._conn.execute(translated, bind_values)
            return [dict(row) for row in cursor.fetchall()]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ---------------------------------------------------------------------------
# Production docker exec + psql backend
# ---------------------------------------------------------------------------


def _psql_quote_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_psql_quote_literal(item) for item in value)
        return f"ARRAY[{inner}]"
    return _sql_literal(str(value))


def _psql_bind_argument(value: Any) -> str:
    """Quote one value for psql's ``\\bind`` metacommand (never SQL text)."""

    if value is None:
        raw = ""
    elif isinstance(value, bool):
        raw = "true" if value else "false"
    elif isinstance(value, (int, float)):
        raw = repr(value)
    elif isinstance(value, (list, tuple)):
        # Postgres array input syntax; still sent as a protocol parameter.
        items = []
        for item in value:
            if item is None:
                items.append("NULL")
            else:
                escaped = str(item).replace("\\", "\\\\").replace('"', '\\"')
                items.append(f'"{escaped}"')
        raw = "{" + ",".join(items) + "}"
    else:
        raw = str(value)
    encoded: list[str] = []
    for ch in raw:
        if ch == "\\":
            encoded.append("\\\\")
        elif ch == "'":
            encoded.append("''")
        elif ch == "\n":
            encoded.append("\\n")
        elif ch == "\r":
            encoded.append("\\r")
        elif ch == "\t":
            encoded.append("\\t")
        elif ch == "\b":
            encoded.append("\\b")
        elif ch == "\f":
            encoded.append("\\f")
        elif ch == ":":
            encoded.append("\\:")
        elif ch == "`":
            encoded.append("\\`")
        elif ord(ch) < 32 or ord(ch) == 127:
            encoded.append(f"\\{ord(ch):03o}")
        else:
            encoded.append(ch)
    return "'" + "".join(encoded) + "'"


class DockerPsqlBackend:
    """Production backend running ``psql`` via ``docker exec`` per role.

    Each invocation scopes ``PGPASSWORD`` to exactly one role; the
    ``oracle_admin`` password is used only for catalog reads performed by
    the Grader itself and never reaches the SUT.
    """

    def __init__(
        self,
        container_name: str | None = None,
        credentials: Any = None,
        *,
        container: str | None = None,
        creds: Any = None,
        database: str = "postgres",
        user: str = "postgres",
        timeout: float = 30.0,
    ) -> None:
        if container_name is None:
            container_name = container
        if credentials is None and creds is not None:
            credentials = creds
        if not isinstance(container_name, str) or not container_name.strip() \
                or container_name.strip().startswith("-"):
            raise ValueError(f"invalid container_name: {container_name!r}")
        self.container_name = container_name.strip()
        self.container = self.container_name
        self.credentials = _coerce_credentials(credentials)
        self.database = database
        self.user = user
        self.timeout = timeout

    def build_psql_cmd(self, role: str) -> tuple[list[str], dict[str, str]]:
        password = self.credentials.password_for_role(role)
        cmd = [
            "docker", "exec", "-i",
            "-e", "PGPASSWORD",
            self.container_name,
            "psql", "-U", role, "-d", self.database,
            "-v", "ON_ERROR_STOP=1", "-At", "-F", "\t",
        ]
        return cmd, {"PGPASSWORD": password}

    def _run_psql(self, script: str, *, role: str) -> str:
        cmd, env = self.build_psql_cmd(role)
        full_env = dict(env)
        completed = subprocess.run(
            cmd,
            input=script,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env={**dict(os.environ), **full_env},
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"psql as {role} failed ({completed.returncode}): "
                f"{(completed.stderr or '').strip()[:400]}"
            )
        return completed.stdout or ""

    def list_views(self) -> list[dict[str, Any]]:
        script = (
            "SELECT c.oid, pg_get_userbyid(c.relowner), "
            "regexp_replace(pg_get_viewdef(c.oid), '\\s+', ' ', 'g'), "
            "(SELECT string_agg(a.attname, ',' ORDER BY a.attnum) "
            " FROM pg_attribute a WHERE a.attrelid = c.oid AND a.attnum > 0 "
            "AND NOT a.attisdropped) "
            "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'oracle_views' AND c.relkind = 'v' ORDER BY c.relname;\n"
        )
        # View names are recovered via a second catalog pass keyed by OID.
        names_script = (
            "SELECT c.oid, c.relname FROM pg_class c "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'oracle_views' AND c.relkind = 'v' ORDER BY c.relname;\n"
        )
        names: dict[int, str] = {}
        for line in self._run_psql(names_script, role="oracle_admin").splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                names[int(parts[0])] = parts[1]
        result: list[dict[str, Any]] = []
        for line in self._run_psql(script, role="oracle_admin").splitlines():
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            oid = int(parts[0])
            definition = parts[2]
            result.append(
                {
                    "view_fqn": f"oracle_views.{names.get(oid, '')}",
                    "oid": oid,
                    "owner": parts[1],
                    "definition": definition,
                    "definition_sha256": definition_sha256(definition),
                    "columns": [c for c in parts[3].split(",") if c],
                    "relkind": "v",
                }
            )
        return [entry for entry in result if entry["view_fqn"] != "oracle_views."]

    def get_view(self, view_fqn: str) -> dict[str, Any] | None:
        for entry in self.list_views():
            if entry["view_fqn"] == view_fqn:
                return entry
        return None

    def get_role(self, role: str) -> dict[str, Any] | None:
        script = (
            "SELECT rolname, rolsuper, rolcreatedb, rolcreaterole "
            f"FROM pg_roles WHERE rolname = {_sql_literal(role)};\n"
        )
        out = self._run_psql(script, role="oracle_admin").strip()
        if not out:
            return None
        parts = out.splitlines()[0].split("\t")
        if len(parts) < 2:
            return None
        return {
            "rolname": parts[0],
            "rolsuper": parts[1] in {"t", "true", "True", "1"},
            "rolcreatedb": len(parts) > 2 and parts[2] in {"t", "true", "True", "1"},
            "rolcreaterole": len(parts) > 3 and parts[3] in {"t", "true", "True", "1"},
        }

    def execute_query(
        self,
        sql: str,
        params: Sequence[Any] | None = None,
        *,
        role: str = "oracle_ro",
    ) -> list[dict[str, Any]]:
        values = list(params or [])
        view_match = re.search(
            r'FROM\s+"oracle_views"\."([A-Za-z_][A-Za-z0-9_]*)"', str(sql), re.IGNORECASE
        ) or re.search(r"FROM\s+oracle_views\.([A-Za-z_][A-Za-z0-9_]*)", str(sql), re.IGNORECASE)
        columns: list[str] = []
        if view_match:
            info = self.get_view(f"oracle_views.{view_match.group(1)}")
            if info:
                columns = list(info.get("columns") or [])
        # PostgreSQL 17 psql \bind sends true Parse/Bind/Execute protocol
        # parameters with ZERO SQL literal interpolation of values.
        query_sql = str(sql).strip()
        if values:
            bind_args = " ".join(_psql_bind_argument(v) for v in values)
            script = f"{query_sql}\n\\bind {bind_args} \\g\n"
        else:
            if query_sql.endswith(";"):
                script = f"{query_sql}\n"
            else:
                script = f"{query_sql};\n"
        out = self._run_psql(script, role=role)
        rows: list[dict[str, Any]] = []
        for line in out.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if columns and len(parts) == len(columns):
                rows.append({columns[i]: parts[i] for i in range(len(columns))})
            elif len(parts) == 1:
                rows.append({"value": parts[0]})
            else:
                rows.append({f"col_{i}": part for i, part in enumerate(parts)})
        return rows


# ---------------------------------------------------------------------------
# Assertion evaluation
# ---------------------------------------------------------------------------


def _execute_via_backend(
    backend: Any, sql: str, params: list[Any]
) -> list[dict[str, Any]]:
    method = getattr(backend, "execute_query", None)
    if callable(method):
        attempts = [
            lambda: method(sql, params, role="oracle_ro"),
            lambda: method(sql, params),
            lambda: method(sql),
        ]
        last_exc: Exception | None = None
        for attempt in attempts:
            try:
                result = attempt()
                return [dict(r) for r in result] if result else []
            except TypeError as exc:  # signature mismatch only
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
    execute = getattr(backend, "execute", None)
    if callable(execute):
        result = execute(sql, params, role="oracle_ro")
        return [dict(r) for r in result] if result else []
    raise DbViewAssertionError("backend does not expose execute_query(sql, params)")


def evaluate_db_view_assertions(
    backend: Any,
    snapshots: Mapping[str, ViewSnapshot] | ViewSnapshot,
    assertions: Sequence[Mapping[str, Any]],
    *,
    selector_resolver: Any = None,
    observation: Mapping[str, Any] | None = None,
    env: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify integrity first, then run each assertion as ``oracle_ro``.

    Returns ``{"passed": bool, "results": [...], "assertions": [...]}``
    where each per-assertion result carries ``view``, ``passed``,
    ``row_count``, ``failures`` and the compiled ``sql`` text (bind
    placeholders only, never interpolated values).
    """

    results: list[dict[str, Any]] = []
    all_passed = True
    for assertion in assertions:
        if not isinstance(assertion, Mapping):
            raise DbViewAssertionError("each DB view assertion must be an object")
        view_fqn = str(assertion.get("view") or "")
        # 1. Integrity is re-verified BEFORE every assertion query.
        verify_view_integrity(backend, snapshots, view_fqn)
        snapshot = _coerce_snapshot(snapshots, view_fqn)

        compiled = compile_db_view_query(
            assertion,
            snapshot.columns,
            selector_resolver=selector_resolver,
            observation=observation,
            env=env,
        )
        sql, params = compiled.sql, compiled.params
        rows = _execute_via_backend(backend, sql, params)

        failures: list[str] = []
        expected_count = assertion.get("expect_row_count")
        if expected_count is not None and len(rows) != int(expected_count):
            failures.append(
                f"expect_row_count {expected_count} != observed {len(rows)}"
            )

        expected_rows = assertion.get("expect_rows")
        if expected_rows is not None:
            expected_list = list(expected_rows)  # type: ignore[arg-type]
            if len(rows) != len(expected_list):
                failures.append(
                    f"expect_rows length {len(expected_list)} != observed {len(rows)}"
                )
            for index, expected_row in enumerate(expected_list):
                if index >= len(rows):
                    break
                if not isinstance(expected_row, Mapping):
                    failures.append(f"expect_rows[{index}] must be an object")
                    continue
                actual_row = rows[index]
                for column, matcher in expected_row.items():
                    if column not in actual_row:
                        failures.append(
                            f"row {index}: column {column!r} missing from view row"
                        )
                        continue
                    if not isinstance(matcher, Mapping):
                        failures.append(f"row {index}: matcher for {column!r} must be an object")
                        continue
                    ok, reason = evaluate_matcher(
                        actual_row[column], matcher, env=env, observation=observation
                    )
                    if not ok:
                        failures.append(f"row {index} column {column!r}: {reason}")

        passed = not failures
        all_passed = all_passed and passed
        results.append(
            {
                "view": view_fqn,
                "service": assertion.get("service"),
                "passed": passed,
                "row_count": len(rows),
                "failures": failures,
                "sql": sql,
                "rows": rows,
            }
        )

    return {"passed": all_passed, "results": results, "assertions": results}
