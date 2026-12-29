"""Typed Adversarial Trust Boundary (TrustedOperatorContext vs UntrustedManifestGuard).

Design principle:
- Untrusted manifests, wire payloads, and SUT outputs MUST NEVER supply trusted
  harness security config: Owner Ed25519 public keys, system UTC clocks, PR metadata,
  frame/camera capture binaries, physical hardware device paths, Q-LLM endpoints or
  binaries, OCI container runtime/images, or pre-baked ``ac_evidences``.
- Job 1B holds strictly ZERO Vault/Judge signing keys and NEVER exposes Owner
  signing primitives (``sign_owner_waiver`` / ``ed25519_sign`` remain isolated in
  ``oracle_gate.owner_waiver``).
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import pathlib
import re
from typing import Any, Mapping, Sequence

from ..ed25519_verify import ed25519_verify
from ..v2_schemas import FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES, JOB1B_MODES, RUNG_RANK
from ..yaml_io import canonical_json

VALID_CHANGE_TYPES: tuple[str, ...] = (
    "feature",
    "bugfix",
    "refactor",
    "docs_only",
    "bootstrap",
)

FORBIDDEN_MANIFEST_SECURITY_FIELDS: frozenset[str] = frozenset(
    {
        "owner_public_key",
        "owner_public_key_file",
        "now_utc",
        "frame_capture_command",
        "camera_capture_command",
        "hardware_device_paths",
        "hardware_devices",
        "qllm_command",
        "qllm_endpoint_url",
        "injection_classifier_command",
        "injection_classifier_endpoint",
        "xvfb_display",
        "container_runtime",
        "sut_image",
        "qllm_image",
        "host_key_file",
    }
)

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class LiveUATError(RuntimeError):
    """Typed failure for Job 1B trust boundaries, quotas, or protocol breaches."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def utc_now_iso() -> str:
    """Return authoritative host system UTC timestamp in ISO-8601 Z format."""

    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def is_real_sha40(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX40_RE.fullmatch(value)) and value != ("0" * 40)


def parse_iso_utc(value: Any) -> _dt.datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(_dt.timezone.utc)


def scan_forbidden_keys(env: Mapping[str, str]) -> list[str]:
    """Return any Vault, Judge, or Notary signing env vars present in ``env``."""

    found: list[str] = []
    for key in sorted(env):
        upper = key.upper()
        if any(upper.startswith(prefix) for prefix in FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES):
            found.append(key)
        elif upper in {"ORACLE_JUDGE_KEY", "ORACLE_VAULT_TOKEN", "VAULT_ADDR", "VAULT_TOKEN"}:
            if key not in found:
                found.append(key)
    return found


def assert_zero_judge_or_vault_keys(env: Mapping[str, str]) -> None:
    """Fail closed if ANY Vault/Judge signing key exists in Job 1B environment."""

    leaked = scan_forbidden_keys(env)
    if leaked:
        raise LiveUATError(
            "FORBIDDEN_SECRET_IN_JOB1B",
            f"Job 1B MUST hold 0 Vault/Judge keys; detected forbidden env vars: {', '.join(leaked)}",
        )


def verify_owner_waiver(
    waiver: Mapping[str, Any] | None,
    *,
    task_id: str,
    head_sha: str,
    tree_hash: str,
    owner_public_key: str | bytes | None,
    required_modes: Sequence[str] = (),
    now_utc: str | None = None,
) -> tuple[bool, str]:
    """Verify an asymmetric Ed25519 Owner waiver using ONLY the pinned Owner public key."""

    if not isinstance(waiver, Mapping):
        return False, "JOB1B_MANDATORY_SKIP_DENIED: missing signed Owner waiver"
    if owner_public_key is None:
        return False, "JOB1B_UNVERIFIED_WAIVER: missing Owner public verification key"
    if not is_real_sha40(head_sha) or not is_real_sha40(tree_hash):
        return False, "JOB1B_WAIVER_INVALID_COMMIT_BINDING: real non-zero 40-hex head_sha and tree_hash required"
    sig = waiver.get("owner_sig")
    if not isinstance(sig, str) or not sig.startswith("ed25519:"):
        return False, "JOB1B_UNVERIFIED_WAIVER: owner_sig must be an asymmetric ed25519 signature"
    if waiver.get("task_id") != task_id:
        return False, "JOB1B_WAIVER_TASK_MISMATCH"
    if not is_real_sha40(waiver.get("head_sha")) or waiver.get("head_sha") != head_sha:
        return False, "JOB1B_WAIVER_HEAD_SHA_MISMATCH"
    if not is_real_sha40(waiver.get("tree_hash")) or waiver.get("tree_hash") != tree_hash:
        return False, "JOB1B_WAIVER_TREE_HASH_MISMATCH"
    reason = str(waiver.get("reason") or "").strip()
    owner_id = str(waiver.get("owner_id") or "").strip()
    if not reason or not owner_id:
        return False, "JOB1B_WAIVER_INCOMPLETE"
    nonce = waiver.get("nonce")
    if not isinstance(nonce, str) or len(nonce.strip()) < 8:
        return False, "JOB1B_WAIVER_MISSING_OR_WEAK_NONCE"
    exp_dt = parse_iso_utc(waiver.get("expires_at_utc"))
    if exp_dt is None:
        return False, "JOB1B_WAIVER_MISSING_OR_INVALID_EXPIRY"
    ref_now = parse_iso_utc(now_utc) if now_utc is not None else _dt.datetime.now(_dt.timezone.utc)
    if ref_now is None:
        return False, "JOB1B_WAIVER_INVALID_NOW_UTC"
    if exp_dt <= ref_now:
        return False, "JOB1B_WAIVER_EXPIRED"

    waived_modes = waiver.get("waived_modes")
    if not isinstance(waived_modes, list) or not waived_modes:
        return False, "JOB1B_WAIVER_INVALID_MODES"
    if any(m not in JOB1B_MODES for m in waived_modes):
        return False, "JOB1B_WAIVER_INVALID_MODES"
    if required_modes and not set(required_modes).issubset(set(waived_modes)):
        return False, "JOB1B_WAIVER_MODE_NOT_COVERED"

    unsigned = {k: v for k, v in waiver.items() if k != "owner_sig"}
    message = canonical_json(unsigned).encode("utf-8")
    if not ed25519_verify(owner_public_key, message, sig):
        return False, "JOB1B_WAIVER_SIGNATURE_INVALID"
    return True, "VERIFIED_OWNER_WAIVER"


def verify_authenticated_pr_metadata(
    pr_metadata: Mapping[str, Any],
    *,
    manifest_spec: Mapping[str, Any] | None = None,
    signature: str | None = None,
    public_key: str | bytes | None = None,
) -> dict[str, Any]:
    """Validate authoritative PR metadata pinned strictly outside the Job 1B manifest."""

    if not isinstance(pr_metadata, Mapping):
        raise LiveUATError("PR_METADATA_INVALID", "PR metadata must be a mapping")
    if signature is not None:
        if public_key is None:
            raise LiveUATError(
                "PR_METADATA_KEY_MISSING",
                "PR metadata signature provided without pinned public key",
            )
        unsigned = {k: v for k, v in pr_metadata.items() if k != "signature"}
        msg = canonical_json(unsigned).encode("utf-8")
        if not ed25519_verify(public_key, msg, signature):
            raise LiveUATError(
                "PR_METADATA_SIGNATURE_INVALID",
                "authenticated PR metadata Ed25519 signature verification failed",
            )

    change_type = pr_metadata.get("change_type")
    if not isinstance(change_type, str) or change_type not in VALID_CHANGE_TYPES:
        raise LiveUATError(
            "INVALID_CHANGE_TYPE",
            f"PR metadata change_type {change_type!r} must be one of {VALID_CHANGE_TYPES}",
        )
    task_id = str(pr_metadata.get("task_id") or "").strip()
    head_sha = str(pr_metadata.get("head_sha") or "").strip()
    tree_hash = str(pr_metadata.get("tree_hash") or "").strip()
    if not task_id:
        raise LiveUATError("PR_METADATA_INVALID", "PR metadata missing task_id")
    if not is_real_sha40(head_sha) or not is_real_sha40(tree_hash):
        raise LiveUATError("PR_METADATA_INVALID", "PR metadata requires real non-zero 40-hex head_sha and tree_hash")

    raw_modes = pr_metadata.get("required_modes")
    if raw_modes is None:
        req_modes: list[str] = []
    elif isinstance(raw_modes, list) and all(isinstance(m, str) and m in JOB1B_MODES for m in raw_modes):
        req_modes = list(dict.fromkeys(raw_modes))
    else:
        raise LiveUATError("PR_METADATA_INVALID", "PR metadata required_modes must be a list of valid Job 1B modes")

    declared_rung = str(pr_metadata.get("declared_rung") or "mocked_local")
    if declared_rung not in RUNG_RANK:
        raise LiveUATError("PR_METADATA_INVALID", f"invalid PR metadata declared_rung {declared_rung!r}")

    if isinstance(manifest_spec, Mapping):
        m_ct = manifest_spec.get("change_type")
        if m_ct is not None and m_ct != change_type:
            raise LiveUATError(
                "PR_METADATA_MISMATCH",
                f"manifest change_type {m_ct!r} disagrees with authenticated PR metadata {change_type!r}",
            )
        for field_name, auth_val in (("task_id", task_id), ("head_sha", head_sha), ("tree_hash", tree_hash)):
            m_val = manifest_spec.get(field_name)
            if m_val is not None and str(m_val).strip() != auth_val:
                raise LiveUATError(
                    "PR_METADATA_MISMATCH",
                    f"manifest {field_name}={m_val!r} disagrees with authenticated PR metadata {auth_val!r}",
                )
        m_modes = manifest_spec.get("required_modes")
        if isinstance(m_modes, list) and not set(req_modes).issubset(set(m_modes)):
            raise LiveUATError(
                "PR_METADATA_MISMATCH",
                "manifest required_modes cannot drop modes required by authenticated PR metadata",
            )
        m_rung = manifest_spec.get("declared_rung")
        if isinstance(m_rung, str) and m_rung in RUNG_RANK and RUNG_RANK[m_rung] < RUNG_RANK[declared_rung]:
            raise LiveUATError(
                "PR_METADATA_MISMATCH",
                f"manifest declared_rung {m_rung!r} weakens authenticated PR metadata {declared_rung!r}",
            )

    return {
        "task_id": task_id,
        "change_type": change_type,
        "head_sha": head_sha,
        "tree_hash": tree_hash,
        "required_modes": req_modes,
        "declared_rung": declared_rung,
        "metadata_authenticated": bool(signature is not None),
    }


def parse_trusted_json_argv(raw: str | None, flag_name: str) -> tuple[str, ...] | None:
    """Parse an operator-pinned JSON argv list CLI flag (fails closed on invalid JSON)."""

    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LiveUATError("INVALID_CLI_ARGV_JSON", f"{flag_name} must be a JSON list of strings: {exc}") from exc
    if not isinstance(parsed, list) or not parsed or not all(isinstance(x, str) and x for x in parsed):
        raise LiveUATError("INVALID_CLI_ARGV_JSON", f"{flag_name} must be a non-empty JSON list of strings")
    return tuple(parsed)


@dataclasses.dataclass(frozen=True)
class TrustedOperatorContext:
    """Immutable security context constructed exclusively from operator-controlled inputs.

    Untrusted manifests can NEVER construct or override fields on this object.
    """

    pinned_owner_public_key: str | None = None
    host_evidence_key: str | None = None
    pr_metadata_sig: str | None = None
    xvfb_display: str | None = None
    frame_capture_command: tuple[str, ...] | None = None
    camera_capture_command: tuple[str, ...] | None = None
    hardware_devices: tuple[str, ...] = ()
    qllm_endpoint_url: str | None = None
    qllm_command: tuple[str, ...] | None = None
    injection_classifier_command: tuple[str, ...] | None = None
    injection_classifier_endpoint: str | None = None
    container_runtime: str | None = None
    sut_image: str | None = None
    qllm_image: str | None = None
    ambient_env: Mapping[str, str] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_cli(
        cls,
        *,
        owner_public_key: str | None = None,
        owner_public_key_file: str | None = None,
        pr_metadata_sig: str | None = None,
        host_key_file: str | None = None,
        xvfb_display: str | None = None,
        frame_capture_cmd_json: str | None = None,
        camera_capture_cmd_json: str | None = None,
        hardware_devices: Sequence[str] = (),
        qllm_endpoint_url: str | None = None,
        qllm_cmd_json: str | None = None,
        injection_classifier_cmd_json: str | None = None,
        injection_classifier_endpoint: str | None = None,
        container_runtime: str | None = None,
        sut_image: str | None = None,
        qllm_image: str | None = None,
        host_env: Mapping[str, str] | None = None,
    ) -> "TrustedOperatorContext":
        env_src = dict(os.environ if host_env is None else host_env)
        pinned_pub = owner_public_key
        if pinned_pub is None and owner_public_key_file:
            pinned_pub = pathlib.Path(owner_public_key_file).read_text(encoding="utf-8").strip()
        if pinned_pub is None and env_src.get("ORACLE_OWNER_PUBLIC_KEY"):
            pinned_pub = env_src["ORACLE_OWNER_PUBLIC_KEY"].strip()

        resolved_sig: str | None = None
        if pr_metadata_sig is not None:
            sig_cand = pathlib.Path(pr_metadata_sig)
            resolved_sig = (
                sig_cand.read_text(encoding="utf-8").strip()
                if sig_cand.is_file()
                else pr_metadata_sig.strip()
            )

        host_key: str | None = None
        if host_key_file:
            host_key = pathlib.Path(host_key_file).read_text(encoding="utf-8").strip()

        return cls(
            pinned_owner_public_key=pinned_pub,
            host_evidence_key=host_key,
            pr_metadata_sig=resolved_sig,
            xvfb_display=xvfb_display,
            frame_capture_command=parse_trusted_json_argv(frame_capture_cmd_json, "--frame-capture-command"),
            camera_capture_command=parse_trusted_json_argv(camera_capture_cmd_json, "--camera-capture-command"),
            hardware_devices=tuple(str(d) for d in hardware_devices),
            qllm_endpoint_url=qllm_endpoint_url,
            qllm_command=parse_trusted_json_argv(qllm_cmd_json, "--qllm-command"),
            injection_classifier_command=parse_trusted_json_argv(
                injection_classifier_cmd_json, "--injection-classifier-command"
            ),
            injection_classifier_endpoint=injection_classifier_endpoint,
            container_runtime=container_runtime,
            sut_image=sut_image,
            qllm_image=qllm_image,
            ambient_env=env_src,
        )


class UntrustedManifestGuard:
    """Ingress validator that blocks untrusted manifests from supplying trusted fields."""

    @staticmethod
    def assert_no_trusted_fields(
        payload: Mapping[str, Any],
        *,
        scope: str = "manifest",
        extra_forbidden: Sequence[str] = (),
    ) -> None:
        forbidden = FORBIDDEN_MANIFEST_SECURITY_FIELDS | frozenset(extra_forbidden)
        bad = sorted(k for k in forbidden if k in payload)
        if bad:
            raise LiveUATError(
                "UNTRUSTED_MANIFEST_SECURITY_FIELD",
                f"{scope} MUST NOT supply trusted harness security/capture fields: {', '.join(bad)}; "
                "pin them via CLI flags/files outside the manifest",
            )

    @staticmethod
    def assert_no_caller_evidence(payload: Mapping[str, Any]) -> None:
        if payload.get("ac_evidences"):
            raise LiveUATError(
                "CALLER_SUPPLIED_EVIDENCE_FORBIDDEN",
                "Job 1B refuses caller-supplied ac_evidences; execute declared modes instead",
            )
