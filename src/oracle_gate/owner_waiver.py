"""Owner-side Ed25519 key generation and Job 1B waiver signing helper.

Strictly separated from Job 1B execution (``live_uat.py`` NEVER imports this
module and ONLY ever receives the Owner's public key for verification).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import re
from typing import Any, Sequence

from .ed25519_verify import _BASE_POINT, _L, _point_compress, _scalar_mul
from .v2_schemas import JOB1B_MODES
from .yaml_io import canonical_json

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _parse_private_seed(private_key: str | bytes) -> bytes:
    if isinstance(private_key, (bytes, bytearray)):
        raw = bytes(private_key)
        if len(raw) != 32:
            raise ValueError("Ed25519 private key seed must be exactly 32 bytes")
        return raw
    if not isinstance(private_key, str):
        raise ValueError("Ed25519 private key must be bytes or hex string")
    text = private_key.strip()
    if text.startswith("ed25519-priv:"):
        text = text[len("ed25519-priv:") :].strip()
    if not _HEX64_RE.fullmatch(text):
        raise ValueError("Ed25519 private key must be a 64-char hex seed")
    return bytes.fromhex(text)


def _clamp_scalar(seed_digest_prefix: bytes) -> int:
    buf = bytearray(seed_digest_prefix)
    buf[0] &= 248
    buf[31] &= 127
    buf[31] |= 64
    return int.from_bytes(buf, "little")


def ed25519_public_key_from_private(private_key: str | bytes) -> str:
    """Derive the canonical ``ed25519:<64-hex>`` public key from a 32-byte seed."""

    seed = _parse_private_seed(private_key)
    digest = hashlib.sha512(seed).digest()
    scalar = _clamp_scalar(digest[:32])
    pub_bytes = _point_compress(_scalar_mul(scalar, _BASE_POINT))
    return f"ed25519:{pub_bytes.hex()}"


def generate_owner_keypair() -> tuple[str, str]:
    """Generate a fresh Owner Ed25519 keypair: ``(private_key_str, public_key_str)``."""

    seed = os.urandom(32)
    priv = f"ed25519-priv:{seed.hex()}"
    pub = ed25519_public_key_from_private(seed)
    return priv, pub


def ed25519_sign(private_key: str | bytes, message: bytes) -> str:
    """Produce a deterministic RFC 8032 Ed25519 signature ``ed25519:<128-hex>``."""

    seed = _parse_private_seed(private_key)
    digest = hashlib.sha512(seed).digest()
    a = _clamp_scalar(digest[:32])
    prefix = digest[32:]
    pub_bytes = _point_compress(_scalar_mul(a, _BASE_POINT))

    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_bytes = _point_compress(_scalar_mul(r, _BASE_POINT))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub_bytes + message).digest(), "little") % _L
    s = (r + k * a) % _L
    sig_bytes = r_bytes + s.to_bytes(32, "little")
    return f"ed25519:{sig_bytes.hex()}"


def _is_real_sha40(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX40_RE.fullmatch(value)) and value != ("0" * 40)


def sign_owner_waiver(
    *,
    task_id: str,
    head_sha: str,
    tree_hash: str,
    waived_modes: Sequence[str],
    reason: str,
    owner_id: str,
    owner_private_key: str | bytes,
    nonce: str | None = None,
    expires_at_utc: str | None = None,
    ttl_seconds: int = 3600,
) -> dict[str, Any]:
    """Create an asymmetric Ed25519-signed Owner waiver for Job 1B skip/downgrade."""

    if not task_id or not str(task_id).strip():
        raise ValueError("task_id must be non-empty")
    if not _is_real_sha40(head_sha):
        raise ValueError("head_sha must be a real non-zero 40-hex commit SHA")
    if not _is_real_sha40(tree_hash):
        raise ValueError("tree_hash must be a real non-zero 40-hex tree SHA")
    modes = sorted({str(m) for m in waived_modes if str(m).strip()})
    if not modes or any(m not in JOB1B_MODES for m in modes):
        raise ValueError(f"waived_modes must be a non-empty subset of {JOB1B_MODES}")
    if not reason.strip() or not owner_id.strip():
        raise ValueError("reason and owner_id must be non-empty")

    waiver_nonce = (nonce or os.urandom(16).hex()).strip()
    if len(waiver_nonce) < 8:
        raise ValueError("nonce must be at least 8 characters")

    if expires_at_utc is None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        exp = (
            _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(seconds=ttl_seconds)
        ).replace(microsecond=0)
        expires_str = exp.isoformat().replace("+00:00", "Z")
    else:
        expires_str = str(expires_at_utc).strip()

    payload = {
        "schema_version": "2.0",
        "task_id": str(task_id),
        "head_sha": head_sha,
        "tree_hash": tree_hash,
        "waived_modes": modes,
        "reason": reason.strip(),
        "owner_id": owner_id.strip(),
        "nonce": waiver_nonce,
        "expires_at_utc": expires_str,
    }
    sig = ed25519_sign(owner_private_key, canonical_json(payload).encode("utf-8"))
    return {**payload, "owner_sig": sig}
