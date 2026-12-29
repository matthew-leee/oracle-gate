"""Verify-only pure-Python RFC 8032 Ed25519 public-key verification.

Intentionally contains ZERO private-key generation or signing logic so Job 1B
runtime modules can verify asymmetric Owner waivers with only a public key
(SPEC-V2.md §3, REQ-02, REQ-05).
"""

from __future__ import annotations

import base64
import hashlib
import re

# RFC 8032 §5.1 Edwards25519 domain parameters
_P: int = (1 << 255) - 19
_L: int = (1 << 252) + 27742317777372353535851937790883648493
_D: int = (-121665 * pow(121666, _P - 2, _P)) % _P
_SQRT_M1: int = pow(2, (_P - 1) // 4, _P)
_IDENTITY: tuple[int, int, int, int] = (0, 1, 1, 0)

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX128_RE = re.compile(r"^[0-9a-fA-F]{128}$")


def _point_add(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * _D * t1 * t2) % _P
    dd = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (dd - c) % _P
    g = (dd + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _scalar_mul(scalar: int, point: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    result = _IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def _point_equal(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return ((x1 * z2 - x2 * z1) % _P == 0) and ((y1 * z2 - y2 * z1) % _P == 0)


def _point_decompress(encoded: bytes) -> tuple[int, int, int, int] | None:
    if len(encoded) != 32:
        return None
    y_raw = int.from_bytes(encoded, "little")
    sign = (y_raw >> 255) & 1
    y = y_raw & ((1 << 255) - 1)
    if y >= _P:
        return None
    y2 = (y * y) % _P
    denom = (_D * y2 + 1) % _P
    x2 = ((y2 - 1) * pow(denom, _P - 2, _P)) % _P
    if x2 == 0:
        if sign == 1:
            return None
        return (0, y, 1, 0)
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _SQRT_M1) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return (x, y, 1, (x * y) % _P)


def _point_compress(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = point
    zinv = pow(z, _P - 2, _P)
    ax = (x * zinv) % _P
    ay = (y * zinv) % _P
    encoded = ay | ((ax & 1) << 255)
    return encoded.to_bytes(32, "little")


def _build_base_point() -> tuple[int, int, int, int]:
    by = (4 * pow(5, _P - 2, _P)) % _P
    encoded = by.to_bytes(32, "little")
    pt = _point_decompress(encoded)
    assert pt is not None
    return pt


_BASE_POINT: tuple[int, int, int, int] = _build_base_point()


def parse_ed25519_public_key(public_key: str | bytes) -> bytes | None:
    """Parse a 32-byte Ed25519 public key from raw bytes, hex, or ``ed25519:<hex|b64>``."""

    if isinstance(public_key, (bytes, bytearray)):
        raw = bytes(public_key)
        return raw if len(raw) == 32 else None
    if not isinstance(public_key, str):
        return None
    text = public_key.strip()
    if text.startswith("ed25519:"):
        text = text[len("ed25519:") :].strip()
    if _HEX64_RE.fullmatch(text):
        return bytes.fromhex(text)
    try:
        decoded = base64.b64decode(text, validate=True)
    except Exception:
        return None
    return decoded if len(decoded) == 32 else None


def parse_ed25519_signature(signature: str | bytes) -> bytes | None:
    """Parse a 64-byte Ed25519 signature from raw bytes or ``ed25519:<128-hex|b64>``."""

    if isinstance(signature, (bytes, bytearray)):
        raw = bytes(signature)
        return raw if len(raw) == 64 else None
    if not isinstance(signature, str):
        return None
    text = signature.strip()
    if not text.startswith("ed25519:"):
        return None
    body = text[len("ed25519:") :].strip()
    if _HEX128_RE.fullmatch(body):
        return bytes.fromhex(body)
    try:
        decoded = base64.b64decode(body, validate=True)
    except Exception:
        return None
    return decoded if len(decoded) == 64 else None


def ed25519_verify(public_key: str | bytes, message: bytes, signature: str | bytes) -> bool:
    """Verify an RFC 8032 Ed25519 signature strictly (rejects non-canonical R/S & small-order keys)."""

    pub_bytes = parse_ed25519_public_key(public_key)
    sig_bytes = parse_ed25519_signature(signature)
    if pub_bytes is None or sig_bytes is None:
        return False

    r_bytes = sig_bytes[:32]
    s_int = int.from_bytes(sig_bytes[32:], "little")
    if s_int >= _L:
        return False

    a_point = _point_decompress(pub_bytes)
    r_point = _point_decompress(r_bytes)
    if a_point is None or r_point is None:
        return False

    # Reject low-order public keys to prevent forgery/malleability across small subgroups.
    if _point_equal(_scalar_mul(8, a_point), _IDENTITY):
        return False

    k = int.from_bytes(hashlib.sha512(r_bytes + pub_bytes + message).digest(), "little") % _L
    lhs = _scalar_mul(s_int, _BASE_POINT)
    rhs = _point_add(r_point, _scalar_mul(k, a_point))
    return _point_equal(lhs, rhs)
