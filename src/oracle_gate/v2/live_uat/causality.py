"""Real-pixel validation, harness frame capturers, SSRF checks & Job 1B rung measurement."""

from __future__ import annotations

import dataclasses
import ipaddress
import os
import pathlib
import re
import shutil
import struct
import subprocess
import urllib.parse
import zlib
from typing import Any, Callable, Mapping, Sequence

from ...yaml_io import sha256_bytes
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.rungs import probe_host_capabilities
from ..trust import LiveUATError, assert_zero_judge_or_vault_keys

REAL_HARDWARE_DEVICE_RE = re.compile(
    r"^/dev/(?:video\d+|ttyUSB\d+|ttyACM\d+|spidev\d+\.\d+|i2c-\d+|hidraw\d+|gpiochip\d+)$"
)


def _is_blocked_ip(host: str, *, allow_loopback: bool) -> bool:
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
        return True
    if ip.is_loopback:
        return not allow_loopback
    if ip.is_private and not allow_loopback:
        return True
    return False


def is_loopback_or_private_host(host: str) -> bool:
    """Return True if ``host`` refers to loopback, localhost, or a private/non-public IP."""

    norm = host.strip().lower().strip("[]").rstrip(".")
    if not norm or norm in {"localhost", "localhost.localdomain"} or norm.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(norm)
    except ValueError:
        return False
    return bool(ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_unspecified or ip.is_reserved)


def measure_network_endpoint_rung(
    urls: Sequence[str],
    *,
    allow_loopback: bool = False,
    custom_transport: bool = False,
) -> str:
    """Measure the honest ``verified_at`` rung for network/API/LLM calls."""

    if custom_transport or allow_loopback or not urls:
        return "mocked_local"
    for url in urls:
        parsed = urllib.parse.urlsplit(str(url))
        host = parsed.hostname or ""
        if is_loopback_or_private_host(host):
            return "mocked_local"
    return "live_sandbox"


def measure_interactive_rung(
    *,
    container_a_has_harness_capture: bool,
    has_real_xvfb_or_gpu_capture: bool = False,
    is_containerized_split: bool = False,
    use_gpu: bool = False,
    qllm_is_loopback_or_scripted: bool = False,
    capabilities: Mapping[str, Any] | None = None,
) -> str:
    """Measure the honest ``verified_at`` rung for interactive Q-LLM runs."""

    if (
        not container_a_has_harness_capture
        or not has_real_xvfb_or_gpu_capture
        or not is_containerized_split
        or qllm_is_loopback_or_scripted
    ):
        return "mocked_local"
    caps = dict(capabilities) if capabilities is not None else probe_host_capabilities()
    if use_gpu and caps.get("has_real_gpu") is True:
        return "real_gpu"
    return "cpu_software_gl"


def measure_hardware_bench_rung(
    *,
    has_independent_camera_capture: bool,
    hardware_device_paths: Sequence[str] = (),
) -> str:
    """Measure honest rung for Stage 4 hardware bench runs."""

    if not has_independent_camera_capture:
        return "mocked_local"
    candidate_devs: list[pathlib.Path] = [pathlib.Path(p) for p in hardware_device_paths if str(p).strip()]
    if not candidate_devs:
        dev_root = pathlib.Path("/dev")
        if dev_root.is_dir():
            for pattern in ("video*", "ttyUSB*", "ttyACM*", "spidev*", "i2c-*", "hidraw*", "gpiochip*"):
                candidate_devs.extend(sorted(dev_root.glob(pattern)))
    for dev in candidate_devs:
        try:
            canonical = os.path.realpath(str(dev))
            if not REAL_HARDWARE_DEVICE_RE.fullmatch(canonical):
                continue
            if pathlib.Path(canonical).is_char_device():
                return "live_sandbox"
        except OSError:
            continue
    return "mocked_local"


def measure_cli_uat_rung(
    steps: Sequence[Mapping[str, Any]],
    *,
    capabilities: Mapping[str, Any] | None = None,
) -> str:
    """Measure honest rung for ``scripted_live_cli``."""

    if not steps:
        return "mocked_local"
    caps = dict(capabilities) if capabilities is not None else probe_host_capabilities()
    if not (caps.get("is_containerized") or caps.get("has_gvisor")):
        return "mocked_local"
    for step in steps:
        argv = [str(a) for a in (step.get("argv") or ())]
        joined = " ".join(argv).lower()
        if any(tok in joined for tok in ("127.0.0.1", "localhost", "::1")):
            return "mocked_local"
        if len(argv) >= 2 and pathlib.Path(argv[0]).name.startswith("python") and "-c" in argv:
            return "mocked_local"
    return "live_sandbox"


def validate_real_pixel_image(
    raw_bytes: bytes, *, min_width: int = 16, min_height: int = 16
) -> dict[str, Any]:
    """Verify ``raw_bytes`` is a genuine encoded pixel image (PNG, P6 PPM, JPEG, or BMP)."""

    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) < 24:
        raise LiveUATError(
            "INVALID_FRAME_PIXEL_FORMAT",
            "captured frame is too small to be a real pixel image",
        )
    data = bytes(raw_bytes)

    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 33:
        chunk_len = struct.unpack(">I", data[8:12])[0]
        chunk_type = data[12:16]
        if chunk_type != b"IHDR" or chunk_len != 13 or len(data) < 33:
            raise LiveUATError("INVALID_FRAME_PIXEL_FORMAT", "malformed PNG IHDR header")
        ihdr_body = data[16:29]
        ihdr_crc = struct.unpack(">I", data[29:33])[0]
        if (zlib.crc32(chunk_type + ihdr_body) & 0xFFFFFFFF) != ihdr_crc:
            raise LiveUATError("INVALID_FRAME_PIXEL_FORMAT", "PNG IHDR CRC mismatch")
        width, height = struct.unpack(">II", ihdr_body[:8])
        if width < min_width or height < min_height:
            raise LiveUATError(
                "INVALID_FRAME_PIXEL_FORMAT",
                f"PNG dimensions {width}x{height} below minimum {min_width}x{min_height}",
            )
        if b"IDAT" not in data[33:] or b"IEND" not in data[33:]:
            raise LiveUATError("INVALID_FRAME_PIXEL_FORMAT", "PNG missing IDAT or IEND chunk")
        return {"format": "png", "width": width, "height": height, "bytes": len(data)}

    if data.startswith(b"P6"):
        m = re.match(rb"^P6[\s#][^\n]*?(?:\n#[^\n]*)*\s*(\d+)\s+(\d+)\s+(\d+)\s", data)
        if not m:
            m = re.match(rb"^P6\s+(\d+)\s+(\d+)\s+(\d+)\s", data)
        if not m:
            raise LiveUATError("INVALID_FRAME_PIXEL_FORMAT", "malformed P6 PPM header")
        width = int(m.group(1))
        height = int(m.group(2))
        maxval = int(m.group(3))
        if width < min_width or height < min_height or maxval <= 0 or maxval > 65535:
            raise LiveUATError(
                "INVALID_FRAME_PIXEL_FORMAT",
                f"invalid PPM header {width}x{height} maxval={maxval}",
            )
        bytes_per_sample = 1 if maxval < 256 else 2
        expected_pixels = width * height * 3 * bytes_per_sample
        actual_pixels = len(data) - m.end()
        if actual_pixels < expected_pixels:
            raise LiveUATError(
                "INVALID_FRAME_PIXEL_FORMAT",
                f"PPM pixel payload truncated ({actual_pixels} < {expected_pixels} bytes)",
            )
        return {"format": "ppm", "width": width, "height": height, "bytes": len(data)}

    if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9") and len(data) >= 64:
        return {"format": "jpeg", "width": None, "height": None, "bytes": len(data)}

    if data.startswith(b"BM") and len(data) >= 54:
        width = abs(struct.unpack("<i", data[18:22])[0])
        height = abs(struct.unpack("<i", data[22:26])[0])
        if width >= min_width and height >= min_height and len(data) >= 54 + width * height:
            return {"format": "bmp", "width": width, "height": height, "bytes": len(data)}

    raise LiveUATError(
        "INVALID_FRAME_PIXEL_FORMAT",
        "frame bytes are not a recognized real pixel image (PNG, binary P6 PPM, JPEG, or BMP)",
    )


def load_contained_frame_bytes(
    raw_path: str,
    base_dir: pathlib.Path | None,
    *,
    error_code: str,
    context: str = "frame_path",
) -> bytes:
    """Safely load raw frame bytes without following symlinks or escaping ``base_dir``.

    Checks symlink status on every path component BEFORE calling ``.resolve()``,
    rejects ``..`` traversal and paths outside ``base_dir`` when ``base_dir`` is set,
    and opens the final file with ``O_NOFOLLOW`` when available.
    """

    cleaned = str(raw_path).strip()
    if not cleaned:
        raise LiveUATError(error_code, f"{context} must be a non-empty file path")
    candidate = pathlib.Path(cleaned)
    base_resolved = base_dir.resolve() if base_dir is not None else None

    if base_dir is not None and not candidate.is_absolute():
        cur = base_dir
        for part in candidate.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise LiveUATError(
                    error_code,
                    f"{context} contains parent directory traversal outside workspace: {raw_path!r}",
                )
            cur = cur / part
            if cur.is_symlink():
                raise LiveUATError(
                    error_code,
                    f"{context} traverses symlink component: {raw_path!r}",
                )
        resolved = cur.resolve()
    elif base_dir is not None and base_resolved is not None:
        rel_parts: tuple[str, ...] | None = None
        walk_root: pathlib.Path | None = None
        for prefix in (base_dir, base_resolved):
            try:
                rel_parts = candidate.relative_to(prefix).parts
                walk_root = prefix
                break
            except ValueError:
                continue
        if rel_parts is None or walk_root is None:
            raise LiveUATError(
                error_code,
                f"{context} escapes workspace directory {base_resolved}: {raw_path!r}",
            )
        cur = walk_root
        for part in rel_parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise LiveUATError(
                    error_code,
                    f"{context} contains parent directory traversal: {raw_path!r}",
                )
            cur = cur / part
            if cur.is_symlink():
                raise LiveUATError(
                    error_code,
                    f"{context} traverses symlink component: {raw_path!r}",
                )
        resolved = cur.resolve()
    else:
        if ".." in candidate.parts:
            raise LiveUATError(
                error_code,
                f"{context} contains parent directory traversal: {raw_path!r}",
            )
        if candidate.is_symlink():
            raise LiveUATError(
                error_code,
                f"{context} is a symlink: {raw_path!r}",
            )
        cur = pathlib.Path(candidate.anchor) if candidate.is_absolute() else pathlib.Path(".")
        for part in (candidate.parts[1:] if candidate.is_absolute() else candidate.parts):
            if part in ("", "."):
                continue
            cur = cur / part
            if cur.is_symlink():
                raise LiveUATError(
                    error_code,
                    f"{context} traverses symlink component: {raw_path!r}",
                )
        resolved = candidate.resolve()

    if base_resolved is not None:
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise LiveUATError(
                error_code,
                f"{context} escapes workspace directory {base_resolved}: {raw_path!r}",
            ) from exc

    if resolved.is_symlink() or not resolved.is_file():
        raise LiveUATError(
            error_code,
            f"{context} is missing or not a regular file: {raw_path!r}",
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(resolved), flags)
    except OSError as exc:
        raise LiveUATError(
            error_code,
            f"{context} could not be opened safely (missing or symlink): {raw_path!r}: {exc}",
        ) from exc
    with os.fdopen(fd, "rb") as fh:
        return fh.read()


@dataclasses.dataclass(frozen=True)
class FrameCaptureResult:
    """Raw frame bytes captured and hashed strictly by the Job 1B harness."""

    frame_bytes: bytes
    frame_sha256: str
    artifact_path: str
    capture_method: str
    captured_by_harness: bool


FrameCaptureFn = Callable[[int, pathlib.Path], FrameCaptureResult]


class CommandFrameCapturer:
    """Harness-side external frame capturer (e.g., Xvfb screenshot / ffmpeg grabber)."""

    def __init__(self, command: Sequence[str], *, timeout_seconds: float = 10.0) -> None:
        if not command:
            raise LiveUATError("INVALID_FRAME_CAPTURE_COMMAND", "frame_capture_command must be non-empty")
        self._command = [str(a) for a in command]
        self._timeout = timeout_seconds

    def __call__(self, step: int, capture_dir: pathlib.Path) -> FrameCaptureResult:
        capture_dir.mkdir(parents=True, exist_ok=True)
        out_file = capture_dir / f"harness_frame_{step:04d}.bin"
        scrubbed, findings = build_scrubbed_env(source_env=None)
        if findings:
            raise LiveUATError("FRAME_CAPTURE_UNSAFE_ENV", "; ".join(f["detail"] for f in findings))
        assert_zero_judge_or_vault_keys(scrubbed)
        scrubbed["ORACLE_CAPTURE_STEP"] = str(step)
        scrubbed["ORACLE_CAPTURE_OUT"] = str(out_file)
        try:
            proc = subprocess.run(
                self._command,
                cwd=str(capture_dir),
                env=scrubbed,
                capture_output=True,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise LiveUATError("HARNESS_FRAME_CAPTURE_FAILED", f"frame capture command failed: {exc}") from exc
        if proc.returncode != 0:
            raise LiveUATError(
                "HARNESS_FRAME_CAPTURE_FAILED",
                f"frame capture command exited {proc.returncode}: "
                f"{proc.stderr.decode('utf-8', 'replace').strip()[:200]}",
            )
        if out_file.is_file() and not out_file.is_symlink() and out_file.stat().st_size > 0:
            raw_bytes = out_file.read_bytes()
        else:
            raw_bytes = proc.stdout or b""
            if raw_bytes:
                out_file.write_bytes(raw_bytes)
        validate_real_pixel_image(raw_bytes)
        return FrameCaptureResult(
            frame_bytes=raw_bytes,
            frame_sha256=sha256_bytes(raw_bytes),
            artifact_path=str(out_file),
            capture_method="harness_command_capture",
            captured_by_harness=True,
        )


class XvfbFrameCapturer:
    """Harness-side Xvfb/X11 framebuffer capturer using ``import`` (PNG) or ``ffmpeg``."""

    is_real_xvfb_capture: bool = True

    def __init__(self, display: str = ":99", *, timeout_seconds: float = 10.0) -> None:
        self._display = display
        self._timeout = timeout_seconds

    def __call__(self, step: int, capture_dir: pathlib.Path) -> FrameCaptureResult:
        import_bin = shutil.which("import")
        ffmpeg_bin = shutil.which("ffmpeg")
        if import_bin:
            cmd = [import_bin, "-window", "root", "-display", self._display, "png:-"]
        elif ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-loglevel",
                "error",
                "-f",
                "x11grab",
                "-i",
                self._display,
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ]
        else:
            raise LiveUATError(
                "XVFB_CAPTURE_TOOL_MISSING",
                "neither ImageMagick 'import' nor 'ffmpeg' x11grab is available for real PNG Xvfb frame capture",
            )
        res = CommandFrameCapturer(cmd, timeout_seconds=self._timeout)(step, capture_dir)
        return FrameCaptureResult(
            frame_bytes=res.frame_bytes,
            frame_sha256=res.frame_sha256,
            artifact_path=res.artifact_path,
            capture_method="xvfb_framebuffer_capture",
            captured_by_harness=True,
        )
