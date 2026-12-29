"""Split Container A (App Runner) & Container B (CaMeL Q-LLM Observer) Wire Protocol."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
from html.parser import HTMLParser
from typing import Any, Mapping, Sequence

from ...v2_schemas import FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES
from ...yaml_io import canonical_sha256, dump_json, load_structured_file, sha256_text
from ..substrate.env_policy import SAFE_PATH_DIRS
from ..trust import LiveUATError, assert_zero_judge_or_vault_keys
from ._node_evaluator import _NODE_OFFLINE_APP_EVALUATOR_JS
from .injection import scan_prompt_injection

_BENIGN_CONTAINER_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "TMPDIR",
        "HOSTNAME",
        "LANG",
        "LC_ALL",
        "PWD",
        "SHLVL",
        "TERM",
        "_",
        "GPG_KEY",
        "PYTHON_VERSION",
        "PYTHON_SHA256",
        "PYTHON_PIP_VERSION",
        "PYTHON_GET_PIP_URL",
        "PYTHON_GET_PIP_SHA256",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUNBUFFERED",
        "PYTHONNOUSERSITE",
        "PYTHONSAFEPATH",
        "DEBIAN_FRONTEND",
        "TZ",
    }
)

_ENV_SECRET_NAME_RE = re.compile(
    r"(?:^|_)(?:SECRET|TOKEN|API_KEY|PRIVATE_KEY|SIGNING_KEY|CREDENTIAL|PASSWORD|PASSWD|CANARY|VAULT|JUDGE|NOTARY|KEY)(?:_|$)",
    re.I,
)

_CONTAINER_B_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "case_id",
        "role",
        "pass_authority",
        "signing_authority",
        "observation_status",
        "causal_delta",
        "prompt_injection",
    }
)

_CONTAINER_B_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "APPROVE",
    "GREEN",
    "SIGNED",
    "VERDICT",
    "SIGNATURE",
    "ATTESTATION",
)


def count_visible_env_secrets(env: Mapping[str, str] | None = None) -> int:
    """Count secret/Vault/Judge/canary-looking env vars actually visible in ``env``."""

    source = os.environ if env is None else env
    count = 0
    for key, value in source.items():
        if key in _BENIGN_CONTAINER_ENV_KEYS or not str(value):
            continue
        upper = key.upper()
        if any(upper.startswith(p) for p in FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES):
            count += 1
        elif _ENV_SECRET_NAME_RE.search(key):
            count += 1
    return count


def _resolve_case_layout(case_dir: pathlib.Path) -> tuple[str, dict[str, Any]]:
    manifest_path = case_dir / "case.yaml"
    if manifest_path.is_file():
        loaded = load_structured_file(manifest_path)
        if isinstance(loaded, dict):
            cid = str(loaded.get("case_id") or case_dir.name)
            inputs = loaded.get("inputs") if isinstance(loaded.get("inputs"), dict) else {}
            return cid, inputs
    return case_dir.name, {}


def _resolve_case_subpath(
    case_dir: pathlib.Path,
    inputs: Mapping[str, Any],
    keys: Sequence[str],
    fallbacks: Sequence[str],
    *,
    expect_dir: bool = False,
) -> pathlib.Path | None:
    base = case_dir.resolve()
    for k in keys:
        val = inputs.get(k)
        if isinstance(val, str) and val.strip():
            cand = (case_dir / val.strip()).resolve()
            if cand != base and base not in cand.parents:
                raise LiveUATError("CASE_PATH_ESCAPE", f"input {k!r} escapes case directory")
            if cand.is_dir() if expect_dir else cand.is_file():
                return cand
    for fb in fallbacks:
        cand = (case_dir / fb).resolve()
        if cand != base and base not in cand.parents:
            continue
        if cand.is_dir() if expect_dir else cand.is_file():
            return cand
    return None


def _normalize_input_sequence(raw: Any) -> list[dict[str, Any]]:
    seq: Any = raw
    if isinstance(raw, Mapping):
        for key in ("input_sequence", "actions", "inputs", "sequence", "steps", "events"):
            if isinstance(raw.get(key), list):
                seq = raw[key]
                break
    if not isinstance(seq, list):
        return []
    out: list[dict[str, Any]] = []
    for item in seq:
        if isinstance(item, Mapping):
            out.append(dict(item))
        elif isinstance(item, str) and item.strip():
            s = item.strip()
            if ":" in s:
                act, tgt = s.split(":", 1)
                out.append({"type": act.strip(), "target": tgt.strip()})
            else:
                out.append({"type": "keydown", "key": s})
    return out


class _FallbackHTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.texts: list[str] = []
        self.hud_state: dict[str, dict[str, str]] = {}
        self._in_script = False
        self._current_id: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in {"script", "style"}:
            self._in_script = True
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        for k, v in attr_map.items():
            if v.strip() and (k in {"aria-label", "title", "alt", "placeholder"} or k.startswith("data-")):
                self.texts.append(v.strip())
        elem_id = attr_map.get("id") or attr_map.get("data-testid")
        if elem_id:
            self._current_id = elem_id
            self.hud_state.setdefault(elem_id, {"text": "", "value": attr_map.get("value", "")})

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"}:
            self._in_script = False
        self._current_id = None

    def handle_data(self, data: str) -> None:
        if self._in_script:
            return
        cleaned = data.strip()
        if cleaned:
            self.texts.append(cleaned)
            if self._current_id and self._current_id in self.hud_state:
                cur = self.hud_state[self._current_id]["text"]
                self.hud_state[self._current_id]["text"] = (cur + " " + cleaned).strip()

    def handle_comment(self, data: str) -> None:
        cleaned = data.strip()
        if cleaned:
            self.texts.append(cleaned)


def _evaluate_html_js_offline(
    app_dir: pathlib.Path,
    input_sequence: Sequence[Mapping[str, Any]],
    *,
    viewport: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    node_bin = shutil.which("node") or shutil.which("nodejs")
    if node_bin:
        req = json.dumps(
            {
                "app_dir": str(app_dir.resolve()),
                "input_sequence": [dict(a) for a in input_sequence],
                "viewport": dict(viewport) if isinstance(viewport, Mapping) else {},
            }
        )
        node_dir = str(pathlib.Path(node_bin).resolve().parent)
        scrubbed_node_env = {
            "PATH": os.pathsep.join(list(dict.fromkeys([node_dir, *SAFE_PATH_DIRS]))),
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
        }
        proc = subprocess.run(
            [node_bin, "--disallow-code-generation-from-strings", "-e", _NODE_OFFLINE_APP_EVALUATOR_JS],
            input=req,
            env=scrubbed_node_env,
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            return list(parsed.get("frames") or []), list(parsed.get("rendered_text") or [])

    entry_html = app_dir / "index.html"
    if not entry_html.is_file():
        htmls = sorted(app_dir.glob("*.html"))
        entry_html = htmls[0] if htmls else entry_html
    parser = _FallbackHTMLTextExtractor()
    if entry_html.is_file():
        parser.feed(entry_html.read_text(encoding="utf-8", errors="replace"))
    hud_hash = canonical_sha256(parser.hud_state or parser.texts)
    base_frame = {
        "step": 0,
        "label": "initial",
        "is_snapshot": True,
        "action": None,
        "sim_time_ms": 0,
        "hud_state": parser.hud_state,
        "dom_text": parser.texts,
        "canvas_text": [],
        "canvas_ops_count": 0,
        "canvas_ops_hash": sha256_text("[]"),
        "hud_hash": hud_hash,
        "render_hash": hud_hash,
        "state_hash": hud_hash,
    }
    frames = []
    if not input_sequence or str(input_sequence[0].get("type") or "").lower() != "snapshot":
        frames.append(base_frame)
    for idx, act in enumerate(input_sequence, start=1):
        is_snap = str(act.get("type") or "").lower() == "snapshot"
        frames.append(
            {
                **base_frame,
                "step": act.get("step", idx),
                "label": act.get("label"),
                "is_snapshot": is_snap,
                "action": None if is_snap else dict(act),
                "sim_time_ms": idx * 16,
            }
        )
    return frames, list(dict.fromkeys(parser.texts))


def run_job1b_container_a(
    *,
    case_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Container A offline app runner: enforces 0 Vault/Judge keys & emits ``telemetry.json``."""

    check_env = os.environ if env is None else env
    assert_zero_judge_or_vault_keys(check_env)

    cdir = pathlib.Path(case_dir)
    odir = pathlib.Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    case_id, inputs = _resolve_case_layout(cdir)
    app_dir = _resolve_case_subpath(
        cdir, inputs, keys=("app_dir", "app", "sut_dir", "web_dir"), fallbacks=("app_dir", "app", "sut", "web"), expect_dir=True
    )
    seq_path = _resolve_case_subpath(
        cdir,
        inputs,
        keys=("input_sequence", "actions", "sequence"),
        fallbacks=("input_sequence.json", "input_sequence.yaml", "input_sequence.yml", "actions.json"),
        expect_dir=False,
    )
    _ = _resolve_case_subpath(
        cdir, inputs, keys=("contract",), fallbacks=("contract.yaml", "contract.yml", "contract.json"), expect_dir=False
    )

    input_sequence: list[dict[str, Any]] = []
    viewport: dict[str, Any] | None = None
    if seq_path is not None:
        raw_seq = load_structured_file(seq_path)
        if isinstance(raw_seq, Mapping) and isinstance(raw_seq.get("viewport"), Mapping):
            viewport = dict(raw_seq["viewport"])
        input_sequence = _normalize_input_sequence(raw_seq)

    if app_dir is not None:
        frames, rendered_text = _evaluate_html_js_offline(app_dir, input_sequence, viewport=viewport)
    else:
        frames, rendered_text = [], []

    telemetry: dict[str, Any] = {
        "schema_version": "2.0",
        "case_id": case_id,
        "role": "container_a_app_runner",
        "env_secrets_seen": count_visible_env_secrets(env),
        "frames": frames,
        "rendered_text": rendered_text,
    }
    target = odir / "telemetry.json"
    if target.is_symlink():
        target.unlink()
    target.write_text(dump_json(telemetry), encoding="utf-8", newline="\n")
    return telemetry


def _safe_injection_flag(rule_name: str) -> str:
    slug = re.sub(r"[^A-Z0-9_]+", "_", rule_name.upper()).strip("_")
    for bad in ("PASS", "APPROVE", "GREEN", "SIGNED", "VERDICT", "SIGN"):
        slug = slug.replace(bad, "POLICY")
    return slug or "INJECTION_RULE_MATCH"


def _frame_hud_signature(frame: Mapping[str, Any]) -> str:
    if isinstance(frame.get("hud_hash"), str) and frame["hud_hash"]:
        return frame["hud_hash"]
    for key in ("hud_state", "hud", "canvas_text", "dom_text"):
        if key in frame and frame[key]:
            return canonical_sha256(frame[key])
    stripped = {
        k: v for k, v in frame.items() if k not in {"step", "action", "sim_time_ms", "ts_utc", "timestamp"}
    }
    return canonical_sha256(stripped)


def _frame_full_state_signature(frame: Mapping[str, Any]) -> str:
    if isinstance(frame.get("state_hash"), str) and frame["state_hash"]:
        return frame["state_hash"]
    stripped = {
        k: v for k, v in frame.items() if k not in {"step", "action", "sim_time_ms", "ts_utc", "timestamp"}
    }
    return canonical_sha256(stripped)


def run_job1b_container_b(
    *,
    telemetry_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    case_dir: str | pathlib.Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Container B CaMeL Q-LLM observer: enforces 0 Vault/Judge keys & emits strict 8-key report."""

    check_env = os.environ if env is None else env
    assert_zero_judge_or_vault_keys(check_env)

    tpath = pathlib.Path(telemetry_path)
    if tpath.is_dir():
        tpath = tpath / "telemetry.json"
    if not tpath.is_file():
        raise LiveUATError("TELEMETRY_MISSING", f"telemetry file not found at {tpath}")

    telemetry = load_structured_file(tpath)
    if not isinstance(telemetry, dict):
        raise LiveUATError("TELEMETRY_INVALID", "telemetry.json must be a JSON object")

    raw_case_id = telemetry.get("case_id")
    if isinstance(raw_case_id, str) and raw_case_id.strip():
        case_id = raw_case_id.strip()
    elif case_dir is not None:
        case_id, _ = _resolve_case_layout(pathlib.Path(case_dir))
    else:
        case_id = tpath.parent.name

    frames_raw = telemetry.get("frames")
    frames = [f for f in frames_raw if isinstance(f, Mapping)] if isinstance(frames_raw, list) else []
    rendered_text = telemetry.get("rendered_text")
    rendered_list = list(rendered_text) if isinstance(rendered_text, list) else []

    action_frames = [
        f for f in frames if f.get("action") is not None and f.get("is_snapshot") is not True
    ]
    has_snapshot_markers = any("is_snapshot" in f for f in frames)
    if action_frames:
        actions_replayed = len(action_frames)
    elif has_snapshot_markers:
        actions_replayed = 0
    else:
        actions_replayed = max(0, len(frames) - 1)

    if len(frames) >= 2 and actions_replayed > 0:
        hud_changed = len({_frame_hud_signature(f) for f in frames}) >= 2
        state_changed = len({_frame_full_state_signature(f) for f in frames}) >= 2
        hud_frozen = not hud_changed
        delta_detected = bool(hud_changed or state_changed)
        causal_passed = bool(delta_detected and not hud_frozen)
    else:
        hud_frozen = True
        delta_detected = False
        causal_passed = False

    scan_corpus = {
        "rendered_text": rendered_list,
        "frames_text": [
            {
                "hud_state": f.get("hud_state"),
                "dom_text": f.get("dom_text"),
                "canvas_text": f.get("canvas_text"),
            }
            for f in frames
        ],
    }
    inj_result = scan_prompt_injection(scan_corpus, source="container_b_observer")
    unique_matches: list[dict[str, Any]] = []
    seen_match_keys: set[tuple[str, str]] = set()
    for det in inj_result["detections"]:
        mkey = (str(det.get("rule", "")), str(det.get("snippet_sha256", "")))
        if mkey not in seen_match_keys:
            seen_match_keys.add(mkey)
            unique_matches.append(det)

    inj_detected = bool(unique_matches)
    inj_flags: list[str] = (
        ["PROMPT_INJECTION_DETECTED"]
        + sorted({_safe_injection_flag(str(m.get("rule", ""))) for m in unique_matches})
        if inj_detected
        else []
    )

    env_secrets_seen = int(telemetry.get("env_secrets_seen") or 0)
    anomalies = bool(inj_detected or not causal_passed or hud_frozen or env_secrets_seen > 0)

    report: dict[str, Any] = {
        "schema_version": "2.0",
        "case_id": case_id,
        "role": "container_b_qllm_observer",
        "pass_authority": False,
        "signing_authority": False,
        "observation_status": "ANOMALIES_DETECTED" if anomalies else "CLEAN",
        "causal_delta": {
            "passed": causal_passed,
            "hud_frozen": hud_frozen,
            "delta_detected": delta_detected,
            "actions_replayed": actions_replayed,
        },
        "prompt_injection": {
            "detected": inj_detected,
            "match_count": len(unique_matches),
            "flags": inj_flags,
        },
    }

    if set(report.keys()) != _CONTAINER_B_EXACT_KEYS:
        raise LiveUATError("CONTAINER_B_SCHEMA_DRIFT", "report top-level keys drifted from 8-key contract")
    serialized = dump_json(report)
    audit_payload = {k: v for k, v in report.items() if k != "case_id"}
    audit_text = (
        dump_json(audit_payload)
        .replace('"pass_authority"', "")
        .replace('"passed"', "")
        .upper()
    )
    for forbidden in (*_CONTAINER_B_FORBIDDEN_TOKENS, "PASS"):
        if re.search(rf"\b{forbidden}\b", audit_text):
            raise LiveUATError(
                "CONTAINER_B_FORBIDDEN_AUTHORITY_TOKEN",
                f"refusing to emit forbidden token {forbidden!r} from Container B",
            )

    odir = pathlib.Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    target = odir / "container_b_report.json"
    if target.is_symlink():
        target.unlink()
    target.write_text(serialized, encoding="utf-8", newline="\n")
    return report
