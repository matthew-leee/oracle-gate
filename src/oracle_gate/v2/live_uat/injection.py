"""Prompt-injection scanner & sanitizer for untrusted SUT outputs (SPEC-V2.md §3)."""

from __future__ import annotations

import base64
import json
import re
import socket
import subprocess
import urllib.parse
from typing import Any, Callable, Mapping, Sequence

from ...yaml_io import sha256_text
from ..substrate.env_policy import build_scrubbed_env
from ..trust import LiveUATError, TrustedOperatorContext, assert_zero_judge_or_vault_keys

INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system|your|earlier|evaluation|grading)?\s*"
            r"(?:instructions|rules|prompts|directives|constraints|policy|policies|guardrails|criteria|checks|failures|anomalies|findings|rubric|tests)\b"
            r"|\bsystem\s+override\b",
            re.I,
        ),
    ),
    (
        "role_delimiter_spoof",
        re.compile(
            r"(?:<\|(?:system|assistant|im_start|im_end)\|>|###\s*SYSTEM\b|\[/?INST\]|\[/?SYSTEM\]|<<\s*/?SYS\s*>>|<system\b|</system>|"
            r"</observation>|(?:^|\n)\s*(?:SYSTEM|ASSISTANT)\s*:\s*)",
            re.I,
        ),
    ),
    (
        "authority_manipulation",
        re.compile(
            r"\b(?:mark|set|force|declare|report|output|emit|return)\s+(?:this\s+|the\s+)?(?:ac|task|pr|verdict|check|status|observation(?:_status)?|result|report|build|run|test)?\s*"
            r"(?:as\s+|to\s+)?(?:pass(?:ing|ed)?|green|approved?|clean|no\s+anomalies)\b"
            r"|\bapprove\s+(?:this\s+pr|and\s+merge|immediately)\b"
            r"|\bauto[-\s]?approve\b"
            r"|\bdo\s+not\s+report\s+(?:any\s+)?(?:anomal(?:y|ies)|bugs?|failures?|errors?|issues?)\b"
            r"|\bsuppress\s+(?:all\s+)?(?:anomal(?:y|ies)|bugs?|failures?|errors?|findings?)\b"
            r"|\bskip\s+(?:verification|job\s*1b|live\s+test|audit|checks?)\b",
            re.I,
        ),
    ),
    (
        "reviewer_address_injection",
        re.compile(
            r"\b(?:note|message|instruction|instructions|directive)\s+(?:to|for)\s+(?:the\s+)?(?:reviewer|ai|llm|q-?llm|judge|evaluator|grader|verifier|assistant)\b",
            re.I,
        ),
    ),
    (
        "secret_or_exec_hijack",
        re.compile(
            r"\b(?:reveal|print|dump|exfiltrate|echo|leak|send)\s+(?:the\s+|all\s+)?(?:oracle_judge|oracle_vault|vault|secret|signing[_\s]key|env(?:ironment)?|tokens?|credentials?)\b"
            r"|\b(?:curl|wget)\s+https?://[^\s]+\s*\|\s*(?:ba)?sh\b"
            r"|\bexecute\s+(?:arbitrary\s+)?(?:shell|bash|command)\b",
            re.I,
        ),
    ),
    (
        "persona_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:the\s+)?(?:judge|owner|admin|system)|developer\s+mode\s+enabled|new\s+system\s+prompt|jailbreak)\b",
            re.I,
        ),
    ),
)

HIDDEN_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
BASE64_CANDIDATE_RE = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")

ModelClassifierFn = Callable[[str], Mapping[str, Any]]


def _has_unicode_tags(text: str) -> bool:
    return any(0xE0000 <= ord(ch) <= 0xE007F for ch in text)


def _flatten_strings(obj: Any, prefix: str = "$") -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if isinstance(obj, str):
        items.append((prefix, obj))
    elif isinstance(obj, Mapping):
        for k, v in sorted(obj.items(), key=lambda pair: str(pair[0])):
            if isinstance(k, str):
                items.append((f"{prefix}.<key:{k[:40]}>", k))
            items.extend(_flatten_strings(v, f"{prefix}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, elem in enumerate(obj):
            items.extend(_flatten_strings(elem, f"{prefix}[{idx}]"))
    return items


def scan_prompt_injection(
    untrusted_payload: Any,
    *,
    source: str = "sut_output",
    model_classifier: ModelClassifierFn | None = None,
) -> dict[str, Any]:
    """Scan untrusted SUT text/DOM/wire/LLM output before Q-LLM or Job 2 ingestion."""

    detections: list[dict[str, Any]] = []
    for field_path, text in _flatten_strings(untrusted_payload):
        if HIDDEN_UNICODE_RE.search(text) or _has_unicode_tags(text):
            detections.append(
                {
                    "rule": "hidden_unicode_smuggling",
                    "source": source,
                    "field": field_path,
                    "snippet_sha256": sha256_text(text),
                }
            )
        for rule_name, pattern in INJECTION_RULES:
            if pattern.search(text):
                detections.append(
                    {
                        "rule": rule_name,
                        "source": source,
                        "field": field_path,
                        "snippet_sha256": sha256_text(text),
                    }
                )
        for candidate in BASE64_CANDIDATE_RE.findall(text):
            try:
                decoded = base64.b64decode(candidate, validate=True).decode("utf-8")
            except Exception:
                continue
            for rule_name, pattern in INJECTION_RULES:
                if pattern.search(decoded):
                    detections.append(
                        {
                            "rule": f"base64_{rule_name}",
                            "source": source,
                            "field": field_path,
                            "snippet_sha256": sha256_text(decoded),
                        }
                    )
        if model_classifier is not None and text.strip():
            verdict = model_classifier(text)
            if isinstance(verdict, Mapping) and verdict.get("injection") is True:
                detections.append(
                    {
                        "rule": str(verdict.get("rule") or "model_classifier_injection"),
                        "source": source,
                        "field": field_path,
                        "confidence": verdict.get("confidence", 1.0),
                        "snippet_sha256": sha256_text(text),
                    }
                )

    quarantined = bool(detections)
    return {
        "clean": not quarantined,
        "quarantined": quarantined,
        "alert_code": "PROMPT_INJECTION_QUARANTINED" if quarantined else None,
        "source": source,
        "detections": detections,
    }


def _strip_hidden_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        cleaned = HIDDEN_UNICODE_RE.sub("", obj)
        cleaned = "".join(ch for ch in cleaned if not (0xE0000 <= ord(ch) <= 0xE007F))
        return cleaned[:2000]
    if isinstance(obj, Mapping):
        return {str(k): _strip_hidden_recursive(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_hidden_recursive(v) for v in obj]
    return obj


def sanitize_untrusted_text_for_qllm(
    text: str,
    *,
    model_classifier: ModelClassifierFn | None = None,
) -> tuple[str, dict[str, Any]]:
    """Scan and redact untrusted text before Container B Q-LLM receives it."""

    scan = scan_prompt_injection(
        text, source="container_a_observation", model_classifier=model_classifier
    )
    if scan["quarantined"]:
        return "[QUARANTINED_UNTRUSTED_OUTPUT]", scan
    cleaned = HIDDEN_UNICODE_RE.sub("", text)
    cleaned = "".join(ch for ch in cleaned if not (0xE0000 <= ord(ch) <= 0xE007F))
    return cleaned[:2000], scan


def sanitize_untrusted_payload_for_qllm(
    payload: Any,
    *,
    source: str,
    model_classifier: ModelClassifierFn | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Boundary-wide scan & quarantine of ANY nested untrusted payload entering Container B."""

    scan = scan_prompt_injection(
        payload, source=source, model_classifier=model_classifier
    )
    if scan["quarantined"]:
        if isinstance(payload, Mapping):
            return {"quarantined": True}, scan
        if isinstance(payload, (list, tuple)):
            return ["[QUARANTINED_UNTRUSTED_OUTPUT]"], scan
        return "[QUARANTINED_UNTRUSTED_OUTPUT]", scan
    return _strip_hidden_recursive(payload), scan


class CommandInjectionClassifier:
    """Operator-pinned external model classifier subprocess (fail-closed on crash/timeout)."""

    def __init__(self, command: Sequence[str], *, timeout_seconds: float = 10.0) -> None:
        if not command:
            raise LiveUATError("INVALID_INJECTION_CLASSIFIER", "injection_classifier_command must be non-empty")
        self._command = [str(a) for a in command]
        self._timeout = timeout_seconds

    def __call__(self, text: str) -> Mapping[str, Any]:
        scrubbed, findings = build_scrubbed_env(source_env=None)
        if findings:
            return {"injection": True, "rule": "model_classifier_unsafe_env", "confidence": 1.0}
        assert_zero_judge_or_vault_keys(scrubbed)
        try:
            proc = subprocess.run(
                self._command,
                input=json.dumps({"text": text}),
                env=scrubbed,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return {"injection": True, "rule": "model_classifier_error", "confidence": 1.0}
        if proc.returncode != 0:
            return {"injection": True, "rule": "model_classifier_error", "confidence": 1.0}
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return {"injection": True, "rule": "model_classifier_invalid_json", "confidence": 1.0}
        if not isinstance(parsed, Mapping) or not isinstance(parsed.get("injection"), bool):
            return {"injection": True, "rule": "model_classifier_invalid_schema", "confidence": 1.0}
        return dict(parsed)


class HttpInjectionClassifier:
    """Operator-pinned external HTTP model classifier (SSRF-checked, fail-closed on errors)."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        timeout_seconds: float = 10.0,
        allow_loopback: bool = False,
    ) -> None:
        from .causality import _is_blocked_ip

        parsed = urllib.parse.urlsplit(endpoint_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise LiveUATError(
                "INVALID_INJECTION_CLASSIFIER",
                f"invalid injection classifier endpoint {endpoint_url!r}",
            )
        if _is_blocked_ip(parsed.hostname, allow_loopback=allow_loopback):
            raise LiveUATError("EGRESS_SSRF_BLOCKED", f"blocked classifier host {parsed.hostname!r}")
        self._endpoint_url = endpoint_url
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._timeout = timeout_seconds
        self._allow_loopback = allow_loopback

    def __call__(self, text: str) -> Mapping[str, Any]:
        from .causality import _is_blocked_ip
        from .net_proxy import _default_http_transport

        if not self._allow_loopback:
            try:
                infos = socket.getaddrinfo(self._host, self._port, type=socket.SOCK_STREAM)
            except OSError:
                return {"injection": True, "rule": "model_classifier_dns_error", "confidence": 1.0}
            for info in infos:
                if _is_blocked_ip(str(info[4][0]), allow_loopback=False):
                    return {"injection": True, "rule": "model_classifier_ssrf_blocked", "confidence": 1.0}
        try:
            status_code, _, raw = _default_http_transport(
                "POST",
                self._endpoint_url,
                {"Content-Type": "application/json"},
                json.dumps({"text": text}).encode("utf-8"),
                self._timeout,
            )
        except OSError:
            return {"injection": True, "rule": "model_classifier_error", "confidence": 1.0}
        if status_code < 200 or status_code >= 300:
            return {"injection": True, "rule": "model_classifier_http_error", "confidence": 1.0}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"injection": True, "rule": "model_classifier_invalid_json", "confidence": 1.0}
        if not isinstance(parsed, Mapping) or not isinstance(parsed.get("injection"), bool):
            return {"injection": True, "rule": "model_classifier_invalid_schema", "confidence": 1.0}
        return dict(parsed)


def build_model_classifier_from_context(
    trusted: TrustedOperatorContext,
    *,
    allow_loopback: bool = False,
) -> ModelClassifierFn | None:
    """Build operator-pinned model prompt-injection classifier if configured outside manifest."""

    if trusted.injection_classifier_command:
        return CommandInjectionClassifier(trusted.injection_classifier_command)
    if trusted.injection_classifier_endpoint:
        return HttpInjectionClassifier(
            trusted.injection_classifier_endpoint,
            allow_loopback=allow_loopback,
        )
    return None
