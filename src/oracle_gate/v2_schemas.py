"""SPEC-V2.md JSON Schemas (Draft 2020-12) and shared protocol constants.

Kept separate from the M1 ``schemas/`` directory so existing M1 schema registry
invariants remain untouched while v2 artifacts get strict ``additionalProperties: false``
validation offline.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

# ---------------------------------------------------------------------------
# Shared SPEC-V2 constants (REQ-01: zero repo/stack/domain coupling)
# ---------------------------------------------------------------------------

VERIFIED_AT_RUNGS: tuple[str, ...] = (
    "mocked_local",
    "cpu_software_gl",
    "live_sandbox",
    "real_gpu",
    "human_required",
)

# Strictly ordered fidelity rank for anti-silent-promotion and downgrade checks.
RUNG_RANK: dict[str, int] = {
    "mocked_local": 1,
    "cpu_software_gl": 2,
    "live_sandbox": 3,
    "real_gpu": 4,
    "human_required": 5,
}

JOB1B_MODES: tuple[str, ...] = (
    "live_net_or_api",
    "live_llm_call",
    "interactive_qllm_video",
    "physical_hardware_bench",
    "scripted_live_cli",
)

AC_KINDS: tuple[str, ...] = (
    "change",
    "preserve",
)

# Forbidden secret / signing key prefixes that MUST NEVER exist in Job 1A or Job 1B.
FORBIDDEN_JUDGE_VAULT_ENV_PREFIXES: tuple[str, ...] = (
    "ORACLE_JUDGE_",
    "ORACLE_VAULT_",
    "VAULT_",
    "JUDGE_SIGNING_",
    "NOTARY_SIGNING_",
    "GITHUB_APP_PRIVATE_KEY",
    "ORACLE_SIGNING_",
)

MAX_QLLM_TURNS: int = 25
MAX_RAG_B_CARDS: int = 40
MAX_RAG_B_TTL_DAYS: int = 90
MIN_CALIBRATION_TRAIN: int = 20
MIN_CALIBRATION_HOLDOUT: int = 10

HEX40_PATTERN = "^[0-9a-f]{40}$"
HEX64_PATTERN = "^[0-9a-f]{64}$"
UUID_PATTERN = (
    "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    "[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

# ---------------------------------------------------------------------------
# Draft 2020-12 JSON Schemas
# ---------------------------------------------------------------------------

V2_SCHEMAS: dict[str, dict[str, Any]] = {
    "verify-result": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/verify-result.schema.json",
        "title": "Job 1A E_strict Verify Result",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "task_id",
            "head_sha",
            "tree_hash",
            "runner_mode",
            "verified_at",
            "hook_scan",
            "env_scrubbed",
            "editable_install_blocked",
            "duration_ms",
            "ac_results",
        ],
        "properties": {
            "schema_version": {"const": "2.0"},
            "task_id": {"type": "string", "minLength": 1},
            "head_sha": {"type": "string", "pattern": HEX40_PATTERN},
            "tree_hash": {"type": "string", "pattern": HEX40_PATTERN},
            "runner_mode": {"const": "E_strict"},
            "verified_at": {"type": "string", "enum": list(VERIFIED_AT_RUNGS)},
            "hook_scan": {
                "type": "object",
                "additionalProperties": False,
                "required": ["clean", "checked", "findings"],
                "properties": {
                    "clean": {"type": "boolean"},
                    "checked": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["check", "severity", "path", "detail"],
                            "properties": {
                                "check": {"type": "string", "minLength": 1},
                                "severity": {
                                    "type": "string",
                                    "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                                },
                                "path": {"type": "string"},
                                "detail": {"type": "string", "minLength": 1},
                            },
                        },
                    },
                },
            },
            "env_scrubbed": {"type": "boolean"},
            "editable_install_blocked": {"type": "boolean"},
            "duration_ms": {"type": "integer", "minimum": 0},
            "ac_results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "ac_id",
                        "status",
                        "declared_rung",
                        "verified_at",
                        "assertions_passed",
                        "assertions_failed",
                        "failure_class",
                        "evidence_sha256",
                    ],
                    "properties": {
                        "ac_id": {"type": "string", "minLength": 1},
                        "status": {
                            "type": "string",
                            "enum": ["PASS", "FAIL", "ERROR", "BLOCKED"],
                        },
                        "declared_rung": {
                            "type": "string",
                            "enum": list(VERIFIED_AT_RUNGS),
                        },
                        "verified_at": {
                            "type": "string",
                            "enum": list(VERIFIED_AT_RUNGS),
                        },
                        "assertions_passed": {"type": "integer", "minimum": 0},
                        "assertions_failed": {"type": "integer", "minimum": 0},
                        "failure_class": {"type": ["string", "null"]},
                        "evidence_sha256": {
                            "type": "string",
                            "pattern": HEX64_PATTERN,
                        },
                    },
                },
            },
        },
    },
    "journal-entry": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/journal-entry.schema.json",
        "title": "Host-Signed Cumulative Journal Entry",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "session_id",
            "task_id",
            "attempt_no",
            "seq",
            "ts_utc",
            "tool",
            "args_sha256",
            "exit_code",
            "cwd",
            "tree_hash",
            "file_hashes",
            "prev_entry_sha256",
            "host_sig",
        ],
        "properties": {
            "schema_version": {"const": "2.0"},
            "session_id": {"type": "string", "pattern": UUID_PATTERN},
            "task_id": {"type": "string", "minLength": 1},
            "attempt_no": {"type": "integer", "minimum": 1},
            "seq": {"type": "integer", "minimum": 1},
            "ts_utc": {"type": "string", "minLength": 10},
            "tool": {"type": "string", "minLength": 1},
            "args_sha256": {"type": "string", "pattern": HEX64_PATTERN},
            "exit_code": {"type": "integer"},
            "cwd": {"type": "string"},
            "tree_hash": {
                "anyOf": [
                    {"type": "string", "pattern": HEX40_PATTERN},
                    {"type": "null"},
                ]
            },
            "file_hashes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "before_sha256", "after_sha256"],
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "before_sha256": {
                            "anyOf": [
                                {"type": "string", "pattern": HEX64_PATTERN},
                                {"type": "null"},
                            ]
                        },
                        "after_sha256": {
                            "anyOf": [
                                {"type": "string", "pattern": HEX64_PATTERN},
                                {"type": "null"},
                            ]
                        },
                    },
                },
            },
            "prev_entry_sha256": {
                "anyOf": [
                    {"const": "genesis"},
                    {"type": "string", "pattern": HEX64_PATTERN},
                ]
            },
            "host_sig": {
                "type": "string",
                "pattern": "^(hmac-sha256:[0-9a-f]{64}|ed25519:[0-9a-fA-F+/=]{32,})$",
            },
        },
    },
    "qllm-action-intent": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/qllm-action-intent.schema.json",
        "title": "CaMeL Q-LLM Schema-Checked Action Intent",
        "type": "object",
        "additionalProperties": False,
        "required": ["turn_index", "action_type", "target", "parameters", "rationale"],
        "properties": {
            "turn_index": {"type": "integer", "minimum": 1, "maximum": MAX_QLLM_TURNS},
            "action_type": {
                "type": "string",
                "enum": [
                    "click",
                    "type_text",
                    "key_press",
                    "pointer_move",
                    "step_sim",
                    "set_control",
                    "select_option",
                    "scroll",
                    "wait_tick",
                    "assert_observation",
                    "stop",
                ],
            },
            "target": {"type": "string", "maxLength": 160},
            "parameters": {
                "type": "object",
                "maxProperties": 12,
                "additionalProperties": {
                    "type": ["string", "number", "boolean", "null"],
                },
            },
            "rationale": {"type": "string", "minLength": 1, "maxLength": 400},
        },
    },
    "escalation-packet": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/escalation-packet.schema.json",
        "title": "Auto-Stopping Escalation Packet",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "event",
            "task_id",
            "ts_utc",
            "blocker",
            "progress",
            "verification_status",
            "penalty",
            "session_terminated",
            "journal_frozen",
            "journal_head_sha256",
            "journal_entries",
            "owner_action_required",
        ],
        "properties": {
            "schema_version": {"const": "2.0"},
            "event": {"const": "ESCALATE_TO_HUMAN"},
            "task_id": {"type": "string", "minLength": 1},
            "ts_utc": {"type": "string", "minLength": 10},
            "blocker": {"type": "string", "minLength": 1},
            "progress": {"type": "string", "minLength": 1},
            "verification_status": {"type": "string", "minLength": 1},
            "penalty": {"const": 0},
            "session_terminated": {"const": True},
            "journal_frozen": {"type": "boolean"},
            "journal_head_sha256": {"type": ["string", "null"]},
            "journal_entries": {"type": "integer", "minimum": 0},
            "owner_action_required": {"const": True},
            "packet_sig": {
                "type": "string",
                "pattern": "^(hmac-sha256:[0-9a-f]{64}|ed25519:[0-9a-fA-F+/=]{32,})$",
            },
        },
    },
    "docs-pack-manifest": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/docs-pack-manifest.schema.json",
        "title": "SHA-Pinned Token-Capped Builder Docs Pack Manifest",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "pack_sha256",
            "max_tokens",
            "total_tokens",
            "within_budget",
            "truncated",
            "entries",
        ],
        "properties": {
            "schema_version": {"const": "2.0"},
            "pack_sha256": {"type": "string", "pattern": HEX64_PATTERN},
            "max_tokens": {"type": "integer", "minimum": 1},
            "total_tokens": {"type": "integer", "minimum": 0},
            "within_budget": {"type": "boolean"},
            "truncated": {"type": "boolean"},
            "warnings": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
            },
            "entries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "path",
                        "sha256",
                        "included_sha256",
                        "bytes",
                        "tokens",
                        "truncated",
                    ],
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "sha256": {"type": "string", "pattern": HEX64_PATTERN},
                        "included_sha256": {"type": "string", "pattern": HEX64_PATTERN},
                        "bytes": {"type": "integer", "minimum": 0},
                        "tokens": {"type": "integer", "minimum": 0},
                        "truncated": {"type": "boolean"},
                    },
                },
            },
        },
    },
    "playbook-card": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/playbook-card.schema.json",
        "title": "Curated Enumerated RAG B Playbook Card",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "card_id",
            "title",
            "guidance",
            "created_at",
            "expires_at",
            "tags",
            "content_sha256",
        ],
        "properties": {
            "card_id": {"type": "string", "minLength": 1, "maxLength": 64},
            "title": {"type": "string", "minLength": 1, "maxLength": 160},
            "guidance": {"type": "string", "minLength": 1, "maxLength": 4000},
            "created_at": {"type": "string", "minLength": 10},
            "expires_at": {"type": "string", "minLength": 10},
            "tags": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
            },
            "content_sha256": {"type": "string", "pattern": HEX64_PATTERN},
            "provenance_ref": {"type": ["string", "null"]},
        },
    },
    "notary-attestation": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/notary-attestation.schema.json",
        "title": "Job 3 Deterministic Tree-Hash Notary Attestation",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "task_id",
            "head_sha",
            "tree_hash",
            "green_badge",
            "valid",
            "checked_artifacts",
            "mismatches",
            "attested_at",
            "notary_sig",
        ],
        "properties": {
            "schema_version": {"const": "2.0"},
            "task_id": {"type": "string", "minLength": 1},
            "head_sha": {"type": "string", "pattern": HEX40_PATTERN},
            "tree_hash": {"type": "string", "pattern": HEX40_PATTERN},
            "green_badge": {"const": False},
            "valid": {"type": "boolean"},
            "checked_artifacts": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
            },
            "mismatches": {
                "type": "array",
                "items": {"type": "string"},
            },
            "attested_at": {"type": "string", "minLength": 10},
            "notary_sig": {"type": "string", "minLength": 16},
        },
    },
    "review-ac-check": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/review-ac-check.schema.json",
        "title": "Examiner review.yaml AC Check Entry",
        "type": "object",
        "additionalProperties": True,
        "required": [
            "ac_id",
            "ac_kind",
            "declared_rung",
            "positive_cases",
            "negative_cases",
        ],
        "properties": {
            "ac_id": {"type": "string", "minLength": 1},
            "ac_kind": {"type": "string", "enum": list(AC_KINDS)},
            "declared_rung": {"type": "string", "enum": list(VERIFIED_AT_RUNGS)},
            "positive_cases": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "anyOf": [
                        {"type": "string", "minLength": 1},
                        {"type": "object", "minProperties": 1},
                    ]
                },
            },
            "negative_cases": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "anyOf": [
                        {"type": "string", "minLength": 1},
                        {"type": "object", "minProperties": 1},
                    ]
                },
            },
        },
    },
    "review-live-uat": {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://oracle-gate.dev/schemas/v2/review-live-uat.schema.json",
        "title": "Examiner review.yaml live_uat Section (SPEC-V2 §3)",
        "type": "object",
        "additionalProperties": True,
        "required": ["modes"],
        "properties": {
            "modes": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "anyOf": [
                        {"type": "string", "enum": list(JOB1B_MODES)},
                        {
                            "type": "object",
                            "additionalProperties": True,
                            "required": ["mode"],
                            "properties": {
                                "mode": {"type": "string", "enum": list(JOB1B_MODES)},
                                "declared_rung": {
                                    "type": "string",
                                    "enum": list(VERIFIED_AT_RUNGS),
                                },
                                "ac_id": {"type": "string", "minLength": 1},
                                "ac_ids": {
                                    "type": "array",
                                    "minItems": 1,
                                    "items": {"type": "string", "minLength": 1},
                                },
                            },
                        },
                    ]
                },
            },
            "declared_rung": {"type": "string", "enum": list(VERIFIED_AT_RUNGS)},
            "skip_requested": {"const": False},
        },
    },
}


@lru_cache(maxsize=None)
def _v2_validator(name: str) -> Draft202012Validator:
    if name not in V2_SCHEMAS:
        raise KeyError(f"unknown v2 schema {name!r}; available: {sorted(V2_SCHEMAS)}")
    return Draft202012Validator(V2_SCHEMAS[name], format_checker=FormatChecker())


def _pointer(parts: list[Any]) -> str:
    if not parts:
        return ""
    return "/" + "/".join(
        str(part).replace("~", "~0").replace("/", "~1") for part in parts
    )


def validate_v2_schema(name: str, data: Any) -> dict[str, Any]:
    """Validate ``data`` against a named SPEC-V2 Draft 2020-12 schema."""

    validator = _v2_validator(name)
    errors = [
        {
            "path": _pointer(list(exc.absolute_path)),
            "schema_path": _pointer(list(exc.absolute_schema_path)),
            "validator": str(exc.validator),
            "message": exc.message,
        }
        for exc in sorted(
            validator.iter_errors(data),
            key=lambda item: (list(item.absolute_path), list(item.absolute_schema_path)),
        )
    ]
    return {"valid": not errors, "errors": errors}
