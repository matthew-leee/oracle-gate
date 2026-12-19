"""v1.0 capability gate (SPEC.md §3.2.1(3)).

Any Phase-2 capability selected in v1.0 fails closed with
``UNSUPPORTED_CAPABILITY`` -- never silently downgraded.
"""

from __future__ import annotations

from typing import Any

from .constants import SUPPORTED_V1_LANGUAGES
from .results import violation

UNSUPPORTED_SEAM_TYPES = frozenset({"browser", "library"})
UNSUPPORTED_MUTATION_TOOLS = frozenset({"cargo-mutants", "stryker"})


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _is_truthy_flag(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "on"}
    return False


def check_unsupported_capabilities(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return every unsupported Phase-2 capability selected by ``config``."""

    if not isinstance(config, dict):
        return []

    violations: list[dict[str, Any]] = []

    security = config.get("security")
    if isinstance(security, dict) and security.get("profile") == "strict":
        violations.append(
            violation(
                "UNSUPPORTED_CAPABILITY",
                "security.profile 'strict' is a Phase-2 capability and fails closed in v1.0",
                "/security/profile",
            )
        )

    static_policy = config.get("static_policy")
    if isinstance(static_policy, dict):
        for index, language in enumerate(_as_list(static_policy.get("languages"))):
            if language not in SUPPORTED_V1_LANGUAGES:
                violations.append(
                    violation(
                        "UNSUPPORTED_CAPABILITY",
                        f"static language {language!r} has no v1.0 pack and fails closed",
                        f"/static_policy/languages/{index}",
                    )
                )

    for seam_index, seam in enumerate(_as_list(config.get("runtime_seams"))):
        if not isinstance(seam, dict):
            continue
        if seam.get("type") in UNSUPPORTED_SEAM_TYPES:
            violations.append(
                violation(
                    "UNSUPPORTED_CAPABILITY",
                    f"runtime seam type {seam.get('type')!r} is a Phase-2 capability and fails closed in v1.0",
                    f"/runtime_seams/{seam_index}/type",
                )
            )
        for service_index, service in enumerate(
            _as_list(seam.get("ephemeral_services"))
        ):
            if isinstance(service, dict) and _is_truthy_flag(service.get("sut_requires_superuser")):
                violations.append(
                    violation(
                        "UNSUPPORTED_CAPABILITY",
                        "ephemeral service requires a superuser SUT role; the DB-view seam fails closed",
                        f"/runtime_seams/{seam_index}/ephemeral_services/{service_index}/sut_requires_superuser",
                    )
                )

    unit_tests = config.get("unit_tests")
    if isinstance(unit_tests, dict):
        mutation_gate = unit_tests.get("mutation_gate")
        if isinstance(mutation_gate, dict):
            tool = mutation_gate.get("tool")
            if tool in UNSUPPORTED_MUTATION_TOOLS:
                violations.append(
                    violation(
                        "UNSUPPORTED_CAPABILITY",
                        f"mutation tool {tool!r} is a Phase-2 capability and fails closed in v1.0",
                        "/unit_tests/mutation_gate/tool",
                    )
                )

    return violations
