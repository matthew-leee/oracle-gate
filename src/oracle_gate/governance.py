"""Backwards-compatible public facade for Governance (re-exports ``v2.governance``)."""

from __future__ import annotations

from .v2.governance import (
    CROSS_TASK_LEAKAGE_PATTERNS,
    ESCALATION_EXIT_CODE,
    EscalationStop,
    RULE_DRIFT_PATTERNS,
    VALID_PANEL_VERDICTS,
    _classification_metrics,
    _resolve_git_tree_hash,
    assess_task_feasibility,
    build_docs_pack,
    calibrate_judges,
    escalate_to_human,
    estimate_tokens,
    evaluate_blind_panel,
    evaluate_playbook,
    generate_drift_report,
    notarize_tree_hash,
    scan_contagion,
    verify_docs_pack,
)

__all__ = [
    "CROSS_TASK_LEAKAGE_PATTERNS",
    "ESCALATION_EXIT_CODE",
    "EscalationStop",
    "RULE_DRIFT_PATTERNS",
    "VALID_PANEL_VERDICTS",
    "_classification_metrics",
    "_resolve_git_tree_hash",
    "assess_task_feasibility",
    "build_docs_pack",
    "calibrate_judges",
    "escalate_to_human",
    "estimate_tokens",
    "evaluate_blind_panel",
    "evaluate_playbook",
    "generate_drift_report",
    "notarize_tree_hash",
    "scan_contagion",
    "verify_docs_pack",
]
