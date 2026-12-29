"""Modular Governance subpackage: Escalation, Formal UNSAT Solver, RAG, Blind Panel & Notary."""

from __future__ import annotations

from .feasibility import assess_task_feasibility
from .escalation import ESCALATION_EXIT_CODE, EscalationStop, escalate_to_human
from .notary import _resolve_git_tree_hash, notarize_tree_hash
from .panel import VALID_PANEL_VERDICTS, _classification_metrics, calibrate_judges, evaluate_blind_panel
from .rag import (
    CROSS_TASK_LEAKAGE_PATTERNS,
    RULE_DRIFT_PATTERNS,
    build_docs_pack,
    estimate_tokens,
    evaluate_playbook,
    generate_drift_report,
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
