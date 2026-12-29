"""Unified Lean Oracle QA Pack subpackage (V0 -> V1 -> V2 -> V3 -> V4 -> V6 + Contrastive)."""

from __future__ import annotations

from .common import QAInputMode, SEVERITY_ORDER, _build_qa_report, _changed_lines_by_file, _changed_python_files, _changed_source_files, _issue
from .contrastive import ENGINE_MIN_V4_KILL_RATIO, run_contrastive_mutant_check
from .pipeline import _extract_contract_acs, _prepare_wire_qa_inputs, run_qa_check, run_v2_wire_qa_check
from .v0_v1_v2 import (
    MOCKED_INTERNAL_PATTERNS,
    SELF_REFERENTIAL_PATTERNS,
    TAUTOLOGY_PATTERNS,
    run_v0_trivial_sweep,
    run_v1_static_and_red_on_base,
    run_v2_green_on_reference,
)
from .v3_mutants import (
    _classify_v3_mutant_result,
    _generate_side_effect_drop_mutants,
    _generate_text_mutants_for_non_python,
    generate_python_mutants,
    run_v3_mutant_harness,
)
from .v4_side_effects import _script_directly_writes_target, run_v4_side_effect_probes
from .v6_verifier_mutation import (
    _generate_python_assert_mutations,
    _generate_verifier_assertion_mutations,
    _inject_forced_exit_1,
    _invert_first_python_assert,
    _mutate_invoked_test_suite_assertion,
    _mutate_invoked_test_suite_assertions,
    _mutate_verifier_assertion,
    run_v6_verifier_mutation,
)

__all__ = [
    "ENGINE_MIN_V4_KILL_RATIO",
    "MOCKED_INTERNAL_PATTERNS",
    "QAInputMode",
    "SELF_REFERENTIAL_PATTERNS",
    "SEVERITY_ORDER",
    "TAUTOLOGY_PATTERNS",
    "_build_qa_report",
    "_changed_lines_by_file",
    "_changed_python_files",
    "_changed_source_files",
    "_classify_v3_mutant_result",
    "_extract_contract_acs",
    "_generate_python_assert_mutations",
    "_generate_side_effect_drop_mutants",
    "_generate_text_mutants_for_non_python",
    "_generate_verifier_assertion_mutations",
    "_inject_forced_exit_1",
    "_invert_first_python_assert",
    "_issue",
    "_mutate_invoked_test_suite_assertion",
    "_mutate_invoked_test_suite_assertions",
    "_mutate_verifier_assertion",
    "_prepare_wire_qa_inputs",
    "_script_directly_writes_target",
    "generate_python_mutants",
    "run_contrastive_mutant_check",
    "run_qa_check",
    "run_v0_trivial_sweep",
    "run_v1_static_and_red_on_base",
    "run_v2_green_on_reference",
    "run_v2_wire_qa_check",
    "run_v3_mutant_harness",
    "run_v4_side_effect_probes",
    "run_v6_verifier_mutation",
]
