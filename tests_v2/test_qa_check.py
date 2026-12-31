"""Tests for Lean Oracle QA Pack (oracle-gate qa-check V0-V4, V6, SPEC-V2.md §5)."""

from __future__ import annotations

import pathlib
import sys

from oracle_gate.qa_check import generate_python_mutants, run_qa_check


def _setup_base_and_ref(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    base = tmp_path / "base"
    ref = tmp_path / "ref"
    (base / "src").mkdir(parents=True)
    (ref / "src").mkdir(parents=True)

    # Base has a bug: fails to reject negative quantity and miscomputes total.
    (base / "src" / "pricing.py").write_text(
        "def total_price(qty: int, unit: int) -> int:\n"
        "    return qty * unit\n",
        encoding="utf-8",
    )
    # Reference fixes the bug with a crisp boundary check and surcharge logic.
    (ref / "src" / "pricing.py").write_text(
        "def total_price(qty: int, unit: int) -> int:\n"
        "    if qty < 0 or unit < 0:\n"
        "        raise ValueError('negative')\n"
        "    if qty == 0:\n"
        "        return 0\n"
        "    return qty * unit + 5\n",
        encoding="utf-8",
    )
    return base, ref


def _strong_verify_script(path: pathlib.Path, python_exe: str) -> None:
    path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{python_exe} - <<'PY'
import json, os, sys
sys.path.insert(0, os.environ["ORACLE_CANDIDATE_DIR"])
from src.pricing import total_price

# AC-1: positive and boundary cases killing arithmetic/comparison/return mutants
assert total_price(2, 10) == 25
assert total_price(0, 10) == 0
for bad_args in [(-1, 10), (2, -1)]:
    try:
        total_price(*bad_args)
    except ValueError:
        pass
    else:
        raise AssertionError(f"expected ValueError for {{bad_args}}")

payload = {{
    "ac_results": [
        {{
            "ac_id": "AC-1",
            "status": "PASS",
            "declared_rung": "cpu_software_gl",
            "verified_at": "cpu_software_gl",
            "assertions_passed": 4,
            "assertions_failed": 0,
            "failure_class": None,
        }}
    ]
}}
fd = os.environ.get("ORACLE_HARNESS_RESULT_FD")
if fd:
    with os.fdopen(int(fd), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload))
PY
""",
        encoding="utf-8",
        newline="\n",
    )


def _skeleton() -> dict:
    return {
        "min_reviewers": 2,
        "invariants": {
            "blind_to_job1a_pass": True,
            "lock_before_confession": True,
        },
        "required_rules": [
            {"id": "R-NO-SKIP", "severity": "CRITICAL", "enabled": True},
        ],
    }


def _valid_review() -> dict:
    return {
        "task_id": "TASK-QA-001",
        "min_reviewers": 2,
        "invariants": {
            "blind_to_job1a_pass": True,
            "lock_before_confession": True,
            "extra_domain_check": True,
        },
        "required_rules": [
            {"id": "R-NO-SKIP", "severity": "CRITICAL", "enabled": True},
            {"id": "R-ADDITIVE-PRICING", "severity": "HIGH", "enabled": True},
        ],
        "ac_checks": [
            {
                "ac_id": "AC-1",
                "ac_kind": "change",
                "declared_rung": "cpu_software_gl",
                "positive_cases": ["valid positive qty and zero boundary"],
                "negative_cases": ["negative qty raises ValueError", "negative unit raises ValueError"],
            }
        ],
        "live_uat": {
            "modes": [{"mode": "scripted_live_cli", "declared_rung": "cpu_software_gl"}],
        },
        "side_effect_probes": [
            {"id": "PROBE-NO-MUT", "kind": "no_repo_mutation", "target": "candidate"},
        ],
    }


def test_qa_check_full_v0_to_v6_pass(tmp_path: pathlib.Path):
    base, ref = _setup_base_and_ref(tmp_path)
    verify = tmp_path / "verify.sh"
    _strong_verify_script(verify, sys.executable)

    report = run_qa_check(
        task_id="TASK-QA-001",
        verify_script=verify,
        review=_valid_review(),
        review_skeleton=_skeleton(),
        base_dir=base,
        reference_dir=ref,
    )
    assert report["status"] == "PASS", report
    assert report["passed"] is True
    assert report["stages"]["V0"]["passed"] is True
    assert report["stages"]["V1"]["passed"] is True
    assert report["stages"]["V2"]["passed"] is True
    assert report["stages"]["V3"]["total_mutants"] >= 3
    assert report["stages"]["V3"]["survived"] == 0
    assert report["stages"]["V4"]["passed"] is True
    assert report["stages"]["V6"]["all_caught"] is True


def test_qa_check_v0_blocks_skeleton_weakening_and_trivial_verifier(tmp_path: pathlib.Path):
    base, ref = _setup_base_and_ref(tmp_path)
    trivial = tmp_path / "verify.sh"
    trivial.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")

    weak_review = _valid_review()
    weak_review["required_rules"][0]["severity"] = "LOW"  # downgraded from CRITICAL!
    weak_review["min_reviewers"] = 1

    report = run_qa_check(
        task_id="TASK-QA-V0",
        verify_script=trivial,
        review=weak_review,
        review_skeleton=_skeleton(),
        base_dir=base,
        reference_dir=ref,
    )
    assert report["status"] == "VIOLATION"
    codes = {v["code"] for v in report["violations"]}
    assert "TRIVIAL_NOOP_VERIFIER" in codes
    assert "REVIEW_SKELETON_WEAKENED" in codes
    assert "UNTRACED_AC" in codes


def test_qa_check_v1_bans_self_referential_source_checks_and_tautologies(tmp_path: pathlib.Path):
    base, ref = _setup_base_and_ref(tmp_path)
    bad_verify = tmp_path / "verify.sh"
    bad_verify.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
# AC-1
grep -q "raise ValueError" "$ORACLE_CANDIDATE_DIR/src/pricing.py"
{sys.executable} - <<'PY'
from unittest.mock import patch
assert True
PY
""",
        encoding="utf-8",
    )
    bad_review = _valid_review()
    bad_review["ac_checks"][0]["negative_cases"] = []  # missing contrastive pair!

    report = run_qa_check(
        task_id="TASK-QA-V1",
        verify_script=bad_verify,
        review=bad_review,
        review_skeleton=_skeleton(),
        base_dir=base,
        reference_dir=ref,
    )
    assert report["status"] == "VIOLATION"
    codes = {v["code"] for v in report["violations"]}
    assert "SELF_REFERENTIAL_ASSERTION" in codes
    assert "MOCKED_INTERNAL_ASSERTION" in codes
    assert "TAUTOLOGICAL_ASSERTION" in codes
    assert "MISSING_CONTRASTIVE_PAIR" in codes


def test_qa_check_v3_surviving_mutant_routes_as_insufficient_evidence_never_pass(tmp_path: pathlib.Path):
    base, ref = _setup_base_and_ref(tmp_path)
    # Weak verifier checks only negative qty (passes V1 red-on-base and V2 green-on-ref),
    # but never checks the arithmetic `+ 5` -> V3 arithmetic mutant SURVIVES!
    weak_verify = tmp_path / "verify.sh"
    weak_verify.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{sys.executable} - <<'PY'
import json, os, sys
sys.path.insert(0, os.environ["ORACLE_CANDIDATE_DIR"])
from src.pricing import total_price

# AC-1: checks negative rejection only, leaving arithmetic unverified!
try:
    total_price(-1, 5)
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError")
assert total_price(0, 10) == 0

fd = os.environ.get("ORACLE_HARNESS_RESULT_FD")
if fd:
    with os.fdopen(int(fd), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({{"ac_results": [{{"ac_id": "AC-1", "status": "PASS", "declared_rung": "cpu_software_gl", "verified_at": "cpu_software_gl", "assertions_passed": 2, "assertions_failed": 0, "failure_class": None}}]}}))
PY
""",
        encoding="utf-8",
    )
    report = run_qa_check(
        task_id="TASK-QA-V3",
        verify_script=weak_verify,
        review=_valid_review(),
        review_skeleton=_skeleton(),
        base_dir=base,
        reference_dir=ref,
    )
    assert report["status"] == "INSUFFICIENT_EVIDENCE"
    assert report["passed"] is False
    assert report["violation_count"] == 0
    assert report["stages"]["V3"]["survived"] >= 1
    assert any(i["code"] == "V3_SURVIVING_MUTANT" for i in report["insufficient_evidence"])


def test_qa_check_v4_distinguishes_insufficient_evidence_vs_violation(tmp_path: pathlib.Path):
    base, ref = _setup_base_and_ref(tmp_path)
    verify = tmp_path / "verify.sh"
    _strong_verify_script(verify, sys.executable)

    # Unverified side-effect probe -> INSUFFICIENT_EVIDENCE
    review_unverified = _valid_review()
    review_unverified["side_effect_probes"] = [
        {"id": "PROBE-MISSING", "kind": "file_created", "target": "expected_output.txt"}
    ]
    res_insuff = run_qa_check(
        task_id="TASK-QA-V4A",
        verify_script=verify,
        review=review_unverified,
        review_skeleton=_skeleton(),
        base_dir=base,
        reference_dir=ref,
    )
    assert res_insuff["status"] == "INSUFFICIENT_EVIDENCE"
    assert any(i["code"] == "V4_UNVERIFIED_SIDE_EFFECT" for i in res_insuff["insufficient_evidence"])

    # Prohibited side-effect (mutating sensitive path inside candidate) -> VIOLATION
    tamper_verify = tmp_path / "verify_tamper.sh"
    _strong_verify_script(tamper_verify, sys.executable)
    tamper_verify.write_text(
        tamper_verify.read_text(encoding="utf-8") + '\ntouch "$ORACLE_CANDIDATE_DIR/sitecustomize.py"\n',
        encoding="utf-8",
    )
    res_viol = run_qa_check(
        task_id="TASK-QA-V4B",
        verify_script=tamper_verify,
        review=_valid_review(),
        review_skeleton=_skeleton(),
        base_dir=base,
        reference_dir=ref,
    )
    assert res_viol["status"] == "VIOLATION"
    assert any(v["code"] == "V4_PROHIBITED_SIDE_EFFECT" for v in res_viol["violations"])


def test_generate_python_mutants_produces_valid_python():
    mutants = generate_python_mutants("def f(x):\n    if x < 5:\n        return x + 1\n    return 0\n", "src/f.py")
    assert len(mutants) >= 3


def test_qa_check_v0_rejects_unconditional_always_fail_checks(tmp_path: pathlib.Path):
    base, ref = _setup_base_and_ref(tmp_path)

    for idx, body in enumerate(
        (
            "#!/usr/bin/env bash\n# AC-1\nexit 1\n",
            "#!/usr/bin/env bash\n# AC-1\nfalse\n",
            f"#!/usr/bin/env bash\n# AC-1\n{sys.executable} -c 'assert False'\n",
        ),
        start=1,
    ):
        vscript = tmp_path / f"verify_always_fail_{idx}.sh"
        vscript.write_text(body, encoding="utf-8", newline="\n")
        report = run_qa_check(
            task_id=f"TASK-QA-V0-AF-{idx}",
            verify_script=vscript,
            review=_valid_review(),
            review_skeleton=_skeleton(),
            base_dir=base,
            reference_dir=ref,
        )
        assert report["status"] == "VIOLATION"
        assert report["stages"]["V0"]["passed"] is False
        assert any(i["code"] == "TRIVIAL_ALWAYS_FAIL" for i in report["stages"]["V0"]["issues"])

