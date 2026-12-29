"""Job 1B Mode (e): Scripted Live CLI / Daemon Invocation (``scripted_live_cli``)."""

from __future__ import annotations

import pathlib
import re
import subprocess
from typing import Any, Mapping, Sequence

from ...yaml_io import canonical_sha256, sha256_bytes, sha256_text
from ..substrate.env_policy import build_scrubbed_env
from ..substrate.rungs import enforce_verified_at_rung
from ..trust import LiveUATError, assert_zero_judge_or_vault_keys
from .causality import measure_cli_uat_rung
from .injection import ModelClassifierFn, scan_prompt_injection
from .replay import ephemeral_pristine_workspace, replay_subprocess_steps_clean

_TRIVIAL_NON_SUT_BINARIES: frozenset[str] = frozenset(
    {"echo", "printf", "true", "false", "cat", "sleep", "env", "pwd", "date"}
)
_INLINE_EVAL_INTERPRETERS: frozenset[str] = frozenset(
    {"python", "python3", "node", "bash", "sh", "zsh", "dash", "perl", "ruby"}
)


def _classify_sut_cli_step(
    argv: Sequence[str],
    run_dir: pathlib.Path,
) -> tuple[str | None, tuple[str, ...], str | None]:
    """Identify the SUT entrypoint and input arguments for a live CLI step.

    Rejects trivial utilities (``echo``/``printf``) and inline one-liners
    (``python -c``, ``bash -c``, ``node -e``).
    """

    if not argv:
        return None, (), "EMPTY_CLI_STEP"
    exe_name = pathlib.Path(argv[0]).name.lower()
    if exe_name in _TRIVIAL_NON_SUT_BINARIES:
        return None, (), f"NON_SUT_TRIVIAL_COMMAND:{exe_name}"

    base_interp = re.sub(r"\d+(?:\.\d+)*$", "", exe_name)
    if exe_name in _INLINE_EVAL_INTERPRETERS or base_interp in {"python", "python3"}:
        if len(argv) < 2:
            return None, (), f"NON_SUT_BARE_INTERPRETER:{exe_name}"
        flag = argv[1]
        if flag in {"-c", "-e", "--eval"}:
            return None, (), f"NON_SUT_INLINE_SNIPPET:{exe_name} {flag}"
        if flag == "-m" and len(argv) >= 3:
            mod_name = str(argv[2]).strip()
            if not mod_name or mod_name in {"builtins", "site", "this", "antigravity"}:
                return None, (), f"NON_SUT_MODULE:{mod_name}"
            return f"{base_interp or exe_name}:-m:{mod_name}", tuple(argv[3:]), None
        script_arg = pathlib.Path(argv[1])
        resolved = script_arg.resolve() if script_arg.is_absolute() else (run_dir / script_arg).resolve()
        if not resolved.is_file():
            return None, (), f"SUT_SCRIPT_NOT_FOUND:{argv[1]}"
        return f"{base_interp or exe_name}:{resolved.name}:{sha256_bytes(resolved.read_bytes())[:16]}", tuple(argv[2:]), None

    prog_path = pathlib.Path(argv[0])
    resolved_bin = str(prog_path.resolve()) if (prog_path.is_absolute() or "/" in argv[0]) else exe_name
    return f"bin:{resolved_bin}", tuple(argv[1:]), None


def run_scripted_live_cli_uat(
    *,
    steps: Sequence[Mapping[str, Any]],
    cwd: str | pathlib.Path,
    declared_rung: str = "mocked_local",
    claimed_rung: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout_seconds: float = 15.0,
    model_classifier: ModelClassifierFn | None = None,
) -> dict[str, Any]:
    """Run live stateful CLI steps against a real SUT entrypoint in an isolated ephemeral copy."""

    if env is not None:
        assert_zero_judge_or_vault_keys(env)
    scrubbed, findings = build_scrubbed_env(source_env=None)
    if findings:
        raise LiveUATError("LIVE_CLI_UNSAFE_ENV", "; ".join(f["detail"] for f in findings))
    assert_zero_judge_or_vault_keys(scrubbed)

    measured_rung = measure_cli_uat_rung(steps)
    honest_rung, rung_failure, _ = enforce_verified_at_rung(
        declared_rung=declared_rung,
        claimed_verified_at=claimed_rung or measured_rung,
        achieved_environment_rung=measured_rung,
    )

    src_cwd = pathlib.Path(cwd)
    transcripts: list[dict[str, Any]] = []
    injection_alerts: list[dict[str, Any]] = []
    non_sut_rejections: list[str] = []
    by_program_inputs: dict[str, set[tuple[str, str]]] = {}
    by_program_outputs: dict[str, set[tuple[int, str, str]]] = {}

    with ephemeral_pristine_workspace(src_cwd, prefix="oracle-cli-run-") as run_dir:
        for idx, step in enumerate(steps, start=1):
            argv = [str(a) for a in step["argv"]]
            stdin_text = str(step.get("stdin", ""))
            prog_key, input_args, rej_reason = _classify_sut_cli_step(argv, run_dir)
            if rej_reason is not None:
                non_sut_rejections.append(f"step {idx}: {rej_reason}")
            proc = subprocess.run(
                argv,
                input=stdin_text,
                cwd=str(run_dir),
                env=scrubbed,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            inj = scan_prompt_injection(
                {"stdout": proc.stdout, "stderr": proc.stderr},
                source=f"scripted_live_cli:{idx}",
                model_classifier=model_classifier,
            )
            if inj["quarantined"]:
                injection_alerts.append(inj)
            rec = {
                "step": idx,
                "program_key": prog_key,
                "sut_step_valid": rej_reason is None,
                "argv_sha256": canonical_sha256(argv),
                "stdin_sha256": sha256_text(stdin_text),
                "exit_code": proc.returncode,
                "stdout_sha256": sha256_text(proc.stdout),
                "stderr_sha256": sha256_text(proc.stderr),
                "prompt_injection_quarantined": inj["quarantined"],
            }
            transcripts.append(rec)
            if prog_key is not None:
                by_program_inputs.setdefault(prog_key, set()).add(
                    (canonical_sha256(list(input_args)), rec["stdin_sha256"])
                )
                by_program_outputs.setdefault(prog_key, set()).add(
                    (rec["exit_code"], rec["stdout_sha256"], rec["stderr_sha256"])
                )

    distinct_inputs = {(t["argv_sha256"], t["stdin_sha256"]) for t in transcripts}
    distinct_outputs = {(t["exit_code"], t["stdout_sha256"], t["stderr_sha256"]) for t in transcripts}
    shared_sut_causal = any(
        len(by_program_inputs[pk]) >= 2 and len(by_program_outputs[pk]) >= 2
        for pk in by_program_inputs
    )
    causal_ok = bool(not non_sut_rejections and shared_sut_causal)

    failed_steps: list[tuple[int, int, str, str]] = []
    for idx, (step, tr) in enumerate(zip(steps, transcripts), start=1):
        exp_rc = step.get("expect_exit_code")
        if exp_rc is not None:
            if int(tr["exit_code"]) != int(exp_rc):
                failed_steps.append(
                    (idx, int(tr["exit_code"]), str(tr["stdout_sha256"]), str(tr["stderr_sha256"]))
                )
        elif int(tr["exit_code"]) != 0:
            failed_steps.append(
                (idx, int(tr["exit_code"]), str(tr["stdout_sha256"]), str(tr["stderr_sha256"]))
            )

    failure_discovered = bool(failed_steps)
    replay_report: dict[str, Any] | None = None
    if failure_discovered:
        first_fail_idx, orig_rc, orig_out_sha, orig_err_sha = failed_steps[0]
        replay_report = replay_subprocess_steps_clean(
            mode="scripted_live_cli",
            src_cwd=src_cwd,
            steps=steps,
            first_fail_index=first_fail_idx,
            original_exit_code=orig_rc,
            original_stdout_sha256=orig_out_sha,
            original_stderr_sha256=orig_err_sha,
            is_containerized=False,
            env=scrubbed,
            default_timeout=timeout_seconds,
            prefix="oracle-cli-replay-",
        )

    evidence = {
        "mode": "scripted_live_cli",
        "pass_authority": False,
        "verdict_authority": "EVIDENCE_ONLY",
        "vault_keys_present": False,
        "judge_keys_present": False,
        "declared_rung": declared_rung,
        "verified_at": honest_rung,
        "rung_failure_class": rung_failure,
        "steps_executed": len(transcripts),
        "distinct_inputs": len(distinct_inputs),
        "distinct_outputs": len(distinct_outputs),
        "non_sut_step_rejections": non_sut_rejections,
        "causal_delta_observed": causal_ok,
        "failure_discovered": failure_discovered,
        "clean_container_replay": replay_report,
        "prompt_injection_alerts": injection_alerts,
        "transcripts": transcripts,
    }
    evidence["evidence_sha256"] = canonical_sha256(evidence)
    return evidence
