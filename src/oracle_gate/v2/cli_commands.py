"""V2 Click CLI Commands registered cleanly onto ``oracle_gate.cli:cli``.

All trust-boundary enforcement for ``live-uat`` delegates directly to
``TrustedOperatorContext.from_cli`` + ``execute_live_uat_spec`` (zero inline
450-line manifest dict parsing in the CLI layer).
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import Any

import click

from ..yaml_io import StrictLoadError, dump_json, load_structured_file
from .governance import (
    ESCALATION_EXIT_CODE,
    build_docs_pack,
    calibrate_judges,
    escalate_to_human,
    evaluate_playbook,
    generate_drift_report,
    notarize_tree_hash,
    run_escalation_mcp_stdio,
    scan_contagion,
)
from .journal import (
    HostJournal,
    JournalError,
    JournalSocketDaemon,
    push_journal_to_dropbox,
    send_journal_socket_request,
    verify_journal,
    write_journal_keypair,
)
from .live_uat import (
    execute_live_uat_spec,
    run_job1b_container_a,
    run_job1b_container_b,
)
from .qa import run_qa_check
from .substrate import (
    EStrictError,
    _collect_conftest_hashes,
    e_strict_passed,
    run_e_strict,
)
from .trust import LiveUATError, TrustedOperatorContext, assert_zero_judge_or_vault_keys


def _exit_fail(message: str, code: int = 1) -> None:
    click.echo(message, err=True)
    raise click.exceptions.Exit(code)


def _load(path: str, label: str) -> Any:
    try:
        return load_structured_file(path)
    except (OSError, StrictLoadError) as exc:
        _exit_fail(f"error: failed to load {label} {path!r}: {exc}")


def _write_text(path: str | pathlib.Path, content: str) -> None:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")


def register_v2_commands(cli: click.Group) -> None:
    """Attach all v2 CLI commands to the root ``oracle-gate`` Click group."""

    @cli.command("qa-check")
    @click.option("--task-id", "task_id", required=True, help="Task identifier.")
    @click.option("--verify", "verify_path", required=True, help="Path to Examiner verify.sh.")
    @click.option("--review", "review_path", required=True, help="Path to Examiner review.yaml.")
    @click.option("--skeleton", "skeleton_path", required=True, help="Required Owner review-skeleton.yaml.")
    @click.option("--base-dir", "base_dir", required=True, help="Base repository directory (for V1 Red-on-Base).")
    @click.option("--ref-dir", "ref_dir", required=True, help="Reference implementation directory (for V2-V4, V6).")
    @click.option(
        "--profile",
        "runner_profile",
        type=click.Choice(["hosted_cpu", "private_gpu", "gvisor_sandbox"]),
        default="hosted_cpu",
        show_default=True,
    )
    @click.option("--mutant-dir", "mutant_dirs", multiple=True, help="Optional explicit V3 mutant directories.")
    @click.option("--max-auto-mutants", "max_auto_mutants", type=int, default=6, show_default=True)
    @click.option("--extra-path", "extra_paths", multiple=True, help="Extra trusted bin directories for PATH.")
    @click.option("--container-image", "container_image", default=None, help="Optional OCI container image for isolated verify.sh execution (also honors review.yaml e_strict_container_image).")
    @click.option("--container-runtime", "container_runtime", default="docker", show_default=True, help="OCI container runtime binary when --container-image is set.")
    @click.option("--require-container", "require_container", is_flag=True, default=False, help="Refuse uncontainerized host subprocess execution; require --container-image or review.yaml e_strict_container_image.")
    @click.option("--require-structured-results", "require_structured_results", is_flag=True, default=False, help="Reject exit-code-only PASS without structured per-AC results via $ORACLE_HARNESS_RESULT_FD.")
    @click.option("--timeout", "timeout_seconds", type=int, default=60, show_default=True)
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def qa_check_command(
        task_id: str,
        verify_path: str,
        review_path: str,
        skeleton_path: str,
        base_dir: str,
        ref_dir: str,
        runner_profile: str,
        mutant_dirs: tuple[str, ...],
        max_auto_mutants: int,
        extra_paths: tuple[str, ...],
        container_image: str | None,
        container_runtime: str,
        require_container: bool,
        require_structured_results: bool,
        timeout_seconds: int,
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Run Lean Oracle QA Pack (V0-V4, V6) on verify.sh + review.yaml."""

        review = _load(review_path, "review")
        if not isinstance(review, dict):
            _exit_fail("error: review.yaml must be a mapping")
        skeleton = _load(skeleton_path, "review-skeleton")
        if not isinstance(skeleton, dict):
            _exit_fail("error: review-skeleton.yaml must be a mapping")

        try:
            report = run_qa_check(
                task_id=task_id,
                verify_script=verify_path,
                review=review,
                base_dir=base_dir,
                reference_dir=ref_dir,
                review_skeleton=skeleton,
                runner_profile=runner_profile,
                explicit_mutant_dirs=mutant_dirs,
                max_auto_mutants=max_auto_mutants,
                extra_path_entries=extra_paths,
                container_image=container_image,
                container_runtime=container_runtime,
                require_container=require_container,
                require_structured_results=require_structured_results,
                timeout_seconds=timeout_seconds,
                out_path=out_path,
            )
        except (EStrictError, ValueError) as exc:
            _exit_fail(f"error: {exc}")
        if as_json:
            click.echo(dump_json(report), nl=False)
        else:
            for item in report["violations"]:
                click.echo(f"VIOLATION [{item['stage']}] {item['code']}: {item['message']}")
            for item in report["insufficient_evidence"]:
                click.echo(f"INSUFFICIENT_EVIDENCE [{item['stage']}] {item['code']}: {item['message']}")
            if report["passed"]:
                click.echo("OK qa-check passed (V0-V4, V6)")
        if report["status"] == "VIOLATION":
            raise click.exceptions.Exit(1)
        if report["status"] == "INSUFFICIENT_EVIDENCE":
            raise click.exceptions.Exit(2)

    @cli.command("pack-docs")
    @click.option("--source", "sources", multiple=True, required=True, help="Approved local doc file or directory.")
    @click.option("--root", "root_dir", default=None, help="Root directory for deterministic relative paths.")
    @click.option("--max-tokens", "max_tokens", type=int, default=16000, show_default=True)
    @click.option("--truncate", is_flag=True, default=False, help="Deterministically truncate on token cap.")
    @click.option("--exclude", "excludes", multiple=True, help="Gitwildmatch glob or path to exclude (repeatable).")
    @click.option("--out-manifest", "out_manifest", default=None)
    @click.option("--out-bundle", "out_bundle", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def pack_docs_command(
        sources: tuple[str, ...],
        root_dir: str | None,
        max_tokens: int,
        truncate: bool,
        excludes: tuple[str, ...],
        out_manifest: str | None,
        out_bundle: str | None,
        as_json: bool,
    ) -> None:
        """Build deterministic, SHA-256-pinned, token-capped Builder Docs Pack."""

        try:
            manifest = build_docs_pack(
                sources,
                root_dir=root_dir,
                max_tokens=max_tokens,
                truncate=truncate,
                exclude=excludes,
                out_manifest=out_manifest,
                out_bundle=out_bundle,
            )
        except (OSError, ValueError) as exc:
            _exit_fail(f"error: {exc}")
        if manifest.get("truncated"):
            for warn in manifest.get("warnings") or ["DOCS_PACK_TRUNCATED: docs pack was truncated to fit max_tokens"]:
                click.echo(f"WARNING: {warn}", err=True)
        if as_json:
            click.echo(dump_json(manifest), nl=False)
        else:
            trunc_note = ", truncated=True" if manifest.get("truncated") else ""
            click.echo(
                f"OK docs pack built ({len(manifest['entries'])} files, "
                f"{manifest['total_tokens']}/{manifest['max_tokens']} tokens{trunc_note}, "
                f"sha256={manifest['pack_sha256'][:16]}...)"
            )

    @cli.command("calibrate-judges")
    @click.option("--dataset", "dataset_path", default=None, help="YAML/JSON with 'train' and 'holdout' lists.")
    @click.option("--train", "train_path", default=None, help="Separate train cases YAML/JSON.")
    @click.option("--holdout", "holdout_path", default=None, help="Separate holdout cases YAML/JSON.")
    @click.option("--min-holdout-f1", "min_f1", type=float, default=0.85, show_default=True)
    @click.option("--max-false-approve", "max_fa", type=float, default=0.10, show_default=True)
    @click.option("--max-instability", "max_instability", type=float, default=0.05, show_default=True)
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def calibrate_judges_command(
        dataset_path: str | None,
        train_path: str | None,
        holdout_path: str | None,
        min_f1: float,
        max_fa: float,
        max_instability: float,
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Calibrate Job 2 blind Reviewer panel on a 20/10 train/holdout split."""

        if dataset_path:
            data = _load(dataset_path, "calibration dataset")
            if not isinstance(data, dict):
                _exit_fail("error: calibration dataset must be a mapping with 'train' and 'holdout'")
            train_cases = data.get("train") or []
            holdout_cases = data.get("holdout") or []
        elif train_path and holdout_path:
            train_cases = _load(train_path, "train split")
            holdout_cases = _load(holdout_path, "holdout split")
        else:
            _exit_fail("error: provide --dataset or both --train and --holdout")

        if not isinstance(train_cases, list) or not isinstance(holdout_cases, list):
            _exit_fail("error: train and holdout splits must be lists")

        report = calibrate_judges(
            train_cases=train_cases,
            holdout_cases=holdout_cases,
            min_holdout_f1=min_f1,
            max_holdout_false_approve_rate=max_fa,
            max_instability_rate=max_instability,
            out_path=out_path,
        )
        if as_json:
            click.echo(dump_json(report), nl=False)
        else:
            for item in report["violations"]:
                click.echo(f"FAIL {item['code']}: {item['message']}")
            if report["promoted"]:
                click.echo(
                    f"OK judges calibrated (holdout F1={report['holdout_metrics']['f1']}, "
                    f"FA={report['holdout_metrics']['false_approve_rate']})"
                )
        if not report["promoted"]:
            raise click.exceptions.Exit(1)

    @cli.command("playbook-test")
    @click.option("--cards", "cards_path", required=True, help="RAG B playbook cards YAML/JSON.")
    @click.option("--ablation", "ablation_path", required=True, help="Holdout ablation results YAML/JSON.")
    @click.option("--now", "now_utc", default=None, help="Optional fixed ISO-8601 UTC timestamp.")
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def playbook_test_command(
        cards_path: str,
        ablation_path: str,
        now_utc: str | None,
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Evaluate RAG B cards (<=40, <=90d TTL) via holdout ablation."""

        raw_cards = _load(cards_path, "playbook cards")
        cards = raw_cards.get("cards", []) if isinstance(raw_cards, dict) else raw_cards
        raw_ablation = _load(ablation_path, "holdout ablation")
        ablation = raw_ablation.get("tasks", []) if isinstance(raw_ablation, dict) else raw_ablation
        if not isinstance(cards, list) or not isinstance(ablation, list):
            _exit_fail("error: cards and ablation must be lists")

        report = evaluate_playbook(cards=cards, holdout_ablation=ablation, now_utc=now_utc, out_path=out_path)
        if as_json:
            click.echo(dump_json(report), nl=False)
        else:
            for item in report["violations"]:
                click.echo(f"FAIL {item['code']}: {item['message']}")
            if report["approved"]:
                click.echo(
                    f"OK playbook approved ({report['card_count']}/40 cards, "
                    f"lift={report['ablation']['lift']:+.4f}, regressions=0)"
                )
        if not report["approved"]:
            raise click.exceptions.Exit(1)

    @cli.command("scan-contagion")
    @click.option("--cards", "cards_path", default=None, help="Optional RAG B cards YAML/JSON.")
    @click.option("--prompt", "prompt_paths", multiple=True, help="Prompt text file(s) to scan.")
    @click.option("--artifact", "artifact_paths", multiple=True, help="Job 1B/Job 2 JSON/YAML artifact(s).")
    @click.option("--forbidden-term", "forbidden_terms", multiple=True, help="Extra canary/leakage terms.")
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def scan_contagion_command(
        cards_path: str | None,
        prompt_paths: tuple[str, ...],
        artifact_paths: tuple[str, ...],
        forbidden_terms: tuple[str, ...],
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Audit RAG B cards, prompts, and Job 1B/2 artifacts for contagion & drift."""

        cards: list[Any] = []
        if cards_path:
            loaded = _load(cards_path, "playbook cards")
            cards = loaded.get("cards", []) if isinstance(loaded, dict) else loaded
            if not isinstance(cards, list):
                _exit_fail("error: cards must be a list")

        prompts: dict[str, str] = {}
        for p in prompt_paths:
            try:
                prompts[pathlib.Path(p).name] = pathlib.Path(p).read_text(encoding="utf-8")
            except OSError as exc:
                _exit_fail(f"error: could not read prompt {p!r}: {exc}")

        artifacts: dict[str, Any] = {pathlib.Path(p).name: _load(p, "artifact") for p in artifact_paths}
        report = scan_contagion(
            cards=cards, prompts=prompts, artifacts=artifacts, forbidden_terms=forbidden_terms, out_path=out_path
        )
        if as_json:
            click.echo(dump_json(report), nl=False)
        else:
            for item in report["findings"]:
                click.echo(f"FAIL {item['category']} ({item['rule']}) [{item['source']}]")
            if report["clean"]:
                click.echo("OK contagion scan clean")
        if not report["clean"]:
            raise click.exceptions.Exit(1)

    @cli.command("drift-report")
    @click.option("--runs", "runs_path", required=True, help="Historical run summaries YAML/JSON.")
    @click.option("--cards", "cards_path", default=None, help="Optional RAG B cards YAML/JSON.")
    @click.option("--now", "now_utc", default=None)
    @click.option("--strict", is_flag=True, default=False, help="Exit non-zero on WARNING as well as CRITICAL_DRIFT.")
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def drift_report_command(
        runs_path: str,
        cards_path: str | None,
        now_utc: str | None,
        strict: bool,
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Emit longitudinal verification drift & risk-tier audit report."""

        raw_runs = _load(runs_path, "runs")
        runs = raw_runs.get("runs", []) if isinstance(raw_runs, dict) else raw_runs
        if not isinstance(runs, list):
            _exit_fail("error: runs must be a list")

        cards: list[Any] = []
        if cards_path:
            loaded = _load(cards_path, "cards")
            cards = loaded.get("cards", []) if isinstance(loaded, dict) else loaded
            if not isinstance(cards, list):
                _exit_fail("error: cards must be a list")

        report = generate_drift_report(runs=runs, cards=cards, now_utc=now_utc, out_path=out_path)
        if as_json:
            click.echo(dump_json(report), nl=False)
        else:
            for alert in report["alerts"]:
                click.echo(f"{alert['severity']} {alert['code']}: {alert['message']}")
            click.echo(f"STATUS {report['status']} ({report['runs_analyzed']} runs)")
        if report["status"] == "CRITICAL_DRIFT" or (strict and report["status"] == "WARNING"):
            raise click.exceptions.Exit(1)

    @cli.command("escalate")
    @click.option("--task-id", "task_id", required=True)
    @click.option("--blocker", "blocker", required=True)
    @click.option("--progress", "progress", required=True)
    @click.option("--verification-status", "verification_status", required=True)
    @click.option("--journal", "journal_path", default=None, help="Optional host journal file to freeze.")
    @click.option("--journal-private-key-file", "journal_private_key_file", default=None, help="Host-only Ed25519 private key file for journal freeze & signed packet.")
    @click.option("--journal-key", "journal_key", default=None, help="Legacy HMAC journal key (mutually exclusive with Ed25519 / socket).")
    @click.option("--journal-socket", "journal_socket", default=None, help="Host UNIX socket path (freezes journal & signs packet without giving Builder private key access).")
    @click.option("--exit-code-2", "exit_code_2", is_flag=True, default=False, help="Exit with ESCALATION_EXIT_CODE (2) auto-stop signal instead of 0.")
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def escalate_command(
        task_id: str,
        blocker: str,
        progress: str,
        verification_status: str,
        journal_path: str | None,
        journal_private_key_file: str | None,
        journal_key: str | None,
        journal_socket: str | None,
        exit_code_2: bool,
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Auto-stopping escalate_to_human: freezes journal & emits signed packet (zero penalty; pass --exit-code-2 for exit 2 auto-stop)."""

        if journal_socket and (journal_path or journal_private_key_file or journal_key):
            _exit_fail("error: --journal-socket cannot be combined with direct --journal or signing keys")
        journal_obj: HostJournal | None = None
        if journal_path:
            if not journal_private_key_file and not journal_key:
                _exit_fail("error: --journal requires --journal-private-key-file (Ed25519) or --journal-key (HMAC)")
            try:
                journal_obj = HostJournal(
                    journal_path,
                    task_id=task_id,
                    secret_key=journal_key,
                    private_key_file=journal_private_key_file,
                )
            except (JournalError, OSError) as exc:
                _exit_fail(f"error: {exc}")
        try:
            packet = escalate_to_human(
                blocker=blocker,
                progress=progress,
                verification_status=verification_status,
                task_id=task_id,
                journal=journal_obj,
                journal_socket=journal_socket,
                signing_private_key_file=journal_private_key_file if journal_obj is None else None,
                out_path=out_path,
                raise_stop=False,
            )
        except (ValueError, JournalError, OSError) as exc:
            _exit_fail(f"error: {exc}")
        if as_json:
            click.echo(dump_json(packet), nl=False)
        else:
            click.echo(
                f"ESCALATED task={task_id} penalty=0 terminated=True "
                f"journal_frozen={packet['journal_frozen']}"
            )
        if exit_code_2:
            raise click.exceptions.Exit(ESCALATION_EXIT_CODE)

    @cli.command("escalate-mcp")
    @click.option("--task-id", "task_id", default="UNSPECIFIED", show_default=True)
    @click.option("--journal", "journal_path", default=None, help="Optional host journal path.")
    @click.option("--journal-private-key-file", "journal_private_key_file", default=None, help="Host-only Ed25519 private key file.")
    @click.option("--journal-socket", "journal_socket", default=None, help="Host UNIX socket path for zero-key Builder escalation.")
    @click.option("--out", "out_path", default=None, help="Optional output file path for emitted escalation packet.")
    def escalate_mcp_command(
        task_id: str,
        journal_path: str | None,
        journal_private_key_file: str | None,
        journal_socket: str | None,
        out_path: str | None,
    ) -> None:
        """Run minimal stdio MCP server exposing escalate_to_human (exits 2 on escalation)."""

        if journal_socket and (journal_path or journal_private_key_file):
            _exit_fail("error: --journal-socket cannot be combined with --journal or --journal-private-key-file")
        journal_obj: HostJournal | None = None
        if journal_path:
            try:
                journal_obj = HostJournal(
                    journal_path,
                    task_id=task_id,
                    private_key_file=journal_private_key_file,
                )
            except (JournalError, OSError) as exc:
                _exit_fail(f"error: {exc}")
        rc = run_escalation_mcp_stdio(
            task_id=task_id,
            journal=journal_obj,
            journal_socket=journal_socket,
            signing_private_key_file=journal_private_key_file if journal_obj is None else None,
            out_path=out_path,
        )
        if rc != 0:
            raise click.exceptions.Exit(rc)

    @cli.command("e-strict")
    @click.option("--task-id", "task_id", required=True)
    @click.option("--candidate", "candidate_dir", required=True)
    @click.option("--verify", "verify_script", required=True)
    @click.option("--declared-rung", "declared_rung", default="cpu_software_gl", show_default=True)
    @click.option(
        "--profile",
        "runner_profile",
        type=click.Choice(["hosted_cpu", "private_gpu", "gvisor_sandbox"]),
        default="hosted_cpu",
        show_default=True,
    )
    @click.option("--caller-env", "caller_env_path", default=None, help="JSON/YAML mapping of caller environment to audit (defaults to ambient os.environ).")
    @click.option("--expected-conftest-hashes", "expected_conftest_hashes_path", default=None, help="Required (or pass --base-dir): JSON/YAML mapping of allowed {relpath: sha256} for base conftest.py files.")
    @click.option("--base-dir", "base_dir", default=None, help="Base repository directory used to compute pinned conftest.py SHA-256 hashes.")
    @click.option("--approved-pytest-plugins", "approved_pytest_plugins", multiple=True, help="Explicitly approved pytest11 plugin name(s).")
    @click.option("--site-packages-dir", "site_packages_dirs", multiple=True, help="Site-packages directory to audit for .pth / editable installs.")
    @click.option("--container-image", "container_image", default=None, help="Optional OCI container image for isolated verify.sh execution.")
    @click.option("--container-runtime", "container_runtime", default="docker", show_default=True, help="OCI container runtime binary when --container-image is set.")
    @click.option("--require-container", "require_container", is_flag=True, default=False, help="Refuse uncontainerized host subprocess execution; require --container-image.")
    @click.option("--require-structured-results", "require_structured_results", is_flag=True, default=False, help="Reject exit-code-only PASS without structured per-AC results.")
    @click.option("--ac-id", "ac_ids", multiple=True)
    @click.option("--extra-path", "extra_paths", multiple=True)
    @click.option("--timeout", "timeout_seconds", type=int, default=120, show_default=True)
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def e_strict_command(
        task_id: str,
        candidate_dir: str,
        verify_script: str,
        declared_rung: str,
        runner_profile: str,
        caller_env_path: str | None,
        expected_conftest_hashes_path: str | None,
        base_dir: str | None,
        approved_pytest_plugins: tuple[str, ...],
        site_packages_dirs: tuple[str, ...],
        container_image: str | None,
        container_runtime: str,
        require_container: bool,
        require_structured_results: bool,
        ac_ids: tuple[str, ...],
        extra_paths: tuple[str, ...],
        timeout_seconds: int,
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Run Job 1A deterministic E_strict verifier outside candidate code."""

        if not expected_conftest_hashes_path and not base_dir:
            _exit_fail(
                "error: --expected-conftest-hashes or --base-dir is required to pin base conftest.py hashes (fail-closed)"
            )

        if caller_env_path:
            raw_env = _load(caller_env_path, "caller-env")
            if not isinstance(raw_env, dict):
                _exit_fail("error: --caller-env must be a JSON/YAML mapping")
            caller_env = {str(k): str(v) for k, v in raw_env.items()}
        else:
            caller_env = dict(os.environ)

        if expected_conftest_hashes_path:
            raw_hashes = _load(expected_conftest_hashes_path, "expected-conftest-hashes")
            if not isinstance(raw_hashes, dict):
                _exit_fail("error: --expected-conftest-hashes must be a JSON/YAML mapping")
            expected_conftest_hashes = {str(k): str(v) for k, v in raw_hashes.items()}
        else:
            assert base_dir is not None
            base_path = pathlib.Path(base_dir)
            if not base_path.is_dir():
                _exit_fail(f"error: --base-dir {base_dir!r} does not exist")
            try:
                expected_conftest_hashes = _collect_conftest_hashes(base_path)
            except EStrictError as exc:
                _exit_fail(f"error: {exc}")

        approved_plugins = [
            part.strip()
            for item in approved_pytest_plugins
            for part in str(item).split(",")
            if part.strip()
        ]
        try:
            result = run_e_strict(
                task_id=task_id,
                candidate_dir=candidate_dir,
                verify_script=verify_script,
                declared_rung=declared_rung,
                runner_profile=runner_profile,
                caller_env=caller_env,
                extra_path_entries=extra_paths,
                site_packages_dirs=site_packages_dirs,
                approved_pytest_plugins=approved_plugins,
                expected_conftest_hashes=expected_conftest_hashes,
                expected_ac_ids=ac_ids,
                timeout_seconds=timeout_seconds,
                container_image=container_image,
                container_runtime=container_runtime,
                require_container=require_container,
                require_structured_results=require_structured_results,
                out_path=out_path,
            )
        except (EStrictError, ValueError) as exc:
            _exit_fail(f"error: {exc}")
        if as_json:
            click.echo(dump_json(result), nl=False)
        else:
            passed = e_strict_passed(result)
            click.echo(
                f"{'OK' if passed else 'FAIL'} E_strict verified_at={result['verified_at']} "
                f"hook_clean={result['hook_scan']['clean']}"
            )
        if not e_strict_passed(result):
            raise click.exceptions.Exit(1)

    @cli.command("journal-keygen")
    @click.option("--private-key-out", "private_key_out", required=True, help="Output path for Ed25519 private key (chmod 0600).")
    @click.option("--public-key-out", "public_key_out", required=True, help="Output path for Ed25519 public key.")
    @click.option("--force", is_flag=True, default=False, help="Overwrite existing key files.")
    @click.option("--json", "as_json", is_flag=True, default=False)
    def journal_keygen_command(
        private_key_out: str,
        public_key_out: str,
        force: bool,
        as_json: bool,
    ) -> None:
        """Generate an Ed25519 asymmetric keypair for host-signed journaling."""

        try:
            info = write_journal_keypair(private_key_out, public_key_out, force=force)
        except (JournalError, OSError) as exc:
            _exit_fail(f"error: {exc}")
        if as_json:
            click.echo(dump_json(info), nl=False)
        else:
            click.echo(
                f"OK generated Ed25519 journal keypair "
                f"(private={info['private_key_file']}, public={info['public_key_file']})"
            )

    @cli.command("journal-append")
    @click.option("--journal", "journal_path", default=None, help="Path to host journal JSONL file (outside Builder sandbox).")
    @click.option("--socket", "socket_path", default=None, help="UNIX socket path of running oracle-gate journal-daemon (zero private key in caller).")
    @click.option("--task-id", "task_id", default=None, help="Task identifier (required when appending directly to --journal).")
    @click.option("--private-key-file", "private_key_file", default=None, help="Path to Ed25519 private key file.")
    @click.option("--key", "secret_key", default=None, help="Legacy HMAC-SHA256 signing key (mutually exclusive with --private-key-file).")
    @click.option("--attempt", "--attempt-no", "attempt_no", type=int, default=1, show_default=True)
    @click.option("--tool", "tool", required=True, help="Tool name recorded in the journal entry.")
    @click.option("--args-json", "args_json", default="{}", show_default=True, help="JSON object/value hashed into args_sha256.")
    @click.option("--args-sha256", "args_sha256", default=None, help="Optional pre-computed 64-hex args_sha256.")
    @click.option("--exit-code", "exit_code", type=int, default=0, show_default=True)
    @click.option("--cwd", "cwd", default=".", show_default=True)
    @click.option("--tree-hash", "tree_hash", default=None)
    @click.option("--file-hashes-json", "file_hashes_json", default="[]", show_default=True, help="JSON list of {path, before_sha256, after_sha256}.")
    @click.option("--sandbox-dir", "sandbox_dir", default=None, help="Optional Builder sandbox root (journal path MUST lie outside).")
    @click.option("--session-id", "session_id", default=None, help="Optional UUID session identifier.")
    @click.option("--json", "as_json", is_flag=True, default=False)
    def journal_append_command(
        journal_path: str | None,
        socket_path: str | None,
        task_id: str | None,
        private_key_file: str | None,
        secret_key: str | None,
        attempt_no: int,
        tool: str,
        args_json: str,
        args_sha256: str | None,
        exit_code: int,
        cwd: str,
        tree_hash: str | None,
        file_hashes_json: str,
        sandbox_dir: str | None,
        session_id: str | None,
        as_json: bool,
    ) -> None:
        """Append one signed tool-call & file-hash entry via Ed25519 key file or host UNIX socket."""

        if bool(journal_path) == bool(socket_path):
            _exit_fail("error: provide exactly one of --journal or --socket")
        try:
            args_val: Any = args_sha256 if args_sha256 is not None else json.loads(args_json)
        except json.JSONDecodeError as exc:
            _exit_fail(f"error: invalid --args-json: {exc}")
        try:
            file_hashes = json.loads(file_hashes_json)
        except json.JSONDecodeError as exc:
            _exit_fail(f"error: invalid --file-hashes-json: {exc}")
        if not isinstance(file_hashes, list):
            _exit_fail("error: --file-hashes-json must decode to a JSON list")

        if socket_path:
            if private_key_file or secret_key:
                _exit_fail("error: do not pass signing keys alongside --socket; the host daemon holds the key")
            try:
                resp = send_journal_socket_request(
                    socket_path,
                    {
                        "op": "append",
                        "attempt_no": attempt_no,
                        "tool": tool,
                        "args": args_val,
                        "exit_code": exit_code,
                        "cwd": cwd,
                        "tree_hash": tree_hash,
                        "file_hashes": file_hashes,
                    },
                )
            except JournalError as exc:
                _exit_fail(f"error: {exc}")
            if not resp.get("ok"):
                _exit_fail(f"error: {resp.get('code', 'JOURNAL_SOCKET_ERROR')}: {resp.get('message', '')}")
            entry = resp["entry"]
        else:
            assert journal_path is not None
            if not task_id:
                _exit_fail("error: --task-id is required when writing directly to --journal")
            try:
                journal_obj = HostJournal(
                    journal_path,
                    task_id=task_id,
                    secret_key=secret_key,
                    private_key_file=private_key_file,
                    sandbox_dir=sandbox_dir,
                    session_id=session_id,
                )
                entry = journal_obj.append(
                    attempt_no=attempt_no,
                    tool=tool,
                    args=args_val,
                    exit_code=exit_code,
                    cwd=cwd,
                    tree_hash=tree_hash,
                    file_hashes=file_hashes,
                )
            except (JournalError, OSError, ValueError) as exc:
                _exit_fail(f"error: {exc}")

        if as_json:
            click.echo(dump_json(entry), nl=False)
        else:
            click.echo(f"OK appended seq={entry['seq']} tool={entry['tool']} sig={entry['host_sig'][:20]}...")

    @cli.command("journal-verify")
    @click.option("--journal", "journal_path", required=True)
    @click.option("--public-key-file", "public_key_file", default=None, help="Path to Ed25519 public key file (forbids HMAC downgrade).")
    @click.option("--public-key", "public_key", default=None, help="Ed25519 public key string (forbids HMAC downgrade).")
    @click.option("--key", "secret_key", default=None, help="Legacy HMAC-SHA256 verification key (mutually exclusive with Ed25519 public key).")
    @click.option("--task-id", "task_id", default=None)
    @click.option("--tree-hash", "tree_hash", default=None)
    @click.option("--repo", "repo_dir", default=None)
    @click.option("--base", "base_sha", default=None)
    @click.option("--head", "head_sha", default=None)
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def journal_verify_command(
        journal_path: str,
        public_key_file: str | None,
        public_key: str | None,
        secret_key: str | None,
        task_id: str | None,
        tree_hash: str | None,
        repo_dir: str | None,
        base_sha: str | None,
        head_sha: str | None,
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Verify host-signed cumulative journal (Ed25519 or HMAC) and detect reverted ghost edits."""

        try:
            report = verify_journal(
                journal_path,
                secret_key=secret_key,
                public_key=public_key,
                public_key_file=public_key_file,
                expected_task_id=task_id,
                expected_tree_hash=tree_hash,
                repo_dir=repo_dir,
                base_sha=base_sha,
                head_sha=head_sha,
            )
        except (JournalError, OSError) as exc:
            _exit_fail(f"error: {exc}")
        if out_path:
            _write_text(out_path, dump_json(report))
        if as_json:
            click.echo(dump_json(report), nl=False)
        else:
            for item in report["violations"]:
                click.echo(f"FAIL {item['code']}: {item['message']}")
            if report["valid"]:
                click.echo(
                    f"OK journal verified ({report['entry_count']} entries, "
                    f"alg={report['signature_algorithm']}, attempts={report['attempts']}, ghost_edits=0)"
                )
        if not report["valid"]:
            raise click.exceptions.Exit(1)

    @cli.command("journal-daemon")
    @click.option("--socket", "socket_path", required=True, help="UNIX socket path to listen on.")
    @click.option("--journal", "journal_path", required=True, help="Append-only JSONL output path outside Builder sandbox.")
    @click.option("--task-id", "task_id", required=True, help="Task identifier bound to this journal session.")
    @click.option("--private-key-file", "private_key_file", required=True, help="Root-only Ed25519 private key file.")
    @click.option("--sandbox-dir", "sandbox_dir", default=None, help="Builder sandbox root (journal path MUST reside outside).")
    @click.option("--session-id", "session_id", default=None, help="Optional UUID session identifier.")
    @click.option("--dropbox-repo", "dropbox_repo", default=None, help="Optional drop-box git repo URL/path for signed log uploads (zero Vault access).")
    @click.option("--dropbox-token-file", "dropbox_token_file", default=None, help="Optional root-only drop-box git token file.")
    @click.option("--dropbox-branch", "dropbox_branch", default="main", show_default=True)
    @click.option("--push-on-freeze", "push_on_freeze", is_flag=True, default=False, help="Automatically push signed journal to --dropbox-repo on freeze/escalation.")
    @click.option("--socket-mode", "socket_mode", default="0660", show_default=True, help="Octal file mode for UNIX socket.")
    def journal_daemon_command(
        socket_path: str,
        journal_path: str,
        task_id: str,
        private_key_file: str,
        sandbox_dir: str | None,
        session_id: str | None,
        dropbox_repo: str | None,
        dropbox_token_file: str | None,
        dropbox_branch: str,
        push_on_freeze: bool,
        socket_mode: str,
    ) -> None:
        """Run root-owned UNIX-socket daemon appending Ed25519-signed journal entries outside Builder sandbox."""

        try:
            mode_int = int(socket_mode, 8)
        except ValueError:
            _exit_fail(f"error: invalid octal --socket-mode {socket_mode!r}")
        try:
            journal_obj = HostJournal(
                journal_path,
                task_id=task_id,
                private_key_file=private_key_file,
                sandbox_dir=sandbox_dir,
                session_id=session_id,
            )
            daemon = JournalSocketDaemon(
                socket_path,
                journal_obj,
                dropbox_repo=dropbox_repo,
                dropbox_token_file=dropbox_token_file,
                dropbox_branch=dropbox_branch,
                push_on_freeze=push_on_freeze,
                socket_mode=mode_int,
            )
            click.echo(
                f"LISTENING socket={socket_path} journal={journal_path} task={task_id} alg=ed25519",
                err=True,
            )
            daemon.serve_forever()
        except KeyboardInterrupt:
            return
        except (JournalError, OSError) as exc:
            _exit_fail(f"error: {exc}")

    @cli.command("journal-push")
    @click.option("--journal", "journal_path", required=True, help="Path to finalized signed .jsonl journal.")
    @click.option("--task-id", "task_id", required=True, help="Task identifier.")
    @click.option("--dropbox-repo", "dropbox_repo", required=True, help="Drop-box git repository URL or path (zero Vault access).")
    @click.option("--token-file", "token_file", default=None, help="Optional root-only drop-box token file.")
    @click.option("--branch", "branch", default="main", show_default=True)
    @click.option("--public-key-file", "public_key_file", default=None, help="Optional Ed25519 public key file to verify journal before pushing.")
    @click.option("--remote-filename", "remote_filename", default=None, help="Optional .jsonl filename in drop-box repo.")
    @click.option("--json", "as_json", is_flag=True, default=False)
    def journal_push_command(
        journal_path: str,
        task_id: str,
        dropbox_repo: str,
        token_file: str | None,
        branch: str,
        public_key_file: str | None,
        remote_filename: str | None,
        as_json: bool,
    ) -> None:
        """Push finalized Ed25519-signed journal log to a drop-box git repo (zero Vault access)."""

        try:
            res = push_journal_to_dropbox(
                journal_path,
                dropbox_repo=dropbox_repo,
                task_id=task_id,
                token_file=token_file,
                branch=branch,
                public_key_file=public_key_file,
                remote_filename=remote_filename,
                env=os.environ,
            )
        except (JournalError, OSError) as exc:
            _exit_fail(f"error: {exc}")
        if as_json:
            click.echo(dump_json(res), nl=False)
        else:
            click.echo(
                f"OK pushed {res['remote_path']} to {res['dropbox_repo']}@{res['branch']} "
                f"(sha256={res['journal_sha256'][:12]}..., vault_access=False)"
            )

    @cli.command("live-uat")
    @click.option("--manifest", "spec_path", required=True, help="Job 1B dynamic UAT specification YAML/JSON.")
    @click.option("--pr-metadata", "pr_metadata_path", required=True, help="Required external authenticated PR metadata YAML/JSON.")
    @click.option("--pr-metadata-sig", "pr_metadata_sig", default=None, help="Optional Ed25519 signature string or file path authenticating --pr-metadata.")
    @click.option("--owner-public-key", "owner_public_key", default=None, help="Pinned Owner Ed25519 public key (NEVER read from manifest).")
    @click.option("--owner-public-key-file", "owner_public_key_file", default=None, help="Path to pinned read-only Owner Ed25519 public key file outside manifest.")
    @click.option("--host-key-file", "host_key_file", default=None, help="Path to host evidence signing key file (Ed25519 or HMAC; NEVER passed on CLI argv).")
    @click.option("--xvfb-display", "xvfb_display", default=None, help="Trusted Xvfb display (e.g. :99) for real harness PNG framebuffer capture.")
    @click.option("--frame-capture-command", "frame_capture_cmd_json", default=None, help="Trusted harness frame capture command as JSON argv list outside manifest.")
    @click.option("--camera-capture-command", "camera_capture_cmd_json", default=None, help="Trusted harness camera capture command as JSON argv list outside manifest.")
    @click.option("--hardware-device", "hardware_devices", multiple=True, help="Trusted canonical physical hardware device path(s) outside manifest (e.g. /dev/video0).")
    @click.option("--qllm-endpoint", "qllm_endpoint_url", default=None, help="Trusted Container B Q-LLM HTTP endpoint URL outside manifest.")
    @click.option("--qllm-command", "qllm_cmd_json", default=None, help="Trusted Container B Q-LLM subprocess command as JSON argv list outside manifest.")
    @click.option("--injection-classifier-command", "injection_classifier_cmd_json", default=None, help="Trusted prompt-injection model classifier command as JSON argv list outside manifest.")
    @click.option("--injection-classifier-endpoint", "injection_classifier_endpoint", default=None, help="Trusted prompt-injection model classifier HTTP/HTTPS endpoint outside manifest.")
    @click.option("--container-runtime", "container_runtime", default=None, help="Optional OCI runtime (docker/podman) for split Container A/B execution.")
    @click.option("--sut-image", "sut_image", default=None, help="Optional Container A SUT OCI image paired with --container-runtime.")
    @click.option("--qllm-image", "qllm_image", default=None, help="Optional Container B Q-LLM OCI image paired with --container-runtime.")
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def live_uat_command(
        spec_path: str,
        pr_metadata_path: str,
        pr_metadata_sig: str | None,
        owner_public_key: str | None,
        owner_public_key_file: str | None,
        host_key_file: str | None,
        xvfb_display: str | None,
        frame_capture_cmd_json: str | None,
        camera_capture_cmd_json: str | None,
        hardware_devices: tuple[str, ...],
        qllm_endpoint_url: str | None,
        qllm_cmd_json: str | None,
        injection_classifier_cmd_json: str | None,
        injection_classifier_endpoint: str | None,
        container_runtime: str | None,
        sut_image: str | None,
        qllm_image: str | None,
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Run Job 1B dynamic live UAT (0 Vault/Judge keys, 0 PASS authority)."""

        spec = _load(spec_path, "live-uat spec")
        if not isinstance(spec, dict):
            _exit_fail("error: live-uat spec must be a mapping")
        raw_pr_meta = _load(pr_metadata_path, "pr-metadata")
        if not isinstance(raw_pr_meta, dict):
            _exit_fail("error: --pr-metadata must be a mapping")

        try:
            trusted = TrustedOperatorContext.from_cli(
                owner_public_key=owner_public_key,
                owner_public_key_file=owner_public_key_file,
                pr_metadata_sig=pr_metadata_sig,
                host_key_file=host_key_file,
                xvfb_display=xvfb_display,
                frame_capture_cmd_json=frame_capture_cmd_json,
                camera_capture_cmd_json=camera_capture_cmd_json,
                hardware_devices=hardware_devices,
                qllm_endpoint_url=qllm_endpoint_url,
                qllm_cmd_json=qllm_cmd_json,
                injection_classifier_cmd_json=injection_classifier_cmd_json,
                injection_classifier_endpoint=injection_classifier_endpoint,
                container_runtime=container_runtime,
                sut_image=sut_image,
                qllm_image=qllm_image,
            )
            manifest = execute_live_uat_spec(
                untrusted_spec=spec,
                pr_metadata=raw_pr_meta,
                trusted=trusted,
                base_dir=pathlib.Path(spec_path).resolve().parent,
                out_path=out_path,
            )
        except OSError as exc:
            _exit_fail(f"error: could not read trusted operator file: {exc}")
        except LiveUATError as exc:
            _exit_fail(f"FAIL {exc.code}: {exc.message}")
        except (EStrictError, ValueError) as exc:
            _exit_fail(f"FAIL {exc}")

        if as_json:
            click.echo(dump_json(manifest), nl=False)
        else:
            for item in manifest["violations"]:
                click.echo(f"FAIL {item['code']}: {item['message']}")
            if manifest["evidence_bundle_valid"] and not manifest.get("any_failure_discovered"):
                click.echo(
                    f"OK Job 1B evidence recorded (pass_authority=False, "
                    f"verified_at={manifest['verified_at']}, modes={len(manifest['ac_evidences'])})"
                )
            elif manifest.get("any_failure_discovered"):
                click.echo(
                    f"FAIL Job 1B discovered failure(s) (pass_authority=False, "
                    f"verified_at={manifest['verified_at']})"
                )
        if not manifest["evidence_bundle_valid"] or manifest.get("any_failure_discovered"):
            raise click.exceptions.Exit(1)

    @cli.command("job1b-container-a")
    @click.option("--case", "case_dir", required=True, help="Read-only Job 1B case directory.")
    @click.option("--out", "out_dir", required=True, help="Writable Container A telemetry output directory.")
    def job1b_container_a_command(case_dir: str, out_dir: str) -> None:
        """Job 1B Container A offline app runner (0 Vault/Judge keys; writes telemetry.json)."""

        try:
            assert_zero_judge_or_vault_keys(os.environ)
            telemetry = run_job1b_container_a(case_dir=case_dir, out_dir=out_dir, env=os.environ)
        except (OSError, LiveUATError, ValueError) as exc:
            _exit_fail(f"error: {exc}")
        click.echo(
            f"wrote {pathlib.Path(out_dir) / 'telemetry.json'} "
            f"(frames={len(telemetry.get('frames', []))}, env_secrets_seen={telemetry.get('env_secrets_seen', 0)})"
        )

    @cli.command("job1b-container-b")
    @click.option("--case", "case_dir", default=None, help="Optional read-only Job 1B case metadata directory.")
    @click.option("--telemetry", "telemetry_path", required=True, help="Read-only Container A telemetry directory or file.")
    @click.option("--out", "out_dir", required=True, help="Writable Container B report output directory.")
    def job1b_container_b_command(case_dir: str | None, telemetry_path: str, out_dir: str) -> None:
        """Job 1B Container B CaMeL observer (0 Vault/Judge keys, 0 pass/signing authority)."""

        try:
            assert_zero_judge_or_vault_keys(os.environ)
            report = run_job1b_container_b(
                case_dir=case_dir, telemetry_path=telemetry_path, out_dir=out_dir, env=os.environ
            )
        except (OSError, LiveUATError, ValueError) as exc:
            _exit_fail(f"error: {exc}")
        click.echo(
            f"wrote {pathlib.Path(out_dir) / 'container_b_report.json'} "
            f"(observation_status={report['observation_status']})"
        )

    @cli.command("notary")
    @click.option("--task-id", "task_id", required=True)
    @click.option("--head", "head_sha", required=True)
    @click.option("--key", "notary_key", required=True)
    @click.option("--repo", "repo_dir", default=None)
    @click.option("--tree-hash", "tree_hash", default=None)
    @click.option("--owner-public-key", "owner_public_key", default=None, help="Pinned Owner Ed25519 public key for Job 1B waiver verification.")
    @click.option("--owner-public-key-file", "owner_public_key_file", default=None, help="File containing pinned Owner Ed25519 public key.")
    @click.option("--artifact", "artifact_specs", multiple=True, required=True, help="name=path JSON/YAML artifact.")
    @click.option("--out", "out_path", default=None)
    @click.option("--json", "as_json", is_flag=True, default=False)
    def notary_command(
        task_id: str,
        head_sha: str,
        notary_key: str,
        repo_dir: str | None,
        tree_hash: str | None,
        owner_public_key: str | None,
        owner_public_key_file: str | None,
        artifact_specs: tuple[str, ...],
        out_path: str | None,
        as_json: bool,
    ) -> None:
        """Job 3 deterministic tree-hash & Owner-waiver notary (signed attestation only; zero green badge)."""

        artifacts: dict[str, Any] = {}
        for spec in artifact_specs:
            if "=" not in spec:
                _exit_fail(f"error: --artifact expects name=path, got {spec!r}")
            name, path = spec.split("=", 1)
            loaded = _load(path, f"artifact {name}")
            if not isinstance(loaded, dict):
                _exit_fail(f"error: artifact {name!r} must be a mapping")
            artifacts[name] = loaded

        resolved_owner_pub = owner_public_key
        if resolved_owner_pub is None and owner_public_key_file:
            try:
                resolved_owner_pub = pathlib.Path(owner_public_key_file).read_text(encoding="utf-8").strip()
            except OSError as exc:
                _exit_fail(f"error: could not read --owner-public-key-file: {exc}")
        if resolved_owner_pub is None and os.environ.get("ORACLE_OWNER_PUBLIC_KEY"):
            resolved_owner_pub = os.environ["ORACLE_OWNER_PUBLIC_KEY"].strip()

        try:
            attestation = notarize_tree_hash(
                task_id=task_id,
                head_sha=head_sha,
                notary_secret_key=notary_key,
                artifacts=artifacts,
                repo_dir=repo_dir,
                expected_tree_hash=tree_hash,
                owner_public_key=resolved_owner_pub,
                out_path=out_path,
            )
        except (RuntimeError, ValueError) as exc:
            _exit_fail(f"error: {exc}")
        if as_json:
            click.echo(dump_json(attestation), nl=False)
        else:
            for mismatch in attestation["mismatches"]:
                click.echo(f"FAIL {mismatch}")
            if attestation["valid"]:
                click.echo(f"OK notarized tree_hash={attestation['tree_hash']} green_badge=False")
        if not attestation["valid"]:
            raise click.exceptions.Exit(1)
