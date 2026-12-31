"""Public ``oracle-gate`` CLI surface plus the hidden red-team selftest."""

from __future__ import annotations

import datetime as _dt
import os
import pathlib
import secrets
from typing import Any

import click

from . import __version__
from .capabilities import check_unsupported_capabilities
from .constants import VALID_LANE_CHANGE_TYPES
from .contract_validator import validate_contract
from .deploy import create_bless_deploy_attestation, run_deploy_check
from .engine_lock import EngineLockError, is_valid_pinned_sha, load_engine_lock
from .locked_paths import (
    GitCommandError,
    LockedPathError,
    archive_tree_violations,
    check_locked_changes,
    contract_scope_violations,
    diff_tree,
    effective_locked_paths,
    fast_lane_violations,
    git_show,
)
from .projector import (
    project_public_packet,
    render_packet_markdown,
    render_phase_a_summary,
)
from .redteam_selftest import run_redteam_selftest
from .results import gate_result, merge_results, violation
from .schemas import validate_schema
from .static_gate_offline import _missing_unit_tests_violations
from .treesitter_gate import evaluate_treesitter_static_gate
from .yaml_io import (
    StrictLoadError,
    canonical_sha256,
    decode_text,
    dump_json,
    dump_yaml,
    load_structured_file,
    load_yaml_text,
    sha256_bytes,
)


def _now() -> str:
    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _exit_fail(message: str, code: int = 1) -> None:
    click.echo(message, err=True)
    raise click.exceptions.Exit(code)


def _load(path: str, label: str) -> Any:
    try:
        return load_structured_file(path)
    except (OSError, StrictLoadError) as exc:
        _exit_fail(f"error: could not load {label} {path!r}: {exc}")


def _print_violations(result: dict[str, Any], as_json: bool) -> None:
    if as_json:
        click.echo(dump_json(result), nl=False)
        return
    for item in result.get("violations", []):
        path = item.get("path") or "-"
        click.echo(f"FAIL {item.get('code')} [{path}] {item.get('message')}")
    if result.get("passed"):
        click.echo("OK contract is valid")


def _write_text(path: str | pathlib.Path, text: str) -> pathlib.Path:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    return target


def _write_state(path: str | pathlib.Path, state: dict[str, Any]) -> pathlib.Path:
    target = pathlib.Path(path)
    if target.suffix.lower() == ".json":
        return _write_text(target, dump_json(state))
    return _write_text(target, dump_yaml(state))


# ---------------------------------------------------------------------------
# Generated templates
# ---------------------------------------------------------------------------


def _default_config() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "security": {
            "profile": "lean",
            "locked_paths": [],
            "fast_lane_allowlist": [
                "docs/**/*.md",
                "docs/**/*.txt",
                "docs/**/*.png",
                "docs/**/*.svg",
                "README.md",
                "LICENSE",
            ],
            "container_hardening": {
                "non_root_user": None,
                "read_only_rootfs": False,
                "cap_drop_all": False,
                "writable_tmpfs": ["/tmp:256m"],
            },
            "resource_limits": {
                "memory": "2g",
                "cpus": "2.0",
                "pids": 256,
                "build_memory": "4g",
                "build_cpus": "2.0",
                "build_pids": 512,
            },
        },
        "budgets": {
            "max_acceptance_criteria": 5,
            "max_contract_rows_per_examiner": 12,
            "max_public_smoke_examples": 2,
            "max_free_regrades_per_task": 3,
            "max_audit_remediation_rounds": 1,
            "max_sut_build_seconds": 600,
            "max_grade_seconds": 300,
            "max_case_timeout_seconds": 30,
            "sanitizer_max_slug_chars": 96,
            "by_lane": {
                "standard": {
                    "max_grading_retries_per_task": 3,
                    "property_samples_regression": 32,
                    "property_samples_ephemeral": 32,
                },
                "high-risk": {
                    "max_grading_retries_per_task": 2,
                    "property_samples_regression": 64,
                    "property_samples_ephemeral": 64,
                },
            },
        },
        "services": [],
        "static_policy": {
            "mode": "ratchet",
            "languages": ["python", "typescript"],
            "test_globs": ["tests/**", "**/*_test.*", "**/*.test.*", "**/*.spec.*"],
            "holdout_only_test_paths": [],
            "source_roots": ["src/**"],
            "allowed_boundary_mocks": ["clock", "http_client_interface"],
            "allow_source_file_reads_in_tests": False,
            "rules": {
                "no_internal_mocking": True,
                "no_test_skipping": True,
                "no_vacuous_assertions": True,
                "no_test_deletion_or_weakening": True,
                "no_test_runner_tampering": True,
            },
        },
        "runtime_seams": [],
        "digital_twins": [],
        "auditor": {
            "builder_model_family": "builder-family",
            "multimodal_screenshots": False,
        },
        "deploy_gate": {
            "enabled": True,
            "require_oracle_release_app_id": True,
            "allow_owner_bypass": False,
        },
    }


REVIEW_TEMPLATE = """# Review Policy

This repository is graded by the trusted oracle gate. Keep the following rules:

- Do not edit workflows, container build files, `oracle.config.yaml`, `SPEC.md`,
  `REVIEW.md`, or root test-runner configuration inside a task PR.
- Behavioral holdouts live outside the repository and are never public.
- The public `oracle-grade` check reports only sanitized categories and
  invariants. It never includes inputs, expected values, diffs, logs, or DB rows.
- The non-required `oracle-audit` check is advisory and never blocks merge.
- Reply to an open audit finding with `ADVISORY_DISPUTED: <finding_id> ...` from
  the bound PR author or the Owner account.
"""


CI_TEMPLATE = """name: Public CI
"on":
  pull_request:
    branches: ["main"]
permissions:
  contents: read
jobs:
  public-ci:
    name: public-ci
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Advisory static policy pre-filter
        run: |
          python -m pip install --no-cache-dir "oracle-gate @ git+https://github.com/__ENGINE_REPO__@__ENGINE_SHA__"
          oracle-gate static-gate --repo . --base "${{ github.event.pull_request.base.sha }}" --head "${{ github.event.pull_request.head.sha }}"
"""


DISPATCH_TEMPLATE = """name: Dispatch Oracle
"on":
  workflow_run:
    workflows: ["Public CI"]
    types: [completed]
  issue_comment:
    types: [created]
  push:
    branches: ["main"]
permissions:
  contents: read
  pull-requests: read
jobs:
  grade:
    name: dispatch-grade
    if: >-
      github.event_name == 'workflow_run' &&
      github.event.workflow_run.event == 'pull_request' &&
      github.event.workflow_run.conclusion == 'success' &&
      github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    environment: oracle-dispatch
    steps:
      - name: Resolve open pull request for the graded head
        id: resolve-pr
        env:
          GH_TOKEN: ${{ github.token }}
          TARGET_REPO: ${{ github.repository }}
          HEAD_SHA: ${{ github.event.workflow_run.head_sha }}
          HEAD_OWNER: ${{ github.event.workflow_run.head_repository.owner.login }}
          HEAD_BRANCH: ${{ github.event.workflow_run.head_branch }}
        run: |
          PR_NUMBER=$(gh api "repos/${TARGET_REPO}/pulls?state=open&base=main&head=${HEAD_OWNER}:${HEAD_BRANCH}" --jq '.[] | select(.head.sha == env.HEAD_SHA) | .number' | head -n 1)
          echo "pr_number=${PR_NUMBER}" >> "$GITHUB_OUTPUT"
      - name: Dispatch trusted oracle grading
        env:
          GH_TOKEN: ${{ secrets.ORACLE_DISPATCH_TOKEN }}
          ORACLE_REPO: ${{ vars.ORACLE_REPO }}
          TARGET_REPO: ${{ github.repository }}
          PR_NUMBER: ${{ steps.resolve-pr.outputs.pr_number }}
          HEAD_SHA: ${{ github.event.workflow_run.head_sha }}
          CI_RUN_ID: ${{ github.event.workflow_run.id }}
        run: |
          if [ -z "${PR_NUMBER}" ]; then
            echo "No matching open pull request for ${HEAD_SHA}; skipping dispatch."
            exit 0
          fi
          gh api --method POST "/repos/${ORACLE_REPO}/actions/workflows/grade.yml/dispatches" \
            -f ref=main \
            -f "inputs[target_repo]=${TARGET_REPO}" \
            -f "inputs[pr_number]=${PR_NUMBER}" \
            -f "inputs[head_sha]=${HEAD_SHA}" \
            -f "inputs[ci_run_id]=${CI_RUN_ID}"
  dispute:
    name: dispatch-dispute
    if: >-
      github.event_name == 'issue_comment' &&
      github.event.issue.pull_request != null &&
      startsWith(github.event.comment.body, 'ADVISORY_DISPUTED:') &&
      (github.event.comment.user.login == github.event.issue.user.login ||
      github.event.comment.user.login == vars.OWNER_LOGIN)
    runs-on: ubuntu-latest
    environment: oracle-dispatch
    steps:
      - name: Dispatch authenticated dispute validation
        env:
          GH_TOKEN: ${{ secrets.ORACLE_DISPATCH_TOKEN }}
          ORACLE_REPO: ${{ vars.ORACLE_REPO }}
          TARGET_REPO: ${{ github.repository }}
          COMMENT_ID: ${{ github.event.comment.id }}
          ISSUE_NUMBER: ${{ github.event.issue.number }}
        run: |
          gh api --method POST "/repos/${ORACLE_REPO}/actions/workflows/audit-dispute.yml/dispatches" \
            -f ref=main \
            -f "inputs[target_repo]=${TARGET_REPO}" \
            -f "inputs[comment_id]=${COMMENT_ID}" \
            -f "inputs[issue_number]=${ISSUE_NUMBER}"
  post-merge:
    name: dispatch-post-merge
    if: >-
      github.event_name == 'push' &&
      github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    environment: oracle-dispatch
    steps:
      - name: Dispatch post-merge release verification
        env:
          GH_TOKEN: ${{ secrets.ORACLE_DISPATCH_TOKEN }}
          ORACLE_REPO: ${{ vars.ORACLE_REPO }}
          TARGET_REPO: ${{ github.repository }}
          MAIN_SHA: ${{ github.sha }}
          BEFORE_SHA: ${{ github.event.before }}
        run: |
          gh api --method POST "/repos/${ORACLE_REPO}/actions/workflows/post-merge.yml/dispatches" \
            -f ref=main \
            -f "inputs[target_repo]=${TARGET_REPO}" \
            -f "inputs[main_sha]=${MAIN_SHA}" \
            -f "inputs[before_sha]=${BEFORE_SHA}"
"""


# ---------------------------------------------------------------------------
# Click group
# ---------------------------------------------------------------------------


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="oracle-gate")
def cli() -> None:
    """Anti-reward-hacking verification engine for AI coding agents."""


@cli.command("init")
@click.option("--path", "path", default=".", show_default=True, help="Repository root.")
@click.option("--repo", "repo", default=None, help="Target repository slug (owner/name).")
@click.option(
    "--engine-sha",
    "engine_sha",
    default=None,
    help="Pinned public oracle-gate commit SHA stamped into Public CI.",
)
@click.option(
    "--engine-lock",
    "engine_lock_path",
    default=None,
    help="Path to Owner-promoted engine.lock file supplying pinned_sha (SPEC.md §7.1(2)).",
)
@click.option("--force", is_flag=True, help="Overwrite existing generated files.")
def init_command(
    path: str,
    repo: str | None,
    engine_sha: str | None,
    engine_lock_path: str | None,
    force: bool,
) -> None:
    """Write oracle.config.yaml, REVIEW.md and the two target-repo workflows."""

    root = pathlib.Path(path)
    if not root.exists() or not root.is_dir():
        _exit_fail(f"error: repository path {path!r} does not exist")

    lock_info: dict[str, Any] | None = None
    if engine_lock_path is not None:
        try:
            lock_info = load_engine_lock(engine_lock_path)
        except EngineLockError as exc:
            _exit_fail(f"error: {exc}")

    env_sha = os.environ.get("ORACLE_GATE_ENGINE_SHA")
    if engine_sha is not None:
        if not is_valid_pinned_sha(engine_sha):
            _exit_fail(
                "error: --engine-sha must be a non-zero 40-character hex commit SHA"
            )
        pinned = engine_sha.strip().lower()
        if lock_info is not None and lock_info["pinned_sha"] != pinned:
            _exit_fail(
                "error: --engine-sha does not match engine.lock pinned_sha"
            )
    elif lock_info is not None:
        pinned = lock_info["pinned_sha"]
    elif env_sha is not None:
        if not is_valid_pinned_sha(env_sha):
            _exit_fail(
                "error: ORACLE_GATE_ENGINE_SHA must be a non-zero 40-character hex commit SHA"
            )
        pinned = env_sha.strip().lower()
    else:
        _exit_fail(
            "error: missing engine pin: pass --engine-sha <40-hex-sha> or "
            "--engine-lock <path> (or set ORACLE_GATE_ENGINE_SHA); "
            "all-zeros placeholder SHAs are rejected"
        )

    engine_repo = (
        lock_info["engine_repo"]
        if lock_info is not None and lock_info.get("engine_repo")
        else "${{ github.repository_owner }}/oracle-gate"
    )

    ci_rendered = CI_TEMPLATE.replace("__ENGINE_REPO__", engine_repo).replace(
        "__ENGINE_SHA__", pinned
    )
    targets = {
        root / "oracle.config.yaml": dump_yaml(_default_config()),
        root / "REVIEW.md": REVIEW_TEMPLATE,
        root / ".github" / "workflows" / "ci.yml": ci_rendered,
        root / ".github" / "workflows" / "dispatch-oracle.yml": DISPATCH_TEMPLATE,
    }
    existing = [str(target) for target in targets if target.exists()]
    if existing and not force:
        _exit_fail(
            "error: refusing to overwrite existing files (use --force): "
            + ", ".join(existing)
        )

    config = _default_config()
    schema_result = validate_schema("oracle.config", config)
    if not schema_result["valid"]:
        _exit_fail("error: generated oracle.config.yaml failed schema validation")

    for target, content in targets.items():
        _write_text(target, content)
        click.echo(f"wrote {target}")
    if repo:
        click.echo(f"configured for {repo}")
    click.echo(f"engine pin: {pinned}")


@cli.command("new-contract")
@click.option("--repo", "repo", required=True, help="Target repository slug.")
@click.option(
    "--lane",
    type=click.Choice(["fast", "standard", "high-risk"]),
    required=True,
)
@click.option(
    "--change-type",
    type=click.Choice(
        ["feature", "bugfix", "refactor", "docs_only", "bootstrap"]
    ),
    required=True,
)
@click.option("--goal", "goal", required=True, help="One-to-three sentence task goal.")
@click.option("--task-id", "task_id", default=None)
@click.option("--out", "out", default="contract.yaml", show_default=True)
@click.option("--force", is_flag=True, help="Overwrite existing contract file.")
def new_contract_command(
    repo: str,
    lane: str,
    change_type: str,
    goal: str,
    task_id: str | None,
    out: str,
    force: bool,
) -> None:
    """Scaffold a pure-data contract.yaml for Examiner authoring."""

    if change_type not in VALID_LANE_CHANGE_TYPES.get(lane, set()):
        _exit_fail(
            f"error: lane {lane!r} is orthogonal to change_type {change_type!r}"
        )
    if pathlib.Path(out).exists() and not force:
        _exit_fail(f"error: refusing to overwrite existing contract {out!r} (use --force)")
    generated_id = task_id or (
        "TASK-"
        + _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d")
        + "-"
        + secrets.token_hex(2).upper()
    )
    contract = {
        "contract_version": "1.0",
        "task_id": generated_id,
        "target_repo": repo,
        "supersedes": [],
        "lane": lane,
        "change_type": change_type,
        "allowed_unlocked_paths": [],
        "allowed_path_globs": [],
        "allowed_test_removals": [],
        "new_exports": [],
        "public_packet_sha256": "",
        "public_packet": {
            "acceptance_criteria": [],
            "interface_notes": goal,
            "smoke_examples": [],
        },
        "private_oracle_a": {
            "concrete_cases": [],
            "property_generators": [],
        },
        "private_oracle_b": None,
    }
    schema_result = validate_schema("contract", contract)
    if not schema_result["valid"]:
        _exit_fail(
            "error: generated contract failed schema validation: "
            + "; ".join(error["message"] for error in schema_result["errors"])
        )
    target = _write_text(out, dump_yaml(contract))
    click.echo(f"wrote {target}")
    click.echo(f"task_id: {generated_id}")


@cli.command("validate-contract")
@click.option("--contract", "contract_path", required=True)
@click.option("--config", "config_path", default=None)
@click.option("--state", "state_path", default=None)
@click.option("--red-proof", "red_proof_path", default=None)
@click.option("--opaque-hashes", is_flag=True, default=False)
@click.option(
    "--require-active",
    is_flag=True,
    default=False,
    help="Require active PR-grading lifecycle state (Stage 7 Job R semantics).",
)
@click.option("--json", "as_json", is_flag=True, default=False)
def validate_contract_command(
    contract_path: str,
    config_path: str | None,
    state_path: str | None,
    red_proof_path: str | None,
    opaque_hashes: bool,
    require_active: bool,
    as_json: bool,
) -> None:
    """Run schema, budget, privacy, non-vacuity and state binding checks."""

    try:
        contract_bytes = pathlib.Path(contract_path).read_bytes()
    except OSError as exc:
        _exit_fail(f"error: could not read contract {contract_path!r}: {exc}")
    try:
        contract = load_yaml_text(contract_bytes.decode("utf-8"))
    except (UnicodeDecodeError, StrictLoadError) as exc:
        _exit_fail(f"error: could not load contract {contract_path!r}: {exc}")
    config = _load(config_path, "config") if config_path else None
    state = _load(state_path, "state") if state_path else None
    red_proof = _load(red_proof_path, "red_proof") if red_proof_path else None
    result = validate_contract(
        contract,
        config=config,
        state=state,
        contract_bytes=contract_bytes,
        red_proof=red_proof,
        opaque_hashes=opaque_hashes,
        require_active=require_active,
    )
    _print_violations(result, as_json)
    if not result["passed"]:
        raise click.exceptions.Exit(1)


@cli.command("project-packet")
@click.option("--contract", "contract_path", required=True)
@click.option("--config", "config_path", default=None)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["markdown", "json"]),
    default="markdown",
    show_default=True,
)
@click.option(
    "--mode",
    type=click.Choice(["public", "phase-a"]),
    default="public",
    show_default=True,
)
@click.option("--opaque-hashes", is_flag=True, default=False)
@click.option("--out", "out", default=None)
def project_packet_command(
    contract_path: str,
    config_path: str | None,
    output_format: str,
    mode: str,
    opaque_hashes: bool,
    out: str | None,
) -> None:
    """Project the allowlist-only Public Task Packet (or Phase-A summary)."""

    contract = _load(contract_path, "contract")
    config = _load(config_path, "config") if config_path else None
    if not isinstance(contract, dict):
        _exit_fail("error: contract must be a mapping")
    if mode == "public":
        validation = validate_contract(
            contract,
            config=config,
            opaque_hashes=opaque_hashes,
        )
        if not validation["passed"]:
            _print_violations(validation, as_json=False)
            raise click.exceptions.Exit(1)
    if mode == "phase-a":
        text = render_phase_a_summary(contract)
    elif output_format == "json":
        text = dump_json(project_public_packet(contract, config))
    else:
        text = render_packet_markdown(contract, config)
    if out:
        target = _write_text(out, text)
        click.echo(f"wrote {target}")
    else:
        click.echo(text, nl=not text.endswith("\n"))


def _set_dotted(root: Any, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    current = root
    for part in parts[:-1]:
        if isinstance(current, list):
            current = current[int(part)]
        else:
            child = current.get(part)
            if not isinstance(child, (dict, list)):
                child = {}
                current[part] = child
            current = child
    if isinstance(current, list):
        current[int(parts[-1])] = value
    else:
        current[parts[-1]] = value


@cli.command("amend-contract")
@click.option("--contract", "contract_path", required=True)
@click.option("--state", "--state-file", "state_path", required=True)
@click.option("--reason", "reason", required=True)
@click.option(
    "--set",
    "assignments",
    multiple=True,
    help="Dotted assignment key=value (parsed as YAML). Repeatable.",
)
@click.option("--actor", "actor", default=None)
@click.option("--out-contract", "out_contract", default=None)
@click.option("--out-state", "out_state", default=None)
@click.option("--opaque-hashes", is_flag=True, default=False)
def amend_contract_command(
    contract_path: str,
    state_path: str,
    reason: str,
    assignments: tuple[str, ...],
    actor: str | None,
    out_contract: str | None,
    out_state: str | None,
    opaque_hashes: bool,
) -> None:
    """Owner amendment: new contract version + recorded state transition."""

    try:
        old_bytes = pathlib.Path(contract_path).read_bytes()
    except OSError as exc:
        _exit_fail(f"error: could not read contract {contract_path!r}: {exc}")
    contract = _load(contract_path, "contract")
    state = _load(state_path, "state")
    if not isinstance(contract, dict) or not isinstance(state, dict):
        _exit_fail("error: contract and state must be mappings")
    if state.get("status") != "active":
        _exit_fail(
            f"error: CONTRACT_NOT_ACTIVE: cannot amend contract with state status {state.get('status')!r}"
        )

    for assignment in assignments:
        if "=" not in assignment:
            _exit_fail(f"error: --set expects key=value, got {assignment!r}")
        dotted, raw_value = assignment.split("=", 1)
        try:
            value = load_yaml_text(raw_value)
        except StrictLoadError as exc:
            _exit_fail(f"error: could not parse --set value: {exc}")
        root_key = dotted.split(".", 1)[0]
        if root_key in {"contract_version", "task_id", "target_repo", "lane"}:
            _exit_fail(f"error: {root_key} is immutable and cannot be changed by amend-contract")
        _set_dotted(contract, dotted, value)

    if (
        "public_packet"
        in {item.split("=", 1)[0].split(".")[0] for item in assignments}
        and not any(item.startswith("public_packet_sha256=") for item in assignments)
    ):
        contract["public_packet_sha256"] = canonical_sha256(
            contract.get("public_packet")
        )

    schema_result = validate_schema("contract", contract)
    if not schema_result["valid"]:
        _exit_fail(
            "error: amended contract failed schema validation: "
            + "; ".join(error["message"] for error in schema_result["errors"])
        )
    validation = validate_contract(
        contract, state=None, opaque_hashes=opaque_hashes
    )
    if not validation["passed"]:
        _print_violations(validation, as_json=False)
        raise click.exceptions.Exit(1)

    new_text = dump_yaml(contract)
    new_bytes = new_text.encode("utf-8")
    old_sha = sha256_bytes(old_bytes)
    new_sha = sha256_bytes(new_bytes)

    amendments = state.get("amendments")
    if not isinstance(amendments, list):
        amendments = []
    amendments.append(
        {
            "type": "amend_contract",
            "old_contract_sha256": old_sha,
            "new_contract_sha256": new_sha,
            "reason": reason,
            "actor": actor,
            "refunded_retries": state.get("retries_used", 0),
            "amended_at": _now(),
        }
    )
    state["amendments"] = amendments
    state["retries_used"] = 0
    state["contract_sha256"] = new_sha
    state["public_packet_sha256"] = contract.get("public_packet_sha256")
    state["last_verdict"] = None
    state["last_audit_status"] = None
    state["audited_head_sha"] = None
    state["dispute_consumed"] = False
    state["audit_remediation_attempts_used"] = 0

    state_validation = validate_schema("state", state)
    if not state_validation["valid"]:
        _exit_fail(
            "error: amended state failed schema validation: "
            + "; ".join(error["message"] for error in state_validation["errors"])
        )

    contract_target = _write_text(out_contract or contract_path, new_text)
    state_target = _write_state(out_state or state_path, state)
    click.echo(f"wrote {contract_target}")
    click.echo(f"wrote {state_target}")
    click.echo(f"old_contract_sha256: {old_sha}")
    click.echo(f"new_contract_sha256: {new_sha}")


def _resolve_state_path(
    state_path: str | None, repo: str, task: str
) -> str:
    if state_path:
        return state_path
    conventional = pathlib.Path("state") / repo / f"{task}.json"
    if conventional.is_file():
        return str(conventional)
    _exit_fail(
        "error: --state-file is required unless "
        f"state/{repo}/{task}.json exists in the current directory"
    )
    raise AssertionError("unreachable")


def _load_state_for_owner(state_path: str, repo: str | None, task: str | None) -> dict[str, Any]:
    state = _load(state_path, "state")
    if not isinstance(state, dict):
        _exit_fail("error: state must be a mapping")
    if repo and state.get("target_repo") != repo:
        _exit_fail("error: --repo does not match state.target_repo")
    if task and state.get("task_id") != task:
        _exit_fail("error: --task does not match state.task_id")
    return state


@cli.command("reset-retries")
@click.option("--repo", "repo", required=True)
@click.option("--task", "task", required=True)
@click.option("--reason", "reason", required=True)
@click.option("--state-file", "--state", "state_path", default=None)
@click.option("--actor", "actor", default=None)
@click.option("--out", "out", default=None)
def reset_retries_command(
    repo: str,
    task: str,
    reason: str,
    state_path: str | None,
    actor: str | None,
    out: str | None,
) -> None:
    """Owner reset of grading retries with a signed state event."""

    state_path = _resolve_state_path(state_path, repo, task)
    state = _load_state_for_owner(state_path, repo, task)
    previous = state.get("retries_used", 0)
    state["retries_used"] = 0
    events = state.get("reset_events")
    if not isinstance(events, list):
        events = []
    events.append(
        {
            "type": "reset_retries",
            "reason": reason,
            "actor": actor,
            "previous_retries_used": previous,
            "reset_at": _now(),
        }
    )
    state["reset_events"] = events
    result = validate_schema("state", state)
    if not result["valid"]:
        _exit_fail(
            "error: state failed schema validation: "
            + "; ".join(error["message"] for error in result["errors"])
        )
    target = _write_state(out or state_path, state)
    click.echo(f"wrote {target}")
    click.echo(f"retries_used: 0 (previous {previous})")


@cli.command("unlock-task")
@click.option("--repo", "repo", required=True)
@click.option("--task", "task", required=True)
@click.option("--state-file", "--state", "state_path", default=None)
@click.option("--reason", "reason", default="owner emergency unlock")
@click.option("--actor", "actor", default=None)
@click.option("--out", "out", default=None)
def unlock_task_command(
    repo: str,
    task: str,
    state_path: str | None,
    reason: str,
    actor: str | None,
    out: str | None,
) -> None:
    """Owner emergency release of a stale CAS lease."""

    state_path = _resolve_state_path(state_path, repo, task)
    state = _load_state_for_owner(state_path, repo, task)
    previous_lease = state.get("lease")
    state["lease"] = None
    events = state.get("unlock_events")
    if not isinstance(events, list):
        events = []
    events.append(
        {
            "type": "unlock_task",
            "reason": reason,
            "actor": actor,
            "previous_lease": previous_lease,
            "unlocked_at": _now(),
        }
    )
    state["unlock_events"] = events
    result = validate_schema("state", state)
    if not result["valid"]:
        _exit_fail(
            "error: state failed schema validation: "
            + "; ".join(error["message"] for error in result["errors"])
        )
    target = _write_state(out or state_path, state)
    click.echo(f"wrote {target}")
    click.echo("lease: released")


@cli.command("deploy-check")
@click.option("--repo", "repo", required=True)
@click.option("--sha", "sha", required=True)
@click.option("--token", "token", default=None, envvar="GITHUB_TOKEN")
@click.option(
    "--app-id",
    "--integration-id",
    "app_id",
    type=int,
    default=None,
    envvar="ORACLE_JUDGE_APP_ID",
)
@click.option("--allow-owner-bypass", is_flag=True, default=False)
@click.option("--config", "config_path", default=None)
@click.option("--verify", "verify", is_flag=True, default=False)
@click.option("--state-file", "--state", "state_path", default=None)
@click.option("--api-fixture", "api_fixture", default=None)
@click.option("--api-base", "api_base", default="https://api.github.com")
@click.option("--repo-dir", "repo_dir", default=None)
@click.option("--poll-seconds", "poll_seconds", type=float, default=0.0)
@click.option("--json", "as_json", is_flag=True, default=False)
def deploy_check_command(
    repo: str,
    sha: str,
    token: str | None,
    app_id: int | None,
    allow_owner_bypass: bool,
    config_path: str | None,
    verify: bool,
    state_path: str | None,
    api_fixture: str | None,
    api_base: str,
    repo_dir: str | None,
    poll_seconds: float,
    as_json: bool,
) -> None:
    """Gate a production deploy on oracle-release / tree-verified grading."""

    state = _load(state_path, "state") if state_path else None
    config = _load(config_path, "config") if config_path else None
    effective_allow_bypass = allow_owner_bypass
    if (
        not effective_allow_bypass
        and isinstance(config, dict)
        and isinstance(config.get("deploy_gate"), dict)
    ):
        effective_allow_bypass = config["deploy_gate"].get("allow_owner_bypass") is True
    result = run_deploy_check(
        repo,
        sha,
        token=token,
        app_id=app_id,
        allow_owner_bypass=effective_allow_bypass,
        verify=verify,
        state=state if isinstance(state, dict) else None,
        fixture_path=api_fixture,
        api_base=api_base,
        repo_dir=repo_dir,
        poll_seconds=poll_seconds,
    )
    if as_json:
        click.echo(dump_json(result), nl=False)
    else:
        for item in result.get("violations", []):
            click.echo(f"FAIL {item.get('code')} {item.get('message')}")
        if result.get("passed"):
            click.echo(f"OK deploy gate passed ({result.get('mode')})")
    if not result["passed"]:
        raise click.exceptions.Exit(1)


@cli.command("bless-deploy")
@click.option("--repo", "repo", required=True)
@click.option("--sha", "sha", required=True)
@click.option("--reason", "reason", required=True)
@click.option("--actor", "actor", default=None)
@click.option("--tree-sha", "tree_sha", default=None)
@click.option("--task-id", "task_id", default=None)
@click.option("--contract-sha256", "contract_sha256", default=None)
@click.option("--graded-head-sha", "graded_head_sha", default=None)
@click.option("--merged-pr-number", "merged_pr_number", type=int, default=None)
@click.option("--superseded-task", "superseded_tasks", multiple=True)
@click.option("--out", "out", default="oracle-owner-bypass.json", show_default=True)
def bless_deploy_command(
    repo: str,
    sha: str,
    reason: str,
    actor: str | None,
    tree_sha: str | None,
    task_id: str | None,
    contract_sha256: str | None,
    graded_head_sha: str | None,
    merged_pr_number: int | None,
    superseded_tasks: tuple[str, ...],
    out: str,
) -> None:
    """Create the schema-validated oracle-owner-bypass attestation."""

    try:
        attestation = create_bless_deploy_attestation(
            target_repo=repo,
            main_sha=sha,
            reason=reason,
            actor=actor,
            tree_sha=tree_sha,
            task_id=task_id,
            contract_sha256=contract_sha256,
            graded_head_sha=graded_head_sha,
            merged_pr_number=merged_pr_number,
            superseded_tasks=list(superseded_tasks),
        )
    except ValueError as exc:
        _exit_fail(f"error: {exc}")
    target = _write_text(out, dump_json(attestation))
    click.echo(f"wrote {target}")
    click.echo(f"check_name: {attestation['check_name']}")


@cli.command("static-gate")
@click.option("--repo", "repo_dir", default=".", show_default=True, help="Git repository path.")
@click.option("--base", "base_sha", required=True, help="Graded base Git commit SHA.")
@click.option("--head", "head_sha", required=True, help="Graded head Git commit SHA.")
@click.option("--contract", "contract_path", default=None, help="Optional contract.yaml path.")
@click.option("--config", "config_path", default=None, help="Optional config override (defaults to base SHA oracle.config.yaml).")
@click.option("--json", "as_json", is_flag=True, default=False)
def static_gate_command(
    repo_dir: str,
    base_sha: str,
    head_sha: str,
    contract_path: str | None,
    config_path: str | None,
    as_json: bool,
) -> None:
    """Run the authoritative Tree-sitter Static Policy Gate (Diff-Ratchet)."""

    violations: list[dict[str, Any]] = []
    config: dict[str, Any] | None = None
    if config_path:
        loaded = _load(config_path, "config")
        if not isinstance(loaded, dict):
            _exit_fail("error: config must be a mapping")
        config = loaded
    else:
        try:
            raw = git_show(repo_dir, base_sha, "oracle.config.yaml")
        except (GitCommandError, OSError):
            raw = None
        if raw is None:
            violations.append(
                violation(
                    "MISSING_BASE_CONFIG",
                    "oracle.config.yaml is missing at the graded base SHA",
                    "oracle.config.yaml",
                )
            )
        else:
            try:
                parsed = load_yaml_text(decode_text(raw, path="oracle.config.yaml"))
            except StrictLoadError as exc:
                violations.append(
                    violation("INVALID_DOCUMENT", f"oracle.config.yaml: {exc}", "oracle.config.yaml")
                )
            else:
                if not isinstance(parsed, dict):
                    violations.append(
                        violation(
                            "INVALID_DOCUMENT",
                            "oracle.config.yaml must be a mapping",
                            "oracle.config.yaml",
                        )
                    )
                else:
                    config = parsed

    if config is not None:
        schema_res = validate_schema("oracle.config", config)
        for error in schema_res["errors"]:
            violations.append(
                violation(
                    "CONFIG_SCHEMA_INVALID",
                    f"oracle.config.yaml schema error: {error['message']}",
                    error["path"],
                )
            )
        violations.extend(check_unsupported_capabilities(config))

    contract = _load(contract_path, "contract") if contract_path else None
    if contract is not None and not isinstance(contract, dict):
        _exit_fail("error: contract must be a mapping")

    changed: list[str] = []
    diff_entries: list[dict[str, str]] = []
    git_static_failed = False
    try:
        diff_entries = diff_tree(repo_dir, base_sha, head_sha)
        changed = [entry["path"] for entry in diff_entries]
        violations.extend(
            check_locked_changes(repo_dir, base_sha, head_sha, config, contract)
        )
        if isinstance(contract, dict) and contract.get("lane") == "fast":
            violations.extend(
                fast_lane_violations(repo_dir, base_sha, head_sha, config, contract)
            )
        violations.extend(
            contract_scope_violations(repo_dir, base_sha, head_sha, contract)
        )
        violations.extend(archive_tree_violations(repo_dir, head_sha))
    except (GitCommandError, LockedPathError) as exc:
        git_static_failed = True
        detail = getattr(exc, "stderr", "") or str(exc)
        violations.append(violation("GIT_ERROR", detail.strip()[:400]))

    is_valid_fast_lane = (
        isinstance(contract, dict)
        and contract.get("lane") == "fast"
        and contract.get("change_type") == "docs_only"
        and not any(
            v.get("code") in {"FAST_LANE_PATH_VIOLATION", "LOCKED_PATH_VIOLATION"}
            for v in violations
        )
    )
    if not git_static_failed and config is not None and not is_valid_fast_lane:
        try:
            ts_res = evaluate_treesitter_static_gate(
                repo_dir, base_sha, head_sha, config, contract
            )
            violations.extend(ts_res["violations"])
            violations.extend(
                _missing_unit_tests_violations(config, contract, diff_entries)
            )
        except LockedPathError as exc:
            violations.append(
                violation("CONFIG_SCHEMA_INVALID", f"invalid static_policy glob: {exc}")
            )
        except GitCommandError as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            violations.append(violation("GIT_ERROR", detail.strip()[:400]))

    result = gate_result(
        merge_results(gate_result(violations))["violations"],
        base_sha=base_sha,
        head_sha=head_sha,
        changed_paths=changed,
        effective_locked_paths=effective_locked_paths(config, contract),
    )
    if as_json:
        click.echo(dump_json(result), nl=False)
    else:
        for item in result["violations"]:
            path = item.get("path") or "-"
            click.echo(f"FAIL {item.get('code')} [{path}] {item.get('message')}")
        if result["passed"]:
            click.echo("OK static policy gate passed")
    if not result["passed"]:
        raise click.exceptions.Exit(1)


@cli.command("redteam-selftest", hidden=True)
@click.option("--cases", "cases_path", required=True)
@click.option("--out", "out_path", required=True)
def redteam_selftest_command(cases_path: str, out_path: str) -> None:
    """Run the private bootstrap harness cases through production gates."""

    result = run_redteam_selftest(cases_path, out_path)
    click.echo(
        f"wrote {pathlib.Path(out_path) / 'results.json'} "
        f"({len(result.get('cases', []))} cases)"
    )


from .v2.cli_commands import register_v2_commands
register_v2_commands(cli)


def main(args: list[str] | None = None) -> None:
    cli.main(args=args, prog_name="oracle-gate", standalone_mode=True)


if __name__ == "__main__":
    main()
