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
from .locked_paths import GitCommandError, LockedPathError, git_show
from .projector import (
    project_public_packet,
    render_packet_markdown,
    render_phase_a_summary,
)
from .redteam_selftest import run_redteam_selftest
from .results import gate_result, merge_results, violation
from .schemas import validate_schema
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

    if config is not None:
        try:
            ts_res = evaluate_treesitter_static_gate(
                repo_dir, base_sha, head_sha, config, contract
            )
            violations.extend(ts_res["violations"])
        except (GitCommandError, LockedPathError) as exc:
            detail = getattr(exc, "stderr", "") or str(exc)
            violations.append(violation("GIT_ERROR", detail.strip()[:400]))

    result = gate_result(
        merge_results(gate_result(violations))["violations"],
        base_sha=base_sha,
        head_sha=head_sha,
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


def _select_completed_check_run(runs: list[Any]) -> dict[str, Any] | None:
    """Pick the completed check run the lease-reclaim ledger should record."""

    completed: list[tuple[int, dict[str, Any]]] = []
    for index, run in enumerate(runs):
        if not isinstance(run, dict):
            continue
        if run.get("status") == "completed" or (
            run.get("status") is None and run.get("conclusion") is not None
        ):
            completed.append((index, run))
    if not completed:
        return None
    grade_runs = [(i, r) for i, r in completed if r.get("name") == "oracle-grade"]
    pool = grade_runs or completed

    def _sort_key(item: tuple[int, dict[str, Any]]) -> tuple[str, int, int]:
        index, run = item
        stamp = str(run.get("completed_at") or run.get("started_at") or "")
        identifier = run.get("id")
        return (stamp, identifier if isinstance(identifier, int) else -1, index)

    return dict(max(pool, key=_sort_key)[1])


def _runs_from_payload(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return list(payload)
    if isinstance(payload, dict):
        runs = payload.get("check_runs")
        if isinstance(runs, list):
            return list(runs)
        if payload.get("status") is not None or payload.get("conclusion") is not None:
            return [payload]
        single = payload.get("check_run")
        if isinstance(single, dict):
            return [single]
    return []


def _build_check_run_lookup(
    *,
    api_fixture: str | None = None,
    target_repo: str | None = None,
    github_token: str | None = None,
    api_base: str = "https://api.github.com",
) -> Any:
    """Build a ``check_run_lookup(sha)`` callback backed by ``GitHubClient``.

    Supports the offline ``--api-fixture`` mode used by CI/tests and live
    GitHub Check Runs REST lookups when a token is available.  Expired-lease
    reclaim needs this to record the actual PASS/FAIL verdict the dead run
    posted instead of always refunding as an outage.
    """

    from .deploy import GitHubClient

    client: Any = None
    if api_fixture:
        try:
            client = GitHubClient.from_fixture(api_fixture)
        except Exception:
            client = None
    elif github_token:
        client = GitHubClient(token=github_token, api_base=api_base)
    if client is None:
        return None

    def _lookup(sha: str) -> dict[str, Any] | None:
        try:
            payload: Any = None
            if target_repo:
                import urllib.parse

                quoted_repo = urllib.parse.quote(str(target_repo), safe="/")
                quoted_sha = urllib.parse.quote(str(sha), safe="")
                try:
                    payload = client.get(
                        f"/repos/{quoted_repo}/commits/{quoted_sha}/check-runs?per_page=100"
                    )
                except Exception:
                    payload = None
            if payload is None and getattr(client, "fixture", None) is not None:
                fixture = client.fixture if isinstance(client.fixture, dict) else {}
                needle = f"/commits/{sha}/check-runs"
                for key in fixture:
                    if needle in str(key):
                        payload = client.get(str(key))
                        break
                if payload is None:
                    payload = fixture.get("check_runs") or fixture.get("check_run")
                if payload is None:
                    for value in fixture.values():
                        if isinstance(value, dict) and isinstance(value.get("check_runs"), list):
                            if _runs_from_payload(value):
                                payload = value
                                break
                if payload is None and (
                    fixture.get("status") is not None or fixture.get("conclusion") is not None
                ):
                    payload = fixture
            if payload is None:
                return None
            return _select_completed_check_run(_runs_from_payload(payload))
        except Exception:
            return None

    return _lookup


@cli.command("job-r")
@click.option("--repo-dir", "--repo", "repo_dir", default=".", show_default=True, help="Target git repository path.")
@click.option("--contract", "contract_path", required=True, help="contract.yaml path.")
@click.option("--state", "--state-file", "state_path", required=True, help="State-branch state file path.")
@click.option("--pr-number", "pr_number", type=int, required=True, help="Pull request number.")
@click.option("--head-sha", "head_sha", required=True, help="Graded PR head SHA.")
@click.option("--run-id", "run_id", default="1", show_default=True, help="Workflow run id.")
@click.option("--work-dir", "work_dir", default="work", show_default=True, help="Archive export work directory.")
@click.option("--out", "out_path", default=None, help="Write handoff JSON manifest to this path.")
@click.option("--base-sha", "base_sha", default=None, help="Graded base SHA override.")
@click.option("--pr-meta", "pr_meta_path", default=None, help="Optional PR metadata JSON/YAML file.")
@click.option("--issue-meta", "issue_meta_path", default=None, help="Optional issue metadata JSON/YAML file.")
@click.option("--owner-login", "owner_login", default=None)
@click.option("--judge-app-login", "judge_app_login", default=None)
@click.option("--verify-pr-ref", is_flag=True, default=False)
@click.option("--regressions-sha", "regressions_sha", default="")
@click.option("--engine-lock-sha", "engine_lock_sha", default="")
@click.option("--oracle-repo-sha", "oracle_repo_sha", default="")
@click.option("--opaque-hashes", is_flag=True, default=False)
@click.option("--api-fixture", "api_fixture", default=None, help="Offline GitHub API fixture JSON for check-run lookups.")
@click.option("--target-repo", "target_repo", default=None, help="Target repository slug (owner/name) for check-run lookups.")
@click.option("--github-token", "github_token", default=None, envvar="GITHUB_TOKEN", help="GitHub token for live check-run lookups.")
@click.option("--api-base", "api_base", default="https://api.github.com", show_default=True)
@click.option("--json", "as_json", is_flag=True, default=False)
def job_r_command(
    repo_dir: str,
    contract_path: str,
    state_path: str,
    pr_number: int,
    head_sha: str,
    run_id: str,
    work_dir: str,
    out_path: str | None,
    base_sha: str | None,
    pr_meta_path: str | None,
    issue_meta_path: str | None,
    owner_login: str | None,
    judge_app_login: str | None,
    verify_pr_ref: bool,
    regressions_sha: str,
    engine_lock_sha: str,
    oracle_repo_sha: str,
    opaque_hashes: bool,
    api_fixture: str | None,
    target_repo: str | None,
    github_token: str | None,
    api_base: str,
    as_json: bool,
) -> None:
    """Run trusted Job R (resolve-and-stage) and write the handoff JSON."""

    from .job_r import run_job_r

    pr_meta = _load(pr_meta_path, "pr_meta") if pr_meta_path else None
    issue_meta = _load(issue_meta_path, "issue_meta") if issue_meta_path else None
    repo_slug = target_repo
    if repo_slug is None:
        for _candidate in (contract_path, state_path):
            try:
                _loaded = load_structured_file(_candidate)
            except Exception:
                continue
            if isinstance(_loaded, dict):
                _slug = _loaded.get("target_repo")
                if isinstance(_slug, str) and _slug.strip():
                    repo_slug = _slug
                    break
    check_run_lookup = _build_check_run_lookup(
        api_fixture=api_fixture,
        target_repo=repo_slug,
        github_token=github_token,
        api_base=api_base,
    )
    manifest = run_job_r(
        repo_dir,
        contract_path,
        state_path,
        pr_number,
        head_sha,
        run_id,
        work_dir,
        pr_meta=pr_meta if isinstance(pr_meta, dict) else None,
        issue_meta=issue_meta if isinstance(issue_meta, dict) else None,
        owner_login=owner_login,
        judge_app_login=judge_app_login,
        base_sha=base_sha,
        verify_pr_ref=verify_pr_ref,
        regressions_sha=regressions_sha or "",
        engine_lock_sha=engine_lock_sha or "",
        oracle_repo_sha=oracle_repo_sha or "",
        opaque_hashes=opaque_hashes,
        check_run_lookup=check_run_lookup,
    )
    text = dump_json(manifest)
    if out_path:
        target = _write_text(out_path, text)
        click.echo(f"wrote {target}")
    if as_json:
        click.echo(text, nl=False)
    else:
        click.echo(f"job-r status: {manifest.get('status')}")
        click.echo(f"skip_job_g: {manifest.get('skip_job_g')}")
        if manifest.get("external_id"):
            click.echo(f"external_id: {manifest.get('external_id')}")
    if not manifest.get("passed"):
        raise click.exceptions.Exit(1)


@cli.command("job-g")
@click.option(
    "--step",
    "step",
    type=click.Choice(["build", "prepare", "grade", "verdict", "all"]),
    default="all",
    show_default=True,
    help="Job G step to run.",
)
@click.option("--contract", "contract_path", default=None)
@click.option("--config", "config_path", default=None)
@click.option("--state", "--state-file", "state_path", default=None)
@click.option("--handoff", "--manifest", "handoff_path", default=None, help="Job R handoff JSON file.")
@click.option("--work-dir", "work_dir", default=".", show_default=True)
@click.option("--out-dir", "out_dir", default=None)
@click.option("--repo-dir", "--workspace", "--sut-workspace", "workspace_dir", default=None)
@click.option("--rc-workspace", "rc_workspace_dir", default=None)
@click.option("--sut-archive", "sut_archive", default=None)
@click.option("--sut-archive-sha256", "sut_archive_sha256", default=None)
@click.option("--rc-archive", "rc_archive", default=None)
@click.option("--rc-archive-sha256", "rc_archive_sha256", default=None)
@click.option("--oracle-repo-dir", "oracle_repo_dir", default=None)
@click.option("--engine-lock", "engine_lock_path", default=None)
@click.option("--regressions-dir", "regressions_dir", default=None)
@click.option("--raw-results", "--raw-bundle", "--grade-result", "raw_results_path", default=None)
@click.option("--fencing-token", "fencing_token", default=None)
@click.option("--attempt-id", "attempt_id", default=None)
@click.option("--run-id", "run_id", default=None)
@click.option("--head-sha", "head_sha", default=None)
@click.option("--base-sha", "base_sha", default=None)
@click.option("--head-tree-sha", "head_tree_sha", default=None)
@click.option("--content-id", "content_id", default=None)
@click.option("--contract-sha256", "contract_sha256", default=None)
@click.option("--regressions-sha", "regressions_sha", default=None)
@click.option("--engine-lock-sha", "engine_lock_sha", default=None)
@click.option("--oracle-repo-sha", "oracle_repo_sha", default=None)
@click.option("--ephemeral-seed", "ephemeral_seed", default=None)
@click.option("--current-main-sha", "current_main_sha", default=None)
@click.option("--api-fixture", "api_fixture", default=None)
@click.option("--skip-presign-verify", "skip_presign_verify", is_flag=True, default=False)
@click.option("--pr-number", "pr_number", type=int, default=None)
@click.option("--pr-state", "pr_state", default=None)
@click.option("--pr-head-sha", "pr_head_sha", default=None)
@click.option("--dataset-root", "dataset_roots", multiple=True)
@click.option("--private-out-dir", "private_out_dir", default=None)
@click.option("--local", "local_mode", is_flag=True, default=False)
@click.option("--json", "as_json", is_flag=True, default=False)
@click.option("--out", "out_path", default=None, help="Write result JSON to this path.")
def job_g_command(
    step: str,
    contract_path: str | None,
    config_path: str | None,
    state_path: str | None,
    handoff_path: str | None,
    work_dir: str,
    out_dir: str | None,
    workspace_dir: str | None,
    rc_workspace_dir: str | None,
    sut_archive: str | None,
    sut_archive_sha256: str | None,
    rc_archive: str | None,
    rc_archive_sha256: str | None,
    oracle_repo_dir: str | None,
    engine_lock_path: str | None,
    regressions_dir: str | None,
    raw_results_path: str | None,
    fencing_token: str | None,
    attempt_id: str | None,
    run_id: str | None,
    head_sha: str | None,
    base_sha: str | None,
    head_tree_sha: str | None,
    content_id: str | None,
    contract_sha256: str | None,
    regressions_sha: str | None,
    engine_lock_sha: str | None,
    oracle_repo_sha: str | None,
    ephemeral_seed: str | None,
    current_main_sha: str | None,
    api_fixture: str | None,
    skip_presign_verify: bool,
    pr_number: int | None,
    pr_state: str | None,
    pr_head_sha: str | None,
    dataset_roots: tuple[str, ...],
    private_out_dir: str | None,
    local_mode: bool,
    as_json: bool,
    out_path: str | None,
) -> None:
    """Run Job G build/grade/verdict steps or the full pipeline."""

    from .job_g import (
        load_regressions,
        run_job_g_pipeline,
        run_job_g_step1_build,
        run_job_g_step2a_prepare_oracle,
        run_job_g_step2b_grade,
        run_job_g_step3_verdict,
    )

    contract = _load(contract_path, "contract") if contract_path else None
    config = _load(config_path, "config") if config_path else None
    state = _load(state_path, "state") if state_path else None
    handoff = _load(handoff_path, "handoff") if handoff_path else None
    if not isinstance(contract, dict):
        contract = {}
    if not isinstance(config, dict):
        config = {}
    if not isinstance(state, dict):
        state = None
    if not isinstance(handoff, dict):
        handoff = {}
    if state is None and isinstance(handoff.get("state"), dict):
        state = handoff["state"]
    raw_bundle = _load(raw_results_path, "raw_results") if raw_results_path else None
    pr_snapshot: dict[str, Any] | None = None
    if pr_state is not None or pr_head_sha is not None:
        pr_snapshot = {}
        if pr_state is not None:
            pr_snapshot["state"] = pr_state
        if pr_head_sha is not None:
            pr_snapshot["head"] = {"sha": pr_head_sha}
    fixture_pr_lookup: Any = None
    fixture_main_lookup: Any = None
    if api_fixture:
        fixture_data = _load(api_fixture, "api_fixture")
        if not isinstance(fixture_data, dict):
            fixture_data = {}
        _fx_pr = fixture_data.get("pr") if isinstance(fixture_data.get("pr"), dict) else None
        if _fx_pr is None and isinstance(fixture_data.get("pull_request"), dict):
            _fx_pr = fixture_data.get("pull_request")
        if _fx_pr is None and isinstance(fixture_data.get("head"), dict) and fixture_data.get("state") is not None:
            _fx_pr = fixture_data
        if _fx_pr is None:
            _fx_state = fixture_data.get("pr_state") or fixture_data.get("state")
            _fx_head = fixture_data.get("pr_head_sha") or fixture_data.get("head_sha")
            if _fx_state is not None or _fx_head is not None:
                _fx_pr = {}
                if _fx_state is not None:
                    _fx_pr["state"] = _fx_state
                if _fx_head is not None:
                    _fx_pr["head"] = {"sha": _fx_head}
        _fx_main = (
            fixture_data.get("current_main_sha")
            or fixture_data.get("main_sha")
            or fixture_data.get("current_main")
            or fixture_data.get("main")
            or fixture_data.get("base")
        )
        if isinstance(_fx_main, dict):
            _fx_main = _fx_main.get("sha") or _fx_main.get("head_sha")
        fixture_pr_lookup = (lambda *a, _v=_fx_pr: _v)
        fixture_main_lookup = (lambda *a, _v=_fx_main: _v)
    common: dict[str, Any] = {
        "work_dir": work_dir,
    }
    if step == "build":
        result = run_job_g_step1_build(
            workspace_dir,
            config or None,
            sut_archive=sut_archive,
            sut_archive_sha256=sut_archive_sha256,
            rc_archive=rc_archive,
            rc_archive_sha256=rc_archive_sha256,
            rc_workspace_dir=rc_workspace_dir,
            target_repo=str(contract.get("target_repo") or "") or None,
            handoff=handoff,
            **common,
        )
    elif step == "prepare":
        result = run_job_g_step2a_prepare_oracle(
            oracle_repo_dir,
            config or None,
            engine_lock_path=engine_lock_path,
            expected_engine_lock_sha=engine_lock_sha,
            expected_oracle_repo_sha=oracle_repo_sha,
            expected_regressions_sha=regressions_sha,
            regressions_dir=regressions_dir,
            handoff=handoff,
            **common,
        )
    elif step == "grade":
        rows, _code, _msg = load_regressions(None, regressions_dir)
        result = run_job_g_step2b_grade(
            contract or None,
            config or None,
            workspace_dir=workspace_dir,
            rc_workspace_dir=rc_workspace_dir,
            repo_dir=workspace_dir,
            base_sha=base_sha,
            head_sha=head_sha,
            regressions=rows,
            ephemeral_seed=ephemeral_seed,
            contract_sha256=contract_sha256,
            dataset_roots=list(dataset_roots) or None,
            private_out_dir=private_out_dir or out_dir,
            local=True if local_mode else None,
            handoff=handoff,
            **common,
        )
    elif step == "verdict":
        result = run_job_g_step3_verdict(
            contract or None,
            config or None,
            state=state,
            state_path=state_path,
            raw_bundle=raw_bundle if isinstance(raw_bundle, dict) else None,
            handoff=handoff,
            attempt_id=attempt_id,
            run_id=run_id,
            fencing_token=fencing_token,
            graded_head_sha=head_sha,
            graded_base_sha=base_sha,
            head_tree_sha=head_tree_sha,
            contract_sha256=contract_sha256,
            regressions_sha=regressions_sha,
            engine_lock_sha=engine_lock_sha,
            content_id=content_id,
            pr=pr_snapshot,
            pr_lookup=fixture_pr_lookup,
            main_sha_lookup=fixture_main_lookup,
            require_presign_verify=not skip_presign_verify,
            current_main_sha=current_main_sha,
            private_out_dir=private_out_dir or out_dir,
            **common,
        )
    else:
        result = run_job_g_pipeline(
            contract or None,
            config or None,
            handoff=handoff,
            state=state,
            state_path=state_path,
            work_dir=work_dir,
            workspace_dir=workspace_dir,
            rc_workspace_dir=rc_workspace_dir,
            sut_archive=sut_archive,
            sut_archive_sha256=sut_archive_sha256,
            rc_archive=rc_archive,
            rc_archive_sha256=rc_archive_sha256,
            oracle_repo_dir=oracle_repo_dir,
            engine_lock_path=engine_lock_path,
            regressions_dir=regressions_dir,
            fencing_token=fencing_token,
            attempt_id=attempt_id,
            run_id=run_id,
            head_sha=head_sha,
            base_sha=base_sha,
            head_tree_sha=head_tree_sha,
            content_id=content_id,
            contract_sha256=contract_sha256,
            regressions_sha=regressions_sha,
            engine_lock_sha=engine_lock_sha,
            oracle_repo_sha=oracle_repo_sha,
            ephemeral_seed=ephemeral_seed,
            current_main_sha=current_main_sha,
            pr_lookup=fixture_pr_lookup,
            main_sha_lookup=fixture_main_lookup,
            pr=pr_snapshot,
            require_presign_verify=not skip_presign_verify,
            dataset_roots=list(dataset_roots) or None,
            private_out_dir=private_out_dir,
            out_dir=out_dir,
            local=True if local_mode else None,
        )

    try:
        text = dump_json(result)
    except (TypeError, ValueError):
        text = dump_json(
            {
                "passed": result.get("passed"),
                "verdict": result.get("verdict"),
                "status": result.get("status"),
                "external_id": result.get("external_id"),
                "lease_released": result.get("lease_released"),
                "public_grade_payload": result.get("public_grade_payload"),
            }
        )
    if out_path:
        target = _write_text(out_path, text)
        click.echo(f"wrote {target}")
    if as_json:
        click.echo(text, nl=False)
    else:
        click.echo(f"job-g step={step} verdict={result.get('verdict')} status={result.get('status')}")
        if result.get("external_id"):
            click.echo(f"external_id: {result.get('external_id')}")
    if not result.get("passed"):
        raise click.exceptions.Exit(1)


@cli.command("release-lease")
@click.option("--state", "--state-file", "state_path", required=True)
@click.option("--fencing-token", "fencing_token", default=None)
@click.option("--only-if-no-handoff", is_flag=True, default=False)
@click.option("--job-status", "job_status", default=None)
@click.option("--skip-job-g", "skip_job_g", is_flag=False, flag_value=True, default=False)
@click.option("--out", "out_path", default=None, help="Write updated state here instead of the state file.")
@click.option("--json", "as_json", is_flag=True, default=False)
def release_lease_command(
    state_path: str,
    fencing_token: str | None,
    only_if_no_handoff: bool,
    job_status: str | None,
    skip_job_g: bool,
    out_path: str | None,
    as_json: bool,
) -> None:
    """Release the CAS lease, optionally only when no Job G handoff occurred."""

    from .ledger import release_lease, release_lease_if_no_handoff

    state = _load(state_path, "state")
    if not isinstance(state, dict):
        _exit_fail("error: state must be a mapping")
    token = fencing_token
    if token is None or (isinstance(token, str) and not token.strip()):
        _exit_fail("error: --fencing-token is required")
    if only_if_no_handoff:
        result = release_lease_if_no_handoff(
            state,
            token,
            job_status=job_status or "failure",
            skip_job_g=bool(skip_job_g),
        )
    else:
        result = release_lease(state, token)
    target = _write_state(out_path or state_path, state)
    payload = {
        "released": bool(result.get("released")),
        "reason": result.get("reason"),
        "retained_for_job_g": bool(result.get("retained_for_job_g", False)),
        "state_path": str(target),
    }
    if as_json:
        click.echo(dump_json(payload), nl=False)
    else:
        click.echo(f"wrote {target}")
        click.echo(f"released: {payload['released']}")
    if result.get("reason") == "FENCING_TOKEN_MISMATCH":
        raise click.exceptions.Exit(1)


@cli.command("run-red-proof")
@click.option("--contract", "contract_path", required=True)
@click.option("--config", "config_path", default=None)
@click.option("--state", "--state-file", "state_path", default=None)
@click.option("--repo-dir", "--workspace", "--sut-workspace", "workspace_dir", default=None)
@click.option("--work-dir", "work_dir", default=None)
@click.option("--out", "out_path", default=None)
@click.option("--opaque-hashes", is_flag=True, default=False)
@click.option("--regressions-dir", "regressions_dir", default=None)
@click.option("--oracle-repo-dir", "oracle_repo_dir", default=None)
@click.option("--engine-lock", "engine_lock_path", default=None)
@click.option("--base-sha", "base_sha", default=None)
@click.option("--main-sha", "main_sha", default=None)
@click.option("--dataset-root", "dataset_roots", multiple=True)
@click.option("--ephemeral-seed", "ephemeral_seed", default=None)
@click.option("--local", "local_mode", is_flag=True, default=False)
@click.option("--json", "as_json", is_flag=True, default=False)
def run_red_proof_command(
    contract_path: str,
    config_path: str | None,
    state_path: str | None,
    workspace_dir: str | None,
    work_dir: str | None,
    out_path: str | None,
    opaque_hashes: bool,
    regressions_dir: str | None,
    oracle_repo_dir: str | None,
    engine_lock_path: str | None,
    base_sha: str | None,
    main_sha: str | None,
    dataset_roots: tuple[str, ...],
    ephemeral_seed: str | None,
    local_mode: bool,
    as_json: bool,
) -> None:
    """Run the build-first validate-contract Red Proof against target main."""

    from .validate_contract_runner import run_build_first_validate_contract

    contract = _load(contract_path, "contract")
    config = _load(config_path, "config") if config_path else None
    state = _load(state_path, "state") if state_path else None
    try:
        contract_bytes = pathlib.Path(contract_path).read_bytes()
    except OSError:
        contract_bytes = None
    result = run_build_first_validate_contract(
        contract if isinstance(contract, dict) else None,
        config if isinstance(config, dict) else None,
        contract_bytes=contract_bytes,
        state=state if isinstance(state, dict) else None,
        workspace_dir=workspace_dir,
        base_sha=base_sha,
        main_sha=main_sha,
        regressions_dir=regressions_dir,
        oracle_repo_dir=oracle_repo_dir,
        engine_lock_path=engine_lock_path,
        dataset_roots=list(dataset_roots) or None,
        ephemeral_seed=ephemeral_seed,
        opaque_hashes=opaque_hashes,
        work_dir=work_dir,
        local=True if local_mode else None,
    )
    try:
        text = dump_json(result)
    except (TypeError, ValueError):
        text = dump_json({"passed": result.get("passed"), "verdict": result.get("verdict"), "violations": result.get("violations")})
    if out_path:
        target = _write_text(out_path, text)
        click.echo(f"wrote {target}")
    if as_json:
        click.echo(text, nl=False)
    else:
        for item in result.get("violations") or []:
            click.echo(f"FAIL {item.get('code')} {item.get('message')}")
        if result.get("passed"):
            click.echo("OK build-first red proof passed")
    if not result.get("passed"):
        raise click.exceptions.Exit(1)


@cli.command("twin-serve")
@click.option("--registry-model", "--model", "registry_model", required=True)
@click.option("--vendor-schema", "vendor_schema", default=None)
@click.option("--registry-base-dir", "registry_base_dir", default=None)
@click.option("--uds-path", "--socket", "uds_path", default=None)
@click.option("--data-host", "data_host", default="127.0.0.1", show_default=True)
@click.option("--data-port", "data_port", type=int, default=None)
@click.option("--hmac-secret", "hmac_secret", default=None)
@click.option("--initial-scenario", "initial_scenario", default=None)
@click.option("--once", is_flag=True, default=False, help="Start, report readiness, and stop.")
def twin_serve_command(
    registry_model: str,
    vendor_schema: str | None,
    registry_base_dir: str | None,
    uds_path: str | None,
    data_host: str,
    data_port: int | None,
    hmac_secret: str | None,
    initial_scenario: str | None,
    once: bool,
) -> None:
    """Serve a Digital Twin (UDS control plane + TCP data plane)."""

    from .uds_twin import DigitalTwinServer

    kwargs: dict[str, Any] = {}
    if vendor_schema is not None:
        kwargs["vendor_schema"] = vendor_schema
    if uds_path is not None:
        kwargs["uds_path"] = uds_path
    if data_port is not None:
        kwargs["data_port"] = data_port
    if hmac_secret is not None:
        kwargs["hmac_secret"] = hmac_secret
    if initial_scenario is not None:
        kwargs["initial_scenario"] = initial_scenario
    server = DigitalTwinServer(
        registry_model,
        registry_base_dir=registry_base_dir,
        data_host=data_host,
        **kwargs,
    )
    with server:
        click.echo(
            f"twin ready: uds={server.uds_path} data={server.base_url} port={server.data_port}",
            err=False,
        )
        if once:
            return
        try:
            import threading

            threading.Event().wait()
        except KeyboardInterrupt:
            return


@cli.command("render-workflow")
@click.argument("workflow_arg", required=False, default=None)
@click.option(
    "--kind",
    "--workflow",
    "kind_option",
    default=None,
    help="validate-contract or grade (overrides the positional argument).",
)
@click.option("--topology", type=click.Choice(["A", "B"]), default="A", show_default=True)
@click.option("--oracle-env", "--environment", "oracle_env", default=None)
@click.option("--out", "out_path", default=None)
def render_workflow_command(
    workflow_arg: str | None,
    kind_option: str | None,
    topology: str,
    oracle_env: str | None,
    out_path: str | None,
) -> None:
    """Render a canonical ORACLE_REPO workflow YAML to stdout or --out."""

    from .validate_contract_runner import render_grade_workflow, render_validate_contract_workflow

    kind_raw = (kind_option or workflow_arg or "validate-contract").strip().lower()
    kind_raw = kind_raw.replace("_", "-")
    if kind_raw.endswith(".yml"):
        kind_raw = kind_raw[: -len(".yml")]
    if kind_raw.endswith(".yaml"):
        kind_raw = kind_raw[: -len(".yaml")]
    if kind_raw in {"validate-contract", "validate", "contract"}:
        text = render_validate_contract_workflow(topology=topology, oracle_env=oracle_env)
    elif kind_raw == "grade":
        text = render_grade_workflow(oracle_env=oracle_env)
    else:
        _exit_fail(f"error: unknown workflow {kind_raw!r}; expected validate-contract or grade")
        return
    if out_path:
        target = _write_text(out_path, text)
        click.echo(f"wrote {target}")
    else:
        click.echo(text, nl=False)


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


def main(args: list[str] | None = None) -> None:
    cli.main(args=args, prog_name="oracle-gate", standalone_mode=True)


if __name__ == "__main__":
    main()
