"""Build-first ``validate-contract`` runner and workflow renderers.

Implements SPEC sections 2.2 Stage 3, 4.2.1 and 1.4: the target repository at
``main`` is built first by the zero-secret Step 1 builder, the oracle side is
prepared by Step 2a, and every private holdout is graded offline in Step 2b
before the production ``validate_contract`` Red-Proof decision engine runs
over the observed classifications.  Workflow YAML lives only as text rendered
by this module -- never as files under the workflows directory.
"""

from __future__ import annotations

import copy
import pathlib
from typing import Any, Callable, Mapping, Sequence

from .contract_validator import validate_contract
from .hypothesis_grader import grade_contract_holdouts
from .job_g import load_regressions, run_job_g_step1_build, run_job_g_step2a_prepare_oracle
from .seams import create_seam_invoker
from .yaml_io import StrictLoadError, dump_yaml, load_structured_file, load_yaml_text, sha256_bytes


def _load_contract_and_bytes(contract: Any, contract_path: Any, kwargs: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    path_in = contract_path or kwargs.pop("contract_file", None) or kwargs.pop("path", None)
    if isinstance(contract, (str, pathlib.Path)):
        path_in = contract
        contract = None
    contract_bytes: bytes | None = kwargs.pop("contract_bytes", None)
    if path_in is not None:
        p = pathlib.Path(str(path_in))
        if p.is_file():
            raw = p.read_bytes()
            if contract_bytes is None:
                contract_bytes = raw
            if not isinstance(contract, Mapping):
                try:
                    loaded = load_structured_file(p)
                except Exception:
                    loaded = None
                if isinstance(loaded, Mapping):
                    contract = dict(loaded)
    contract_dict: dict[str, Any] = dict(contract) if isinstance(contract, Mapping) else {}
    if contract_bytes is None:
        contract_bytes = dump_yaml(contract_dict).encode("utf-8") if contract_dict else b""
    return contract_dict, contract_bytes


def _load_config_value(config: Any, path_in: Any) -> dict[str, Any]:
    if isinstance(config, Mapping):
        return dict(config)
    target = config if isinstance(config, (str, pathlib.Path)) else path_in
    if target is not None:
        p = pathlib.Path(str(target))
        if p.is_file():
            try:
                loaded = load_structured_file(p)
            except Exception:
                return {}
            return dict(loaded) if isinstance(loaded, Mapping) else {}
    return {}


def _load_state_value(state: Any, path_in: Any) -> dict[str, Any] | None:
    if isinstance(state, Mapping):
        return dict(state)
    target = state if isinstance(state, (str, pathlib.Path)) else path_in
    if target is not None:
        p = pathlib.Path(str(target))
        if p.is_file():
            try:
                loaded = load_structured_file(p)
            except Exception:
                return None
            return dict(loaded) if isinstance(loaded, Mapping) else None
    return None


def _ac_map(contract: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    packet = contract.get("public_packet")
    if isinstance(packet, Mapping):
        for ac in packet.get("acceptance_criteria") or []:
            if isinstance(ac, Mapping) and isinstance(ac.get("id"), str):
                out[ac["id"]] = ac
    return out


def _case_index(contract: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for oracle_key in ("private_oracle_a", "private_oracle_b"):
        oracle = contract.get(oracle_key)
        if not isinstance(oracle, Mapping):
            continue
        for section in ("concrete_cases", "property_generators"):
            for row in oracle.get(section) or []:
                if isinstance(row, Mapping) and isinstance(row.get("id"), str):
                    index[row["id"]] = {
                        "ac_id": row.get("ac_id"),
                        "crash_is_defect": row.get("crash_is_defect") is True,
                        "red_proof_mode": row.get("red_proof_mode"),
                    }
    return index


def _observation_from_case(record: Mapping[str, Any], contract: Mapping[str, Any]) -> dict[str, Any]:
    status = str(record.get("status") or "ERROR").upper()
    failure = record.get("failure_class")
    obs_raw = record.get("observation") if isinstance(record.get("observation"), Mapping) else {}
    obs: dict[str, Any] = dict(obs_raw) if isinstance(obs_raw, Mapping) else {}
    if status == "PASS":
        result = "PASS"
        failure_value = None
    else:
        failure_value = str(failure or obs.get("failure_class") or "HARNESS_OR_STARTUP_FAILURE").upper()
        result = failure_value
    # Health derivation.
    healthy = obs.get("sut_healthy")
    if not isinstance(healthy, bool):
        if status == "PASS":
            healthy = True
        elif failure_value in {"BEHAVIORAL_ASSERTION_FAILURE", "MISSING_CAPABILITY"}:
            healthy = True
        elif obs.get("db_view_tampered") is True:
            healthy = True
        elif isinstance(obs.get("response"), Mapping) and isinstance(obs["response"].get("status"), int):
            healthy = True
        else:
            healthy = False
    http_status = obs.get("http_status")
    if http_status is None and isinstance(obs.get("response"), Mapping):
        http_status = obs["response"].get("status")
    exit_code = obs.get("exit_code")
    if exit_code is None and isinstance(obs.get("stdout"), Mapping):
        exit_code = obs["stdout"].get("exit_code")
    stderr_text = obs.get("stderr") if isinstance(obs.get("stderr"), str) else ""
    runtime_flag = obs.get("cli_runtime_exception")
    if not isinstance(runtime_flag, bool):
        runtime_flag = bool(
            failure_value == "BEHAVIORAL_ASSERTION_FAILURE"
            and isinstance(exit_code, int) and exit_code not in (0, None)
            and "traceback (most recent call last)" in stderr_text.lower()
        )
    boot_flag = bool(obs.get("boot_crash") or obs.get("startup_failure"))
    return {
        "case_id": record.get("id") or record.get("case_id"),
        "id": record.get("id") or record.get("case_id"),
        "ac_id": record.get("ac_id"),
        "oracle": record.get("oracle"),
        "result": result,
        "failure_class": failure_value,
        "sut_healthy": bool(healthy),
        "http_status": http_status,
        "exit_code": exit_code,
        "cli_runtime_exception": bool(runtime_flag),
        "boot_crash": boot_flag,
        "stderr_summary": stderr_text[:500],
    }


def run_build_first_validate_contract(
    contract: Any = None,
    config: Any = None,
    *,
    contract_path: Any = None,
    config_path: Any = None,
    state: Any = None,
    state_path: Any = None,
    contract_bytes: bytes | None = None,
    workspace_dir: Any = None,
    repo_dir: Any = None,
    sut_workspace_dir: Any = None,
    source_dir: Any = None,
    base_sha: str | None = None,
    main_sha: str | None = None,
    regressions: Any = None,
    regressions_dir: Any = None,
    builder: Callable[..., Any] | None = None,
    build_services: Callable[..., Any] | None = None,
    orchestrator: Any = None,
    executor: Any = None,
    invoke_seam: Callable[..., Any] | None = None,
    seam_invoker: Any = None,
    context: Any = None,
    twin_clients: Any = None,
    postgres_backend: Any = None,
    view_snapshots: Any = None,
    dataset_roots: Any = None,
    ephemeral_seed: str | None = None,
    env: Mapping[str, str] | None = None,
    oracle_repo_dir: Any = None,
    engine_lock_path: Any = None,
    trusted_images: Any = None,
    handoff: Mapping[str, Any] | None = None,
    opaque_hashes: bool = False,
    local: bool | None = None,
    mode: str | None = None,
    work_dir: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run build-first Red Proof against ``target-repo@main`` and validate.

    The workspace is the already-fetched ``main`` tree (or the extracted SUT
    archive when one is supplied).  Returns the full structured verdict plus
    every classified observation.
    """

    kwargs_local = dict(kwargs)
    if contract_bytes is not None:
        kwargs_local["contract_bytes"] = contract_bytes
    contract_dict, contract_bytes_value = _load_contract_and_bytes(contract, contract_path, kwargs_local)
    config_dict = _load_config_value(config, config_path or kwargs_local.get("config_file"))
    state_dict = _load_state_value(state, state_path or kwargs_local.get("state_file"))
    workspace_in = (
        workspace_dir or sut_workspace_dir or source_dir or repo_dir
        or kwargs_local.get("sut_workspace") or kwargs_local.get("sut_dir") or kwargs_local.get("target_dir")
    )
    workspace_path = pathlib.Path(str(workspace_in)) if workspace_in else None
    env_map = env if env is not None else kwargs_local.get("env")
    change_type = str(contract_dict.get("change_type") or "")
    lane = str(contract_dict.get("lane") or "")
    docs_exempt = change_type == "docs_only" or lane == "fast"
    bootstrap_exempt = change_type == "bootstrap"

    contract_sha = sha256_bytes(contract_bytes_value) if contract_bytes_value else ""

    # Pre-flight (schema / budgets / privacy / non-vacuity / state binding).
    try:
        preflight = validate_contract(
            contract_dict, config=config_dict or None, state=state_dict,
            contract_bytes=contract_bytes_value or None,
            red_proof=None, opaque_hashes=opaque_hashes, require_active=False,
        )
    except Exception as exc:
        preflight = {"passed": False, "violations": [{"code": "CONTRACT_INVALID", "message": type(exc).__name__, "path": ""}]}

    # Step 1: zero-secret build of target main.
    step1: dict[str, Any] = {"passed": True, "status": "SKIPPED", "skipped": True, "step": "build"}
    if not docs_exempt and not bootstrap_exempt:
        try:
            step1 = run_job_g_step1_build(
                workspace_path,
                config_dict or None,
                env=env_map if isinstance(env_map, Mapping) else None,
                handoff=handoff,
                sut_archive=kwargs_local.get("sut_archive"),
                sut_archive_sha256=kwargs_local.get("sut_archive_sha256"),
                rc_archive=kwargs_local.get("rc_archive"),
                rc_archive_sha256=kwargs_local.get("rc_archive_sha256"),
                work_dir=work_dir or kwargs_local.get("work_dir"),
                builder=builder or build_services or kwargs_local.get("builder") or ((lambda workspace_dir=None, config=None, **kw: {}) if (local or mode == "local") and not orchestrator and not executor and not kwargs_local.get("orchestrator") and not kwargs_local.get("executor") else None),
                orchestrator=orchestrator or kwargs_local.get("orchestrator"),
                executor=executor or kwargs_local.get("executor"),
            )
        except Exception as exc:
            if exc.__class__.__name__ == "SecretIsolationError":
                step1 = {"passed": False, "status": "SECRET_ISOLATION_VIOLATION", "code": "SECRET_ISOLATION_VIOLATION",
                         "failure_class": "HARNESS_OR_STARTUP_FAILURE", "step": "build"}
            else:
                step1 = {"passed": False, "status": "SUT_BUILD_FAILED", "code": "SUT_BUILD_FAILED",
                         "failure_class": "SUT_BUILD_FAILED", "chargeable": True, "step": "build",
                         "error_type": type(exc).__name__}
    sut_workspace = step1.get("sut_workspace_dir") or (str(workspace_path) if workspace_path else None)
    if sut_workspace:
        workspace_path = pathlib.Path(str(sut_workspace))
    if not config_dict and workspace_path is not None:
        loaded_cfg = _load_config_value(None, workspace_path / "oracle.config.yaml")
        if loaded_cfg:
            config_dict = loaded_cfg

    # Step 2a: oracle preparation when an oracle side is supplied; otherwise
    # load pure-data regressions directly.
    step2a: dict[str, Any]
    regressions_list: list[dict[str, Any]] = []
    oracle_supplied = bool(oracle_repo_dir or engine_lock_path or trusted_images or kwargs_local.get("oracle_dir"))
    if oracle_supplied:
        step2a = run_job_g_step2a_prepare_oracle(
            oracle_repo_dir or kwargs_local.get("oracle_dir"),
            config_dict or None,
            engine_lock_path=engine_lock_path,
            regressions=regressions,
            regressions_dir=regressions_dir or kwargs_local.get("regressions_dir"),
            trusted_images=trusted_images,
            executor=executor or kwargs_local.get("executor"),
            env=env_map if isinstance(env_map, Mapping) else None,
            handoff=handoff,
        )
        if isinstance(step2a.get("regressions"), list):
            regressions_list = list(step2a["regressions"])
    else:
        rows, err_code, _err = load_regressions(regressions, regressions_dir or kwargs_local.get("regressions_dir"))
        regressions_list = rows
        step2a = {
            "passed": err_code is None, "status": "PASS" if err_code is None else err_code,
            "code": err_code, "step": "prepare_oracle", "regressions": rows,
            "secrets": "GITHUB_TOKEN_ONLY",
        }

    # Step 2b: grade every holdout against main (skipped for docs-only).
    grade: dict[str, Any] | None = None
    cases: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    regression_observations: list[dict[str, Any]] = []
    if not docs_exempt and not bootstrap_exempt and step1.get("passed", True) and step2a.get("passed", True):
        roots_in = dataset_roots if dataset_roots is not None else kwargs_local.get("dataset_roots")
        roots: list[pathlib.Path] = []
        if roots_in is not None:
            if isinstance(roots_in, (str, pathlib.Path)):
                roots_in = [roots_in]
            roots = [pathlib.Path(str(r)) for r in roots_in]
        elif workspace_path is not None:
            for cand in (workspace_path / "datasets", workspace_path):
                if cand.is_dir():
                    roots.append(cand)
        created_invoker = None
        invoker: Any = seam_invoker or invoke_seam or kwargs_local.get("invoke_seam")
        if invoker is None:
            snap = view_snapshots if view_snapshots is not None else kwargs_local.get("snapshots")
            bk = postgres_backend if postgres_backend is not None else kwargs_local.get("db_backend") or kwargs_local.get("backend")
            created_invoker = create_seam_invoker(
                config_dict,
                contract=contract_dict or None,
                context=context if context is not None and not hasattr(context, "__call__") else None,
                workspace_dir=workspace_path,
                dataset_roots=roots,
                twin_clients=twin_clients if twin_clients is not None else kwargs_local.get("twins"),
                twin_servers=kwargs_local.get("twin_servers"),
                twin_base_urls=kwargs_local.get("twin_base_urls"),
                postgres_backend=bk,
                view_snapshots=snap,
                service_image_ids=step1.get("service_image_ids") or step1.get("built_images"),
                executor=executor or kwargs_local.get("executor"),
                base_url=kwargs_local.get("base_url"),
                local=local, mode=mode,
                max_case_timeout_seconds=kwargs_local.get("max_case_timeout_seconds"),
                env=env_map if isinstance(env_map, Mapping) else None,
                regressions=regressions_list,
            )
            invoker = created_invoker
        try:
            grade = grade_contract_holdouts(
                contract_dict,
                contract_sha,
                config=config_dict or None,
                invoke_seam=invoker,
                ephemeral_seed=ephemeral_seed,
                regressions=regressions_list,
                dataset_roots=roots,
                max_grade_seconds=kwargs_local.get("max_grade_seconds"),
            )
        finally:
            if created_invoker is not None and hasattr(created_invoker, "close"):
                try:
                    created_invoker.close()
                except Exception:
                    pass
        cases = list(grade.get("cases") or []) if grade else []
        acs = _ac_map(contract_dict)
        _case_index(contract_dict)
        for record in cases:
            if not isinstance(record, Mapping):
                continue
            if str(record.get("oracle") or "") == "regressions":
                regression_observations.append({
                    "id": record.get("id") or record.get("case_id"),
                    "result": "PASS" if str(record.get("status")) == "PASS" else "FAIL",
                })
                continue
            if record.get("ac_id") not in acs:
                continue
            observations.append(_observation_from_case(record, contract_dict))
    elif not docs_exempt and not bootstrap_exempt:
        # Build / prepare failure: every contract row observes as harness.
        acs = _ac_map(contract_dict)
        index = _case_index(contract_dict)
        for case_id, meta in index.items():
            ac_id = meta.get("ac_id")
            if ac_id not in acs:
                continue
            observations.append({
                "case_id": case_id, "id": case_id, "ac_id": ac_id,
                "result": "HARNESS_OR_STARTUP_FAILURE",
                "failure_class": "HARNESS_OR_STARTUP_FAILURE",
                "sut_healthy": False,
                "stderr_summary": str(step1.get("code") or step2a.get("code") or "build failed")[:500],
            })

    observed_red_proof: dict[str, Any] = {
        "observations": observations,
        "regressions": regression_observations,
    }

    validation = validate_contract(
        contract_dict,
        config=config_dict or None,
        state=state_dict,
        contract_bytes=contract_bytes_value or None,
        red_proof=observed_red_proof,
        opaque_hashes=opaque_hashes,
        require_active=False,
    )
    validation = copy.deepcopy(validation)
    violations = list(validation.get("violations") or [])
    passed = bool(validation.get("passed"))
    if not step1.get("passed", True):
        passed = False
        violations.append({
            "code": str(step1.get("code") or step1.get("failure_class") or "SUT_BUILD_FAILED"),
            "message": "build-first Step 1 build of target main failed",
            "path": "",
        })
    if not step2a.get("passed", True):
        passed = False
        violations.append({
            "code": str(step2a.get("code") or "ORACLE_VERSION_MISMATCH"),
            "message": "Step 2a oracle preparation failed",
            "path": "",
        })
    validation["passed"] = passed
    validation["violations"] = violations

    return {
        "passed": passed,
        "verdict": "PASS" if passed else "FAIL",
        "status": "PASS" if passed else "FAIL",
        "code": None if passed else (violations[0].get("code") if violations else "FAIL"),
        "validation": validation,
        "result": validation,
        "gate_result": validation,
        "violations": violations,
        "preflight": preflight,
        "red_proof": observed_red_proof,
        "observed_red_proof": observed_red_proof,
        "observations": observations,
        "regression_observations": regression_observations,
        "grade": grade,
        "grade_result": grade,
        "cases": cases,
        "step1": step1,
        "step1_build": step1,
        "step2a": step2a,
        "contract_sha256": contract_sha,
        "change_type": change_type,
        "lane": lane,
        "docs_only_exempt": bool(docs_exempt),
        "bootstrap_exempt": bool(bootstrap_exempt),
        "base_sha": base_sha or main_sha,
        "main_sha": main_sha or base_sha,
    }


# ---------------------------------------------------------------------------
# Workflow renderers (never written under .github/workflows by this module)
# ---------------------------------------------------------------------------


def _oracle_env_line(oracle_env: str | None, indent: str) -> str:
    if oracle_env:
        return f"{indent}environment: {oracle_env}\n"
    return ""


def render_validate_contract_workflow(
    *,
    topology: str = "A",
    oracle_env: str | None = None,
    oracle_environment: str | None = None,
    **kwargs: Any,
) -> str:
    """Render build-first ``ORACLE_REPO/.github/workflows/validate-contract.yml``."""

    env_value = oracle_env or oracle_environment or kwargs.get("environment")
    topo = str(topology or kwargs.get("topology") or "A").upper()
    if topo not in {"A", "B"}:
        topo = "A"
    env_line = _oracle_env_line(str(env_value) if env_value else None, "    ")
    mint_step = ""
    fetch_env_token = ""
    clone_url = '"https://github.com/${TARGET_REPO}.git"'
    if topo == "B":
        mint_step = '''      - name: Mint downscoped target token (Topology B private)
        id: target_token
        uses: actions/create-github-app-token@v2
        with:
          app-id: "${{ secrets.ORACLE_JUDGE_APP_ID }}"
          private-key: "${{ secrets.ORACLE_JUDGE_PRIVATE_KEY }}"
          permission-contents: read
          # Installation token downscoped strictly to { contents: "read" } for the target repository only.
'''
        fetch_env_token = '''          TARGET_TOKEN: "${{ steps.target_token.outputs.token }}"
'''
        clone_url = '"https://x-access-token:${TARGET_TOKEN}@github.com/${TARGET_REPO}.git"'
    text = """name: Validate Contract
"on":
  workflow_dispatch:
    inputs:
      target_repo:
        description: Target repository slug
        required: true
        type: string
      contract_ref:
        description: Contract reference on main
        required: false
        type: string
        default: main
      contract_path:
        description: Contract file path inside the oracle repository checkout
        required: false
        type: string
        default: contract.yaml
permissions:
  contents: read
jobs:
  validate-contract:
    name: validate-contract
    runs-on: ubuntu-latest
__ENV_LINE__    steps:
      - name: Provision oracle-gate
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install pinned oracle-gate
        env:
          ORACLE_REPO: "${{ github.repository }}"
        run: |
          set -euo pipefail
          pip install --no-cache-dir "oracle-gate @ git+https://github.com/${ORACLE_REPO}.git@main"
__MINT_STEP__      - name: Fetch target main into sut-main-bare
        id: fetch_target_main
        env:
          TARGET_REPO: "${{ inputs.target_repo }}"
__FETCH_TOKEN_ENV__        run: |
          set -euo pipefail
          git -c core.hooksPath=/dev/null -c core.fsmonitor=false -c core.symlinks=false -c protocol.file.allow=never clone --bare --single-branch --branch main __CLONE_URL__ sut-main-bare
          mkdir -p sut-main
          # Sterile ls-tree reconciliation through oracle-gate (export_sterile_archive verifies the tree 1:1).
          python3 -c "from oracle_gate.archive_stage import extract_verified_archive, export_sterile_archive; _info = export_sterile_archive('sut-main-bare', 'refs/heads/main', 'sut-main.tar.zst'); extract_verified_archive('sut-main.tar.zst', _info['sha256'], 'sut-main')"
      - name: Step 1 zero-secret build of target main
        id: step1_build
        continue-on-error: true
        run: |
          set -euo pipefail
          oracle-gate job-g --step build --config sut-main/oracle.config.yaml --workspace sut-main --out step1-result.json
      - name: Step 2a checkout oracle main
        uses: actions/checkout@v4
        with:
          persist-credentials: false
          ref: main
          path: oracle-repo
      - name: Step 2a checkout oracle regressions
        continue-on-error: true
        uses: actions/checkout@v4
        with:
          persist-credentials: false
          ref: regressions
          path: oracle-regressions
      - name: Step 2a build trusted grader and twin images
        id: step2a_prepare
        env:
          GITHUB_TOKEN: "${{ github.token }}"
        run: |
          set -euo pipefail
          docker build --no-cache --iidfile grader.iid --file oracle-repo/Dockerfile oracle-repo
          docker build --no-cache --iidfile twin.iid --file oracle-repo/Dockerfile oracle-repo
      - name: Step 2b offline build-first red proof
        id: step2b_grade
        env:
          TARGET_REPO: "${{ inputs.target_repo }}"
          CONTRACT_REF: "${{ inputs.contract_ref }}"
          CONTRACT_PATH: "${{ inputs.contract_path }}"
        run: |
          set -euo pipefail
          docker network create --internal "sut-net-${{ github.run_id }}-${{ github.run_attempt }}"
          trap 'docker network rm "sut-net-${{ github.run_id }}-${{ github.run_attempt }}"' EXIT
          # /run/oracle-uds is mounted only into grader and twin containers, never the SUT (sut-main).
          oracle-gate run-red-proof --contract "oracle-repo/${CONTRACT_PATH}" --config sut-main/oracle.config.yaml --workspace sut-main --regressions-dir oracle-regressions --out red-proof-result.json
"""
    return (
        text.replace("__ENV_LINE__", env_line)
        .replace("__MINT_STEP__", mint_step)
        .replace("__FETCH_TOKEN_ENV__", fetch_env_token)
        .replace("__CLONE_URL__", clone_url)
    )


def render_grade_workflow(
    *,
    oracle_env: str | None = None,
    oracle_environment: str | None = None,
    **kwargs: Any,
) -> str:
    """Render the 2-job lean ``ORACLE_REPO/.github/workflows/grade.yml``."""

    env_value = oracle_env or oracle_environment or kwargs.get("environment")
    env_line = _oracle_env_line(str(env_value) if env_value else None, "    ")
    text = """name: Grade
"on":
  workflow_dispatch:
    inputs:
      target_repo:
        description: Target repository slug
        required: true
        type: string
      pr_number:
        description: Pull request number
        required: true
        type: string
      head_sha:
        description: Graded head SHA
        required: true
        type: string
      ci_run_id:
        description: Public CI run id
        required: false
        type: string
concurrency:
  group: "grade-${{ inputs.target_repo }}-pr-${{ inputs.pr_number }}"
  cancel-in-progress: false
permissions:
  contents: write
  pull-requests: read
jobs:
  resolve-and-stage:
    name: resolve-and-stage
    runs-on: ubuntu-latest
    permissions:
      contents: write
      pull-requests: read
__ENV_LINE__    outputs:
      oracle_repo_sha: "${{ steps.job_r.outputs.oracle_repo_sha }}"
      regressions_sha: "${{ steps.job_r.outputs.regressions_sha }}"
      contract_sha256: "${{ steps.job_r.outputs.contract_sha256 }}"
      engine_lock_sha: "${{ steps.job_r.outputs.engine_lock_sha }}"
      fencing_token: "${{ steps.job_r.outputs.fencing_token }}"
      lease_fencing_token: "${{ steps.job_r.outputs.lease_fencing_token }}"
      skip_job_g: "${{ steps.job_r.outputs.skip_job_g }}"
      attempt_id: "${{ steps.job_r.outputs.attempt_id }}"
      run_id: "${{ steps.job_r.outputs.run_id }}"
      head_sha: "${{ steps.job_r.outputs.head_sha }}"
      base_sha: "${{ steps.job_r.outputs.base_sha }}"
      head_tree_sha: "${{ steps.job_r.outputs.head_tree_sha }}"
      content_id: "${{ steps.job_r.outputs.content_id }}"
      sut_archive_sha256: "${{ steps.job_r.outputs.sut_archive_sha256 }}"
      rc_archive_sha256: "${{ steps.job_r.outputs.rc_archive_sha256 }}"
      external_id: "${{ steps.job_r.outputs.external_id }}"
    steps:
      - name: Checkout oracle repo main
        uses: actions/checkout@v4
        with:
          persist-credentials: false
          ref: main
          path: oracle-repo
      - name: Checkout oracle state branch
        uses: actions/checkout@v4
        with:
          persist-credentials: false
          ref: state
          path: oracle-state
          token: "${{ github.token }}"
      - name: Provision oracle-gate
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install pinned oracle-gate
        run: |
          set -euo pipefail
          pip install --no-cache-dir ./oracle-repo
      - name: Job R trusted resolve and stage
        id: job_r
        env:
          GITHUB_TOKEN: "${{ github.token }}"
          ORACLE_JUDGE_APP_ID: "${{ secrets.ORACLE_JUDGE_APP_ID }}"
          ORACLE_JUDGE_PRIVATE_KEY: "${{ secrets.ORACLE_JUDGE_PRIVATE_KEY }}"
          TARGET_REPO: "${{ inputs.target_repo }}"
          PR_NUMBER: "${{ inputs.pr_number }}"
          HEAD_SHA: "${{ inputs.head_sha }}"
          CI_RUN_ID: "${{ inputs.ci_run_id }}"
          CONTRACT_PATH: "oracle-repo/contract.yaml"
          STATE_PATH: "oracle-state/state.yaml"
        run: |
          set -euo pipefail
          CONTRACT_PATH="${CONTRACT_PATH:-oracle-repo/contract.yaml}"
          STATE_PATH="${STATE_PATH:-oracle-state/state.yaml}"
          # Per-task layout: oracle-repo/contracts/${TARGET_REPO}/${TASK_ID}/contract.yaml (CONTRACT_PATH selects the checked-out file).
          oracle-gate job-r --repo-dir oracle-repo --contract "${CONTRACT_PATH}" --state "${STATE_PATH}" --pr-number "${PR_NUMBER}" --head-sha "${HEAD_SHA}" --work-dir work --out handoff.json
          python3 - <<'PY'
          import json, os
          h = json.load(open("handoff.json"))
          out_path = os.environ["GITHUB_OUTPUT"]
          def emit(name, value):
              with open(out_path, "a", encoding="utf-8") as fh:
                  fh.write(f"{name}={value}\\n")
          emit("oracle_repo_sha", h.get("oracle_repo_sha", ""))
          emit("regressions_sha", h.get("regressions_sha", ""))
          emit("contract_sha256", h.get("contract_sha256", ""))
          emit("engine_lock_sha", h.get("engine_lock_sha", ""))
          emit("fencing_token", h.get("fencing_token", ""))
          emit("lease_fencing_token", h.get("fencing_token", ""))
          emit("skip_job_g", str(h.get("skip_job_g", False)).lower())
          emit("attempt_id", h.get("attempt_id", ""))
          emit("run_id", os.environ.get("GITHUB_RUN_ID", ""))
          emit("head_sha", h.get("head_sha", ""))
          emit("base_sha", h.get("graded_base_sha") or h.get("base_sha", ""))
          emit("head_tree_sha", h.get("head_tree_sha", ""))
          emit("content_id", h.get("content_id", ""))
          _sut = h.get("sut_archive")
          emit("sut_archive_sha256", _sut.get("sha256", "") if isinstance(_sut, dict) else h.get("sut_archive_sha256", ""))
          _rc = h.get("rc_archive")
          emit("rc_archive_sha256", _rc.get("sha256", "") if isinstance(_rc, dict) else h.get("rc_archive_sha256", ""))
          emit("external_id", h.get("external_id", ""))
          PY
      - name: Commit state branch CAS lease update
        if: steps.job_r.outputs.fencing_token != ''
        env:
          GITHUB_TOKEN: "${{ github.token }}"
          STATE_PATH: "oracle-state/state.yaml"
        run: |
          set -euo pipefail
          STATE_PATH="${STATE_PATH:-oracle-state/state.yaml}"
          if [ -f "${STATE_PATH}" ]; then
            git -C oracle-state config user.name "oracle-gate"
            git -C oracle-state config user.email "oracle-gate@localhost"
            git -C oracle-state add state.yaml
            if ! git -C oracle-state diff --cached --quiet; then
              git -C oracle-state commit -m "oracle state CAS lease update"
              git -C oracle-state -c 'credential.helper=!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f' push origin HEAD:state
            fi
          fi
      - name: Upload sterile SUT source archive
        if: steps.job_r.outputs.skip_job_g != 'true'
        uses: actions/upload-artifact@v4
        with:
          name: sut-source
          path: work/sut-source.tar.zst
          retention-days: 1
      - name: Upload reverse-classical overlay archive
        if: steps.job_r.outputs.rc_archive_sha256 != ''
        uses: actions/upload-artifact@v4
        with:
          name: rc-source
          path: work/rc-source.tar.zst
          retention-days: 1
      - name: Upload Job R handoff artifact
        if: steps.job_r.outputs.skip_job_g != 'true'
        uses: actions/upload-artifact@v4
        with:
          name: job-r-handoff
          path: handoff.json
          retention-days: 1
      - name: Release lease when no handoff to Job G
        if: always() && (job.status != 'success' || steps.job_r.outputs.skip_job_g == 'true')
        env:
          GITHUB_TOKEN: "${{ github.token }}"
          STATE_PATH: "oracle-state/state.yaml"
          FENCING_TOKEN: "${{ steps.job_r.outputs.fencing_token }}"
          JOB_STATUS: "${{ job.status }}"
          SKIP_JOB_G: "${{ steps.job_r.outputs.skip_job_g }}"
        run: |
          set -euo pipefail
          STATE_PATH="${STATE_PATH:-oracle-state/state.yaml}"
          if [ -n "${FENCING_TOKEN}" ] && [ -f "${STATE_PATH}" ]; then
            oracle-gate release-lease --only-if-no-handoff --state "${STATE_PATH}" --fencing-token "${FENCING_TOKEN}" --job-status "${JOB_STATUS}" --skip-job-g "${SKIP_JOB_G}"
            git -C oracle-state config user.name "oracle-gate"
            git -C oracle-state config user.email "oracle-gate@localhost"
            git -C oracle-state add state.yaml
            if ! git -C oracle-state diff --cached --quiet; then
              git -C oracle-state commit -m "oracle state lease release"
              git -C oracle-state -c 'credential.helper=!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f' push origin HEAD:state
            fi
          fi
  build-and-grade:
    name: build-and-grade
    needs: [resolve-and-stage]
    if: needs.resolve-and-stage.outputs.skip_job_g != 'true'
    runs-on: ubuntu-latest
    permissions:
      contents: write
      pull-requests: read
__ENV_LINE__    steps:
      - name: Provision oracle-gate
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Install pinned oracle-gate
        env:
          ORACLE_REPO: "${{ github.repository }}"
        run: |
          set -euo pipefail
          pip install --no-cache-dir "oracle-gate @ git+https://github.com/${ORACLE_REPO}.git@main"
      - name: Download sterile SUT source archive
        uses: actions/download-artifact@v4
        with:
          name: sut-source
          path: work
      - name: Download reverse-classical overlay archive
        if: needs.resolve-and-stage.outputs.rc_archive_sha256 != ''
        uses: actions/download-artifact@v4
        with:
          name: rc-source
          path: work
      - name: Download Job R handoff artifact
        uses: actions/download-artifact@v4
        with:
          name: job-r-handoff
          path: work
      - name: Job G Step 1 zero-secret SUT build
        id: step1_build
        continue-on-error: true
        run: |
          set -euo pipefail
          oracle-gate job-g --step build --handoff work/handoff.json --work-dir work --out step1-result.json
      - name: Step 2a checkout oracle main
        uses: actions/checkout@v4
        with:
          persist-credentials: false
          ref: main
          path: oracle-repo
      - name: Step 2a checkout oracle regressions
        uses: actions/checkout@v4
        with:
          persist-credentials: false
          ref: regressions
          path: regressions
      - name: Step 2a build trusted grader and twin images
        id: step2a_prepare
        env:
          GITHUB_TOKEN: "${{ github.token }}"
        run: |
          set -euo pipefail
          docker build --no-cache --iidfile grader.iid --file oracle-repo/Dockerfile oracle-repo
          docker build --no-cache --iidfile twin.iid --file oracle-repo/Dockerfile oracle-repo
      - name: Job G Step 2b offline grading
        id: step2b_grade
        if: steps.step1_build.outcome == 'success'
        run: |
          set -euo pipefail
          docker network create --internal "sut-net-${{ github.run_id }}-${{ github.run_attempt }}"
          trap 'docker network rm "sut-net-${{ github.run_id }}-${{ github.run_attempt }}"' EXIT
          # /run/oracle-uds is mounted only into grader and twin containers, never the SUT.
          oracle-gate job-g --step grade --handoff work/handoff.json --work-dir work --out step2b-result.json
      - name: Job G Step 3 checkout oracle state
        if: always()
        uses: actions/checkout@v4
        with:
          persist-credentials: false
          ref: state
          path: oracle-state
          token: "${{ github.token }}"
      - name: Job G Step 3 verdict and posting
        id: step3_verdict
        if: always()
        env:
          GITHUB_TOKEN: "${{ github.token }}"
          ORACLE_JUDGE_APP_ID: "${{ secrets.ORACLE_JUDGE_APP_ID }}"
          ORACLE_JUDGE_PRIVATE_KEY: "${{ secrets.ORACLE_JUDGE_PRIVATE_KEY }}"
          TARGET_REPO: "${{ inputs.target_repo }}"
          PR_NUMBER: "${{ inputs.pr_number }}"
          FENCING_TOKEN: "${{ needs.resolve-and-stage.outputs.fencing_token }}"
        run: |
          set -euo pipefail
          PR_STATE_VALUE=$(gh api "repos/${TARGET_REPO}/pulls/${PR_NUMBER}" --jq .state)
          PR_HEAD_VALUE=$(gh api "repos/${TARGET_REPO}/pulls/${PR_NUMBER}" --jq .head.sha)
          CURRENT_MAIN_VALUE=$(git ls-remote "https://github.com/${TARGET_REPO}.git" refs/heads/main | cut -f1)
          oracle-gate job-g --step verdict --handoff work/handoff.json --state oracle-state/state.yaml --work-dir work --pr-state "${PR_STATE_VALUE}" --pr-head-sha "${PR_HEAD_VALUE}" --current-main-sha "${CURRENT_MAIN_VALUE}" --fencing-token "${FENCING_TOKEN}" --out step3-result.json
      - name: Commit state branch settlement update
        if: always()
        env:
          GITHUB_TOKEN: "${{ github.token }}"
        run: |
          set -euo pipefail
          if [ -f oracle-state/state.yaml ]; then
            git -C oracle-state config user.name "oracle-gate"
            git -C oracle-state config user.email "oracle-gate@localhost"
            git -C oracle-state add state.yaml
            if ! git -C oracle-state diff --cached --quiet; then
              git -C oracle-state commit -m "oracle state settlement update"
              git -C oracle-state -c 'credential.helper=!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f' push origin HEAD:state
            fi
          fi
      - name: Upload private case file artifact
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: private-case-file
          path: work/private-case-file/
          retention-days: 14
      - name: Job G unconditional lease release
        if: always()
        env:
          GITHUB_TOKEN: "${{ github.token }}"
          FENCING_TOKEN: "${{ needs.resolve-and-stage.outputs.fencing_token }}"
        run: |
          set -euo pipefail
          if [ -n "${FENCING_TOKEN}" ] && [ -f oracle-state/state.yaml ]; then
            oracle-gate release-lease --state oracle-state/state.yaml --fencing-token "${FENCING_TOKEN}"
            git -C oracle-state config user.name "oracle-gate"
            git -C oracle-state config user.email "oracle-gate@localhost"
            git -C oracle-state add state.yaml
            if ! git -C oracle-state diff --cached --quiet; then
              git -C oracle-state commit -m "oracle state unconditional lease release"
              git -C oracle-state -c 'credential.helper=!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f' push origin HEAD:state
            fi
          fi
"""
    return text.replace("__ENV_LINE__", env_line)

__all__ = [
    "render_grade_workflow",
    "render_validate_contract_workflow",
    "run_build_first_validate_contract",
]
