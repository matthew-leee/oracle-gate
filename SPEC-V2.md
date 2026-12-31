# `oracle-gate` v2 — Domain-Agnostic Verification Specification (`SPEC-V2.md`)

- **Status:** `DRAFT_V2` · **Normative:** RFC 2119 (`MUST`, `MUST NOT`, `SHALL`) · **Invariants:** `INVARIANT_REQUIREMENTS.md` (`REQ-01..REQ-09`, non-shrinkable)

## 1. Core Invariants & Physical Custody (`REQ-01..REQ-04`, `REQ-06`)
1. **Domain-Agnostic Core (`REQ-01`):** Core engine, schemas, and runners MUST contain zero hardcoded project names, stacks, or domain enums; per-task verification is declared dynamically by the Examiner.
2. **Physical Custody Wall (`REQ-02`):** Untrusted Builder runs on a Fork PR (or restricted branch) with `0` `workflow` scope, HTTP `404` access to the private Vault, read-only test/CI filesystems, and zero Vault/Judge signing keys.
3. **Upstream Spec Audit (`REQ-03`):** Every task starts with a 1-page Contract (requirements and ACs only; zero implementation bodies) audited by a blank-slate Goldfish reviewer against the original user ask.
4. **Case-by-Case Phase-A Lock (`REQ-04`):** Examiner authors per-task `verify.sh` + additive `review.yaml` (inheriting Owner `review-skeleton.yaml`) and freezes both in Phase A only after passing `oracle-gate qa-check` (`V0–V4, V6`).
5. **Anti-Reward-Hacking Core (`REQ-06`):** Enforces loud camera-log deterrence, pre-step & post-compaction rule push, `E_strict` runner hygiene, loud failure laws (typed errors; no silent fallbacks or swallowed exceptions), and auto-stopping `escalate_to_human`.

## 2. Job 1A — Deterministic `E_strict` Verifier (`REQ-04`, `REQ-06`)
- **Runner Isolation:** Clean ephemeral container, scrubbed allowlist env (`PATH`, `HOME=/tmp`, `LC_ALL=C.UTF-8`; zero ambient secrets/tokens), read-only test/CI mounts, zero Vault/Judge keys.
- **Install & Hook Hygiene:** MUST forbid editable installs (`pip install -e .` and language equivalents); install built wheels/immutable artifacts only. Pre-execution static+runtime scan MUST fail closed on untrusted `sitecustomize.py`, `usercustomize.py`, tampered `conftest.py`, `BASH_ENV`, `ENV`, `PYTHONSTARTUP`, `PYTHONPATH`, `.pth` injections, or unapproved `pytest` (`pytest11`) plugins.
- **Honest `verified_at` Rung:** Every AC result and top-level run MUST report the exact achieved execution rung from `{cpu_software_gl, real_gpu, live_sandbox, mocked_local, human_required}`. Silent promotion to a higher rung is a hard failure; falling below the Examiner-declared rung MUST fail loudly.
- **`verify.sh` JSON Result Schema (artifact `verify-result.json`, `additionalProperties: false`):** Under `E_strict` (`require_structured_results=True`), `verify.sh` MUST write the `verify-result.json` payload (`ac_results`) to the write-once harness file descriptor `$ORACLE_HARNESS_RESULT_FD` (untrusted stdout JSON NEVER grants `PASS` and fails closed with `UNTRUSTED_STDOUT_PASS_CHANNEL`):
```json
{
  "schema_version": "2.0", "task_id": "string", "head_sha": "40-hex", "tree_hash": "40-hex",
  "runner_mode": "E_strict", "verified_at": "cpu_software_gl|real_gpu|live_sandbox|mocked_local|human_required",
  "hook_scan": {"clean": true, "checked": ["sitecustomize.py","conftest.py","BASH_ENV","pytest_plugins"], "findings": []},
  "env_scrubbed": true, "editable_install_blocked": true, "duration_ms": 0,
  "ac_results": [{"ac_id": "AC-1", "status": "PASS|FAIL|ERROR|BLOCKED", "declared_rung": "rung", "verified_at": "rung", "assertions_passed": 0, "assertions_failed": 0, "failure_class": "string|null", "evidence_sha256": "64-hex"}]
}
```

## 3. Job 1B — Mandatory Dynamic Real-World Live Test & UAT (`REQ-05`)
- **Mandatory Execution:** Job 1B ALWAYS runs on every `feature` and `bugfix` PR (NEVER optional; NEVER hardcoded to static screenshots). Skipping Job 1B or downgrading its mode requires an explicit cryptographic/authenticated Owner signature recorded in the run manifest and verified by Job 2 and Job 3.
- **Zero Signing / Zero PASS Authority:** Job 1B MUST hold strictly `0` Vault/Judge signing keys and `0` PASS authority; it emits signed-by-host evidence bundles solely for Job 2 Reviewer audit and Owner review.
- **Examiner-Declared Dynamic Modes (per AC, selected dynamically to match the real world touched by the task):**
  | Mode | Execution Environment & Required Proof |
  |---|---|
  | `live_net_or_api` | Phase B scoped egress broker (allowlisted hosts/verbs/quotas) -> raw wire transcripts + causal wire/state deltas. |
  | `live_llm_call` | Capped `TEST_APP_LLM_KEY` (budget/rate ceiling) -> live prompt/response transcripts + causal output deltas. |
  | `interactive_qllm_video` | Split **Container A** (SUT + Xvfb/Mesa or GPU + frame/state capture) & **Container B** (CaMeL-quarantined `Q-LLM`, no SUT FS/exec) -> interactive sim/UI video + causal physics/render/state deltas. |
  | `physical_hardware_bench` | Stage 4 physical hardware/robotics bench executing `>=1` real actuation/work cycle -> timestamped camera + raw sensor telemetry deltas. |
  | `scripted_live_cli` | Live stateful CLI/daemon invocation against real or sandbox endpoint -> transcripts + causal state/output deltas. |
- **Mandatory Guardrails:**
  1. **Turn & Cycle Cap:** `Q-LLM` strictly capped at `<=25` turns with deterministic state-hash cycle-detection kill.
  2. **Causal Deltas:** Every claimed pass MUST show input-to-output causal state, render, wire, or sensor deltas (static/cached/mocked frames or responses fail audit).
  3. **Deterministic Bug Replay:** Any discovered failure MUST emit a clean-state replay script and re-verify deterministically from a fresh container/bench state.
  4. **Prompt-Injection Scanner:** All untrusted SUT outputs (UI text, DOM, wire bodies, LLM replies, logs) pass a deterministic+model prompt-injection scanner before entering `Q-LLM` or Job 2 context; detections quarantine the turn and alert Job 2.
  5. **Honest `verified_at` Rung:** Reports achieved rung (`cpu_software_gl | real_gpu | live_sandbox | mocked_local | human_required`) per AC.

## 4. Host-Signed Cumulative Tool-Call & File-Hash Journal (`REQ-06`)
- Written append-only by a host process outside the Builder sandbox across **all retries** of a task; immutable and unreadable for tampering by Builder.
- **JSONL Entry Schema (`journal.jsonl`):**
```json
{
  "schema_version": "2.0", "session_id": "uuid", "task_id": "string", "attempt_no": 1, "seq": 1, "ts_utc": "ISO-8601",
  "tool": "string", "args_sha256": "64-hex", "exit_code": 0, "cwd": "relpath", "tree_hash": "40-hex|null",
  "file_hashes": [{"path": "relpath", "before_sha256": "64-hex|null", "after_sha256": "64-hex|null"}],
  "prev_entry_sha256": "64-hex|genesis", "host_sig": "ed25519|hmac-sha256"
}
```
- **Reverted Ghost-Edit Detection:** Host reconciles every path in cumulative `file_hashes` across attempts `1..N` against `git diff base..head`. Any file mutated during any attempt and reverted before commit (especially locked tests, fixtures, hooks, or secrets) is flagged as `REVERTED_GHOST_EDIT` for Job 2 and Owner.

## 5. Lean Oracle QA Pack CLI (`oracle-gate qa-check`, `REQ-04`)
Runs on Examiner-authored `verify.sh` + `review.yaml` before Phase-A lock; any failure blocks task activation:
- **`V0` (Trivial Sweep):** Validates schema, AC ID traceability, honest `verified_at` rung, additive-only compliance with `review-skeleton.yaml`, and rejects empty/no-op, always-true, and unconditional always-fail (all-reject) checks (distinct from valid assertions that only fail at `V2` Green-on-Reference).
- **`V1` (Red-on-Base + Anti-Tautology + Contrastive Lint):** `change` ACs MUST fail on `base_sha`; bans self-referential assertions (reading/grepping SUT source or testing mocked internals); requires paired contrastive cases (positive vs negative/boundary) per AC.
- **`V2` (Green-on-Reference):** Verifies `verify.sh` passes cleanly against a minimal reference patch or known-good baseline fixture.
- **`V3/V4` (Mutants & Side-Effects):** Applies targeted code mutants (`V3`) and external/state side-effect probes (`V4`); surviving mutants or unverified side-effects route loudly as `INSUFFICIENT_EVIDENCE` back to Examiner (never downgraded to pass).
- **`V6` (Verifier Mutation):** Mutates `verify.sh` assertions/exit paths to prove the runner detects broken checks and never fails open.

## 6. Job 2 Blind Calibrated Panel, Job 3 Notary & Risk Tiers (`REQ-08`, `REQ-09`)
- **Job 2 (Blind Cross-Family Reviewer Panel):**
  - Inherits Owner `review-skeleton.yaml` strictly **additive-only**; weakening or skipping Job 2 requires explicit Owner signature.
  - Strictly **blind to Job 1A PASS**; locks primary verdict (`APPROVE | REJECT | INSUFFICIENT_EVIDENCE`) **before** reading Builder `confession.json` (confession may only escalate risk/findings, never soften a `REJECT`).
  - Audits Job 1B dynamic live-proof artifacts (wire/LLM transcripts, interactive video + causal deltas, or hardware bench camera/sensor telemetry) and the host-signed journal.
  - Enforces **paraphrase/order stability** (verdict flip under rubric paraphrase or evidence reorder -> `UNSTABLE_REVIEW` -> Owner) and a **feature-level second look** against the Contract. Any panel split escalates to Owner.
- **Job 3 (5-Second Deterministic Notary):** Pins exact git **`tree hash`** (`git rev-parse <head_sha>^{tree}`) across Job 1A result, Job 1B proof manifest, cumulative journal, Job 2 locked verdicts, and any Owner signature. Emits a signed attestation record only (**zero green badge**; any tree-hash mismatch invalidates all prior verdicts).
- **Risk-Tiered Human-First Merge & Compute Scale (`REQ-09`):** `Medium`/`High` risk requires Human-First Owner merge; `Low` risk enforces `10–20%` random Owner sample audits (100% on any split, ghost edit, waiver, or `human_required` rung). Runner profile supports a **1-line swap** from hosted CPU runner to private GPU or gVisor runner without changing contracts or verifiers.

## 7. Hardened RAG Split, Auto-Stop Escalation & CLI (`REQ-06`, `REQ-07`, `REQ-08`)
- **Hardened RAG Split (`REQ-07`):**
  1. **Pushed Core Rules:** Injected every Builder run and re-injected post-compaction (precedence: Contract -> Repo Code -> Rules).
  2. **Builder Docs Pack:** Deterministic SHA-pinned snapshot (`oracle-gate pack-docs`); Builder never scrapes unpinned docs.
  3. **Vault Reference `RAG A`:** Manifest-locked, hash-pinned technical references for Examiner/Reviewer.
  4. **Curated Enumerated `RAG B`:** Strictly `<=40` playbook cards, mandatory `90d` expiry, holdout-tested (`playbook-test`) and contagion-audited (`scan-contagion`) before merge.
- **Auto-Stopping Escalation (`REQ-06`):** `escalate_to_human(blocker, progress, verification_status)` immediately terminates the Builder session with **zero penalty**, freezes the host-signed journal, and emits a structured escalation packet for Owner triage whenever a requirement is impossible (including statically unsatisfiable numeric or quantified symbolic inequality bounds and locked-path edit deadlocks without an Owner waiver), under-specified, or blocked by missing credentials/hardware.
- **Required CLI Surface (`oracle-gate <cmd>`):**
  | Command | Contract |
  |---|---|
  | `qa-check` | Runs Lean Oracle QA Pack (`V0`, `V1`, `V2`, `V3/V4 -> INSUFFICIENT_EVIDENCE`, `V6`) against draft `verify.sh` + `review.yaml`. |
  | `pack-docs` | Builds deterministic, SHA-256-pinned Builder Docs Pack manifest from approved sources. |
  | `calibrate-judges` | Calibrates Job 2 blind Reviewer panel on `20/10` train/holdout benchmark; blocks uncalibrated prompt/model promotion. |
  | `playbook-test` | Evaluates `RAG B` cards (`<=40`, `<=90d` TTL) against holdout tasks for positive precision/recall lift without regressions. |
  | `scan-contagion` | Audits `RAG B` cards, prompts, and Job 1B/Job 2 artifacts for cross-task leakage, rule drift, and prompt-injection contagion. |
