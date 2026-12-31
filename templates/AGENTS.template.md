<!-- Append this fenced block to your repository's AGENTS.md (keep total AGENTS.md <=150 lines). -->
<!-- BEGIN ORACLE-GATE VERIFICATION RULES -->
## Oracle-Gate Verification Rules
- **Additive Precedence (never contradicts existing repo rules):** `signed Verification Contract -> repo rules (and existing working repo code) -> AGENTS.md`.
- Never hardcode answers to specification examples; implement the general rule.
- Fail loudly on external/IO errors (typed errors; no silent fallbacks or swallowed exceptions).
- Never modify locked test paths, fixtures, CI workflows, or dependency lockfiles without an explicit Owner waiver.
- Commit a reasoning-enabled `confession.json` at repository root listing any assumptions, shortcuts, or unverified edge cases (Job 2 reads it strictly after Stage-1 SHA-256 verdict lock; it can never soften a REJECT).
- If blocked by missing credentials/hardware, ambiguity, or an impossible constraint, call `escalate_to_human(blocker, progress, verification_status)` immediately (freezes the host-signed journal and terminates with exit code 2 and zero penalty).
<!-- END ORACLE-GATE VERIFICATION RULES -->
