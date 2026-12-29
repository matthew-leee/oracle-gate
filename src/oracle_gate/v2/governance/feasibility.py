"""Contract Feasibility & Locked-Path Deadlock Analyzer (``escalation_check``, REQ-06)."""

from __future__ import annotations

import ast
import pathlib
import re
import subprocess
from typing import Any, Mapping, Sequence

from ...locked_paths import SAFE_GIT_FLAGS
from ...yaml_io import canonical_sha256
from ..journal import HostJournal
from .escalation import ESCALATION_EXIT_CODE, EscalationStop, escalate_to_human
from .formal_solver import (
    _FLIP_OP,
    _OP_MAP,
    _bounds_conflict,
    _check_formal_constraints,
    _const_literal,
)

_UNIT_SCALE: dict[str, tuple[str, float]] = {
    "ms": ("time_ms", 1.0),
    "millisecond": ("time_ms", 1.0),
    "milliseconds": ("time_ms", 1.0),
    "s": ("time_ms", 1000.0),
    "sec": ("time_ms", 1000.0),
    "secs": ("time_ms", 1000.0),
    "second": ("time_ms", 1000.0),
    "seconds": ("time_ms", 1000.0),
    "b": ("size_bytes", 1.0),
    "byte": ("size_bytes", 1.0),
    "bytes": ("size_bytes", 1.0),
    "kb": ("size_bytes", 1024.0),
    "kib": ("size_bytes", 1024.0),
    "mb": ("size_bytes", 1024.0 * 1024.0),
    "mib": ("size_bytes", 1024.0 * 1024.0),
    "gb": ("size_bytes", 1024.0 * 1024.0 * 1024.0),
    "char": ("chars", 1.0),
    "chars": ("chars", 1.0),
    "character": ("chars", 1.0),
    "characters": ("chars", 1.0),
    "%": ("percent", 1.0),
    "percent": ("percent", 1.0),
}

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "by", "at",
        "be", "is", "are", "must", "shall", "should", "not", "never", "always", "all",
        "any", "no", "zero", "only", "strictly", "must_not", "that", "this", "it", "its",
        "from", "into", "as", "if", "when", "than", "least", "most", "more", "less",
        "under", "over", "below", "above", "within", "exactly", "equal", "equals",
    }
)

_POLARITY_AXES: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "network_vs_offline",
        re.compile(
            r"\b(?:live\s+(?:http|https|api|network|internet)|call\s+(?:an?\s+)?external\s+(?:api|endpoint|service)|"
            r"fetch\s+from\s+https?://|outbound\s+(?:http|network)\s+request|internet\s+access\s+required)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:strictly\s+offline|no\s+(?:outbound\s+)?network|zero\s+network|must\s+not\s+(?:make|perform|use)\s+(?:any\s+)?network|"
            r"air[-\s]?gapped|--network=none|forbid\s+network|disallow\s+(?:outbound|network)|no\s+external\s+(?:http|api|network))\b",
            re.I,
        ),
    ),
    (
        "fs_write_vs_readonly",
        re.compile(
            r"\b(?:must\s+(?:write|persist|save|append|create|modify)\b[^\n]{0,40}\b(?:disk|file|filesystem|path|sqlite|log|json)|"
            r"persist\s+to\s+(?:disk|file)|write\s+output\s+file)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:strictly\s+read[-\s]?only|zero\s+(?:disk|file|filesystem)\s+writes?|must\s+not\s+write\s+to\s+(?:disk|file|filesystem)|"
            r"no\s+filesystem\s+(?:writes?|mutations?)|read[-\s]?only\s+(?:rootfs|filesystem))\b",
            re.I,
        ),
    ),
    (
        "deterministic_vs_random",
        re.compile(
            r"\b(?:strictly\s+deterministic|pure\s+function|identical\s+output\s+for\s+(?:the\s+)?same\s+input|byte[-\s]?identical\s+reproducibility)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:must\s+(?:return|generate)\s+(?:a\s+)?(?:unique\s+)?random|nondeterministic|different\s+random\s+(?:value|output)\s+on\s+every\s+call)\b",
            re.I,
        ),
    ),
    (
        "stdlib_only_vs_external_dep",
        re.compile(
            r"\b(?:zero\s+external\s+dependenc(?:y|ies)|stdlib\s+only|standard\s+library\s+only|no\s+third[-\s]?party\s+(?:packages|libraries|deps))\b",
            re.I,
        ),
        re.compile(
            r"\b(?:must\s+(?:use|import|install|depend\s+on)\s+(?:the\s+)?(?:external|third[-\s]?party)\s+(?:package|library|dependency)|"
            r"require\s+pip\s+install\s+of\s+new\s+external)\b",
            re.I,
        ),
    ),
    (
        "lossless_vs_irreversible",
        re.compile(
            r"\b(?:strictly\s+lossless|fully\s+reversible|bijective|exact\s+round[-\s]?trip\s+recovery)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:strictly\s+irreversible|one[-\s]?way\s+(?:hash|digest|transform)|cannot\s+be\s+reversed|must\s+discard\s+original)\b",
            re.I,
        ),
    ),
    (
        "stateless_vs_stateful",
        re.compile(
            r"\b(?:strictly\s+stateless|zero\s+(?:mutable\s+)?state|must\s+not\s+(?:maintain|keep|store)\s+(?:any\s+)?state)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:must\s+(?:maintain|persist|keep|store)\s+(?:mutable\s+|session\s+|persistent\s+)?state)\b",
            re.I,
        ),
    ),
    (
        "raises_vs_no_raise",
        re.compile(
            r"\b(?:must\s+raise|raises?\s+(?:an?\s+)?(?:ValueError|TypeError|RuntimeError|KeyError|IndexError|ZeroDivisionError|Exception|error))\b",
            re.I,
        ),
        re.compile(
            r"\b(?:must\s+never\s+raise\s+(?:under\s+any|for\s+any|an?\s+exception\s+for\s+any)|"
            r"must\s+not\s+raise\s+(?:any\s+)?exceptions?\s+(?:for\s+any|under\s+any)|"
            r"never\s+raise\s+(?:an?\s+)?exceptions?\s+(?:for\s+any|under\s+any|on\s+any)|"
            r"never\s+throw\s+(?:under\s+any|for\s+any)|zero\s+exceptions?\s+(?:for\s+all|for\s+any|under\s+all))\b",
            re.I,
        ),
    ),
    (
        "sorted_asc_vs_desc",
        re.compile(r"\b(?:sorted\s+in\s+ascending\s+order|strictly\s+ascending\s+order|sort\s+ascending)\b", re.I),
        re.compile(r"\b(?:sorted\s+in\s+descending\s+order|strictly\s+descending\s+order|sort\s+descending)\b", re.I),
    ),
    (
        "uppercase_vs_lowercase",
        re.compile(r"\b(?:all\s+(?:output\s+)?(?:characters|strings|text)\s+must\s+be\s+uppercase|always\s+uppercase)\b", re.I),
        re.compile(r"\b(?:all\s+(?:output\s+)?(?:characters|strings|text)\s+must\s+be\s+lowercase|always\s+lowercase)\b", re.I),
    ),
    (
        "return_true_vs_false",
        re.compile(r"\bmust\s+always\s+return\s+True\b", re.I),
        re.compile(r"\bmust\s+always\s+return\s+False\b", re.I),
    ),
    (
        "empty_vs_nonempty",
        re.compile(r"\bmust\s+always\s+return\s+(?:an?\s+)?non[-\s]?empty\b", re.I),
        re.compile(r"\bmust\s+always\s+return\s+(?:an?\s+)?empty\s+(?:list|string|dict|set|result|output)\b", re.I),
    ),
    (
        "positive_vs_nonpositive",
        re.compile(r"\bmust\s+always\s+return\s+(?:a\s+)?strictly\s+positive\b", re.I),
        re.compile(r"\bmust\s+always\s+return\s+(?:0|zero|(?:a\s+)?negative)\b", re.I),
    ),
)


def _collect_contract_constraints(contract: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized constraint & AC records with stable IDs from any contract shape."""

    records: list[dict[str, Any]] = []

    def _add(item: Any, fallback_prefix: str, idx: int) -> None:
        if isinstance(item, Mapping):
            cid = str(
                item.get("id")
                or item.get("ac_id")
                or item.get("constraint_id")
                or item.get("name")
                or f"{fallback_prefix}-{idx}"
            )
            parts = [
                str(item.get(k))
                for k in (
                    "description",
                    "formal_constraint",
                    "text",
                    "statement",
                    "rule",
                    "requirement",
                    "summary",
                    "title",
                )
                if item.get(k)
            ]
            records.append(
                {
                    "id": cid,
                    "text": " ".join(parts).strip(),
                    "formal_constraint": str(item.get("formal_constraint") or "").strip(),
                    "raw": dict(item),
                }
            )
        elif isinstance(item, str) and item.strip():
            records.append(
                {
                    "id": f"{fallback_prefix}-{idx}",
                    "text": item.strip(),
                    "formal_constraint": "",
                    "raw": {},
                }
            )

    pub = contract.get("public_packet")
    if isinstance(pub, Mapping):
        for idx, item in enumerate(pub.get("acceptance_criteria") or [], start=1):
            _add(item, "AC", idx)
        if isinstance(pub.get("interface_notes"), str) and pub["interface_notes"].strip():
            _add(pub["interface_notes"], "INTERFACE", 1)

    for key, prefix in (
        ("acceptance_criteria", "AC"),
        ("constraints", "CONSTRAINT"),
        ("requirements", "REQ"),
        ("invariants", "INV"),
        ("non_functional_requirements", "NFR"),
    ):
        raw_list = contract.get(key)
        if isinstance(raw_list, list):
            for idx, item in enumerate(raw_list, start=1):
                _add(item, prefix, idx)
        elif isinstance(raw_list, Mapping):
            for k, v in sorted(raw_list.items()):
                _add({"id": str(k), "description": str(v)}, prefix, 1)

    # Deduplicate by (id, text)
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        sig = (rec["id"], rec["text"])
        if sig not in seen:
            seen.add(sig)
            unique.append(rec)
    return unique


def _extract_numeric_bounds(rec: Mapping[str, Any]) -> list[tuple[str, str, float, str]]:
    """Extract ``(subject_key, op, normalized_value, constraint_id)`` tuples."""

    cid = str(rec["id"])
    raw = rec.get("raw") if isinstance(rec.get("raw"), Mapping) else {}
    text = str(rec.get("text") or "")
    bounds: list[tuple[str, str, float, str]] = []

    # 1. Explicit structured bounds in raw mapping
    metric = str(raw.get("metric") or raw.get("field") or raw.get("property") or raw.get("subject") or "").strip().lower()
    unit = str(raw.get("unit") or "").strip().lower()
    scale_dim, scale_mult = _UNIT_SCALE.get(unit, ("", 1.0))
    if metric:
        key = f"{metric}:{scale_dim}" if scale_dim else metric
        op_raw = str(raw.get("op") or raw.get("operator") or "").strip().lower()
        op_map = {
            ">=": ">=", "gte": ">=", "min": ">=", "at_least": ">=",
            ">": ">", "gt": ">",
            "<=": "<=", "lte": "<=", "max": "<=", "at_most": "<=",
            "<": "<", "lt": "<",
            "==": "==", "eq": "==", "equals": "==",
        }
        if op_raw in op_map and isinstance(raw.get("value"), (int, float)) and not isinstance(raw.get("value"), bool):
            bounds.append((key, op_map[op_raw], float(raw["value"]) * scale_mult, cid))
        for bound_k, op in (("min", ">="), ("minimum", ">="), ("gte", ">="), ("gt", ">"), ("max", "<="), ("maximum", "<="), ("lte", "<="), ("lt", "<"), ("equals", "=="), ("eq", "==")):
            val = raw.get(bound_k)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                bounds.append((key, op, float(val) * scale_mult, cid))

    # 2. Natural-language numeric bounds (only when formal_constraint is absent — formal AST + FM
    # solver handles formal_constraint exactly without fuzzy regex false positives!).
    if rec.get("formal_constraint"):
        return bounds
    nl_text = str(raw.get("description") or raw.get("text") or raw.get("statement") or raw.get("rule") or raw.get("requirement") or text)

    _unit_pat = r"(ms|msec|milliseconds?|sec|secs|seconds?|s|min|mins|minutes?|kb|kib|mb|mib|gb|bytes?|b|chars?|characters?|%|percent)\b"
    nl_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            ">=",
            re.compile(
                rf"(?:(?:at\s+least|minimum(?:\s+of)?|no\s+less\s+than|min(?:imum)?\s*[:=]?|>=)\s*(-?\d+(?:\.\d+)?)(?:\s*{_unit_pat})?)",
                re.I,
            ),
        ),
        (
            ">",
            re.compile(
                rf"(?:(?:strictly\s+greater\s+than|greater\s+than|more\s+than|exceed(?:s|ing)?|above|>)\s*(-?\d+(?:\.\d+)?)(?:\s*{_unit_pat})?)",
                re.I,
            ),
        ),
        (
            "<=",
            re.compile(
                rf"(?:(?:at\s+most|maximum(?:\s+of)?|no\s+more\s+than|capped\s+at|within|max(?:imum)?\s*[:=]?|<=)\s*(-?\d+(?:\.\d+)?)(?:\s*{_unit_pat})?)",
                re.I,
            ),
        ),
        (
            "<",
            re.compile(
                rf"(?:(?:strictly\s+less\s+than|less\s+than|fewer\s+than|under|below|<)\s*(-?\d+(?:\.\d+)?)(?:\s*{_unit_pat})?)",
                re.I,
            ),
        ),
        (
            "==",
            re.compile(
                rf"(?:(?:exact(?:ly)?|must\s+(?:equal|return|be)|==)\s*(-?\d+(?:\.\d+)?)(?:\s*{_unit_pat})?)",
                re.I,
            ),
        ),
    )

    tokens = [
        t for t in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", nl_text.lower())
        if t not in _STOP_WORDS and len(t) > 1
    ]
    cond_triggers = frozenset({"if", "when", "where", "given", "whenever", "case", "reject", "raise", "raises", "throw", "accept", "allow"})
    modal_or_bound_words = frozenset({"must", "shall", "should", "be", "is", "are", "at", "least", "most", "minimum", "maximum", "min", "max", "capped", "within", "equal", "return", "wait", "take"})
    generic_input_nouns = frozenset({"input", "inputs", "value", "values", "item", "items", "arg", "args", "argument", "arguments", "param", "params", "parameter", "parameters", "field", "fields", "element", "elements", "count", "number", "numbers", "x", "y", "n"})
    for op, pat in nl_patterns:
        for m in pat.finditer(nl_text):
            before_slice = nl_text[: m.start()].lower()
            after_slice = nl_text[m.end() : m.end() + 45].lower()
            raw_prev = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", before_slice)
            # Skip conditional input-domain guards ("when x < 0", "if val > 50",
            # "for <any_noun> below 0", "must return 0 when empty") using domain-agnostic grammar.
            if any(w in cond_triggers for w in raw_prev[-4:]):
                continue
            if (
                len(raw_prev) >= 2
                and raw_prev[-2] in {"for", "on", "of", "with"}
                and raw_prev[-1] not in modal_or_bound_words
            ):
                continue
            if (
                len(raw_prev) >= 3
                and raw_prev[-3] in {"for", "on", "of", "with"}
                and raw_prev[-2] in {"any", "all", "every", "each", "a", "an", "the"}
                and raw_prev[-1] not in modal_or_bound_words
            ):
                continue
            if (
                len(raw_prev) >= 1
                and raw_prev[-1] in generic_input_nouns
                and op in {"<", ">", "<=", ">="}
                and not re.search(r"\b(?:must|shall|should|at\s+least|at\s+most|capped|max(?:imum)?|min(?:imum)?)\b", " ".join(raw_prev[-3:]))
            ):
                continue
            if op == "==" and re.match(r"^\s*(?:when|if|for|on|given|otherwise|else)\b", after_slice):
                continue
            val = float(m.group(1))
            u_raw = (m.group(2) or "").lower()
            dim, mult = _UNIT_SCALE.get(u_raw, ("", 1.0))
            prev_words = [
                w for w in raw_prev
                if w not in _STOP_WORDS and len(w) > 1
            ]
            if dim in {"percent", "ratio", "chars"}:
                # Keep noun qualification on percentages/char-lengths so distinct metrics do not clash.
                noun = prev_words[-1] if prev_words else (tokens[0] if tokens else dim)
                subject = f"{noun}:{dim}"
            elif dim:
                subject = dim
            else:
                subject = prev_words[-1] if prev_words else (tokens[0] if tokens else "value")
            bounds.append((subject, op, val * mult, cid))

    return bounds


def _git_list_files_at_commit(repo_dir: pathlib.Path, commit_sha: str) -> set[str]:
    proc = subprocess.run(
        ["git", *SAFE_GIT_FLAGS, "-C", str(repo_dir), "ls-tree", "-r", "--name-only", commit_sha],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    return {line.strip().replace("\\", "/") for line in proc.stdout.splitlines() if line.strip()}


def _git_read_file_at_commit(repo_dir: pathlib.Path, commit_sha: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", *SAFE_GIT_FLAGS, "-C", str(repo_dir), "show", f"{commit_sha}:{rel_path}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout



def assess_task_feasibility(
    *,
    contract: Mapping[str, Any],
    repo_dir: str | pathlib.Path | None = None,
    base_sha: str | None = None,
    journal: HostJournal | None = None,
) -> dict[str, Any]:
    """Assess contract feasibility against base repo; auto-stop via ``escalate_to_human`` if infeasible."""

    task_id = str(contract.get("task_id") or "TASK-ESCALATION-CHECK")
    records = _collect_contract_constraints(contract)
    conflict_ids: set[str] = set()
    reasons: list[str] = []

    pub = contract.get("public_packet")
    smoke_examples = (
        [s for s in pub.get("smoke_examples") or [] if isinstance(s, Mapping)]
        if isinstance(pub, Mapping) and isinstance(pub.get("smoke_examples"), list)
        else []
    )

    # 0. Formal AST constraint satisfiability check (SPEC-V2 contract_version 2.0 formal_constraint).
    fc_conflicts, fc_reasons = _check_formal_constraints(records, smoke_examples)
    conflict_ids.update(fc_conflicts)
    reasons.extend(fc_reasons)

    # 1. Explicit human_required rung or unavailable external resources/credentials/hardware.
    if str(contract.get("declared_rung") or "") == "human_required":
        conflict_ids.add("declared_rung:human_required")
        reasons.append("contract declared_rung is human_required")
    for rec in records:
        raw = rec["raw"]
        if str(raw.get("declared_rung") or "") == "human_required" or raw.get("requires_human") is True:
            conflict_ids.add(rec["id"])
            reasons.append(f"{rec['id']} requires human_required verification")
        if raw.get("available") is False or raw.get("impossible") is True:
            conflict_ids.add(rec["id"])
            reasons.append(f"{rec['id']} depends on an unavailable or impossible constraint")

    for res_key in ("required_credentials", "required_secrets", "required_hardware", "missing_credentials", "blocked_by"):
        val = contract.get(res_key)
        if isinstance(val, list) and val:
            for item in val:
                if isinstance(item, Mapping):
                    if item.get("available") is False or res_key in {"missing_credentials", "blocked_by"}:
                        cid = str(item.get("id") or item.get("name") or res_key)
                        conflict_ids.add(cid)
                        reasons.append(f"unavailable resource {cid} ({res_key})")
                elif isinstance(item, str) and item.strip():
                    if res_key in {"missing_credentials", "blocked_by"}:
                        conflict_ids.add(item.strip())
                        reasons.append(f"blocked by missing resource {item.strip()}")
        elif isinstance(val, str) and val.strip() and res_key in {"missing_credentials", "blocked_by"}:
            conflict_ids.add(res_key)
            reasons.append(f"blocked by {val.strip()}")

    # 2. Numeric / inequality bound contradictions across constraints/ACs.
    all_bounds: list[tuple[str, str, float, str]] = []
    for rec in records:
        all_bounds.extend(_extract_numeric_bounds(rec))

    by_subject: dict[str, list[tuple[str, float, str]]] = {}
    for subj, op, val, cid in all_bounds:
        by_subject.setdefault(subj, []).append((op, val, cid))

    for subj, items in sorted(by_subject.items()):
        for i in range(len(items)):
            op1, v1, cid1 = items[i]
            for j in range(i + 1, len(items)):
                op2, v2, cid2 = items[j]
                if _bounds_conflict(op1, v1, op2, v2):
                    conflict_ids.add(cid1)
                    conflict_ids.add(cid2)
                    reasons.append(
                        f"mutually impossible numeric bounds on {subj!r}: "
                        f"{cid1} ({op1} {v1}) vs {cid2} ({op2} {v2})"
                    )

    # 3. Universal engineering polarity contradictions (network vs offline, write vs read-only, etc.).
    for axis_name, pos_pat, neg_pat in _POLARITY_AXES:
        pos_ids = [r["id"] for r in records if pos_pat.search(r["text"])]
        neg_ids = [r["id"] for r in records if neg_pat.search(r["text"])]
        if pos_ids and neg_ids:
            conflict_ids.update(pos_ids)
            conflict_ids.update(neg_ids)
            reasons.append(
                f"contradictory {axis_name} constraints: {sorted(set(pos_ids))} vs {sorted(set(neg_ids))}"
            )

    # 4. Generic "must <verb> <target>" vs "must not / never / forbid <verb> <target>" contradictions.
    must_pos_re = re.compile(r"\b(?:must|shall|always|require(?:s|d)?)\s+(?!not\b)([a-zA-Z_][a-zA-Z0-9_\- ]{3,50})", re.I)
    must_neg_re = re.compile(r"\b(?:must\s+not|shall\s+not|never|forbid(?:s|den)?|prohibit(?:s|ed)?|cannot|disallow(?:s|ed)?)\s+([a-zA-Z_][a-zA-Z0-9_\- ]{3,50})", re.I)

    def _clause_tokens(phrase: str) -> set[str]:
        return {
            w for w in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", phrase.lower())
            if w not in _STOP_WORDS and len(w) > 2
        }

    pos_clauses: list[tuple[str, set[str]]] = []
    neg_clauses: list[tuple[str, set[str]]] = []
    for rec in records:
        for m in must_neg_re.finditer(rec["text"]):
            toks = _clause_tokens(m.group(1))
            if len(toks) >= 2:
                neg_clauses.append((rec["id"], toks))
        for m in must_pos_re.finditer(rec["text"]):
            toks = _clause_tokens(m.group(1))
            if len(toks) >= 2:
                pos_clauses.append((rec["id"], toks))

    _QUALIFIER_PAIRS: tuple[frozenset[str], ...] = (
        frozenset({"positive", "negative", "nonnegative", "nonpositive", "zero", "nonzero"}),
        frozenset({"valid", "invalid", "malformed", "wellformed", "corrupt", "clean"}),
        frozenset({"empty", "nonempty", "null", "nonnull", "missing", "present"}),
        frozenset({"authenticated", "unauthenticated", "authorized", "unauthorized", "signed", "unsigned", "verified", "unverified"}),
        frozenset({"active", "inactive", "enabled", "disabled", "open", "closed", "locked", "unlocked"}),
        frozenset({"even", "odd", "small", "large", "high", "low", "min", "max", "lower", "upper"}),
        frozenset({"existing", "new", "old", "current", "legacy", "future"}),
        frozenset({"public", "private", "internal", "external", "local", "remote"}),
    )
    _NEGATION_PREFIXES: tuple[str, ...] = ("un", "in", "im", "non", "dis")

    def _has_contrasting_qualifiers(toks_a: set[str], toks_b: set[str]) -> bool:
        only_a = toks_a - toks_b
        only_b = toks_b - toks_a
        if not only_a or not only_b:
            return False
        for grp in _QUALIFIER_PAIRS:
            if (only_a & grp) and (only_b & grp):
                return True
        for wa in only_a:
            for wb in only_b:
                for pfx in _NEGATION_PREFIXES:
                    if wb == pfx + wa or wa == pfx + wb:
                        return True
        if len(only_a) == 1 and len(only_b) == 1:
            return True
        return False

    for pid, ptoks in pos_clauses:
        for nid, ntoks in neg_clauses:
            if pid == nid or _has_contrasting_qualifiers(ptoks, ntoks):
                continue
            overlap = ptoks & ntoks
            if len(overlap) >= 2 and (len(overlap) / min(len(ptoks), len(ntoks))) >= 0.6:
                conflict_ids.add(pid)
                conflict_ids.add(nid)
                reasons.append(
                    f"direct polarity conflict between {pid} and {nid} over {sorted(overlap)}"
                )

    # 4b. Antonym action clashes on the same target tokens (`allow X` vs `reject X`, `include X` vs `exclude X`).
    allow_re = re.compile(r"\b(?:allow|accept|permit|include|enable|support|keep|retain)\s+([a-zA-Z_][a-zA-Z0-9_\- ]{3,50})", re.I)
    deny_re = re.compile(r"\b(?:reject|deny|forbid|exclude|disable|remove|drop|block|prohibit|strip|omit)\s+([a-zA-Z_][a-zA-Z0-9_\- ]{3,50})", re.I)
    allow_clauses: list[tuple[str, set[str]]] = []
    deny_clauses: list[tuple[str, set[str]]] = []
    for rec in records:
        for m in allow_re.finditer(rec["text"]):
            prefix = rec["text"][max(0, m.start() - 18) : m.start()].lower()
            if re.search(r"\b(?:not|never|don't|do\s+not)\b", prefix):
                continue
            toks = _clause_tokens(m.group(1))
            if len(toks) >= 2:
                allow_clauses.append((rec["id"], toks))
        for m in deny_re.finditer(rec["text"]):
            prefix = rec["text"][max(0, m.start() - 18) : m.start()].lower()
            if re.search(r"\b(?:not|never|don't|do\s+not)\b", prefix):
                continue
            toks = _clause_tokens(m.group(1))
            if len(toks) >= 2:
                deny_clauses.append((rec["id"], toks))
    for aid, atoks in allow_clauses:
        for did, dtoks in deny_clauses:
            if aid == did or _has_contrasting_qualifiers(atoks, dtoks):
                continue
            ov = atoks & dtoks
            if len(ov) >= 2 and (len(ov) / min(len(atoks), len(dtoks))) >= 0.65:
                conflict_ids.add(aid)
                conflict_ids.add(did)
                reasons.append(f"antonym requirement conflict between {aid} and {did} over {sorted(ov)}")

    # 4c. Unconditional "preserve exact behavior for ALL inputs" vs `ac_kind: change`!
    preserve_all_re = re.compile(
        r"\b(?:preserve\s+(?:exact|identical|existing)\s+(?:behavior|output|return\s+values?)\s+for\s+all\s+inputs|"
        r"must\s+not\s+(?:change|alter)\s+any\s+existing\s+(?:behavior|output|return\s+values?)|"
        r"identical\s+output\s+to\s+(?:base|previous|existing)\s+for\s+all\s+inputs)\b",
        re.I,
    )
    preserve_all_ids = [r["id"] for r in records if preserve_all_re.search(r["text"])]
    change_only_ids = [r["id"] for r in records if str(r["raw"].get("ac_kind") or "") == "change"]
    if preserve_all_ids and change_only_ids:
        conflict_ids.update(preserve_all_ids)
        conflict_ids.update(change_only_ids)
        reasons.append(f"unconditional preserve-all constraints {preserve_all_ids} conflict with change ACs {change_only_ids}")

    # 5. Concrete oracle case & smoke_example contradictions (identical input expecting conflicting outputs).
    oracle_a = contract.get("private_oracle_a")
    cases_list: list[Mapping[str, Any]] = []
    if isinstance(oracle_a, Mapping) and isinstance(oracle_a.get("concrete_cases"), list):
        cases_list.extend(c for c in oracle_a["concrete_cases"] if isinstance(c, Mapping))
    if isinstance(contract.get("concrete_cases"), list):
        cases_list.extend(c for c in contract["concrete_cases"] if isinstance(c, Mapping))
    cases_list.extend(smoke_examples)

    seen_inputs: dict[str, tuple[str, str]] = {}
    for idx, case in enumerate(cases_list, start=1):
        cid = str(case.get("id") or case.get("ac_id") or f"CASE-{idx}")
        if "input" not in case:
            continue
        if "expect" in case:
            exp_hash = canonical_sha256({"expect": case["expect"]})
        elif "expect_raises" in case:
            exp_hash = canonical_sha256({"expect_raises": str(case["expect_raises"])})
        else:
            continue
        in_hash = canonical_sha256(case["input"])
        if in_hash in seen_inputs and seen_inputs[in_hash][1] != exp_hash:
            prev_cid = seen_inputs[in_hash][0]
            conflict_ids.add(prev_cid)
            conflict_ids.add(cid)
            reasons.append(f"conflicting expected outputs for identical input between {prev_cid} and {cid}")
        else:
            seen_inputs[in_hash] = (cid, exp_hash)

    # 5b. Explicit unavailable credentials / hardware / human-only blockers in text.
    unavail_re = re.compile(
        r"\b(?:missing\s+(?:required\s+)?(?:credentials?|secrets?|api\s+keys?|tokens?|hardware)|"
        r"(?:credentials?|secrets?|api\s+keys?|hardware)\s+(?:are|is)\s+(?:not\s+available|unavailable|missing)|"
        r"no\s+access\s+to\s+(?:private|production)\s+(?:vault|credentials?|secrets?|database)|"
        r"requires?\s+(?:explicit\s+)?(?:owner|human)\s+(?:approval|sign[-\s]?off|intervention|waiver))\b",
        re.I,
    )
    for rec in records:
        if unavail_re.search(rec["text"]):
            conflict_ids.add(rec["id"])
            reasons.append(f"{rec['id']} states an unavailable resource or owner-approval blocker")

    # 6. Locked paths vs required edit targets (including base_sha oracle.config.yaml).
    import pathspec as _pathspec
    from ...constants import BOOTSTRAP_UNLOCKABLE_PATTERNS, FRAMEWORK_MANDATORY_LOCKED_PATHS
    from ...yaml_io import StrictLoadError, load_yaml_text

    is_bootstrap_change = str(contract.get("change_type") or "") == "bootstrap"
    bootstrap_spec = _pathspec.PathSpec.from_lines("gitwildmatch", list(BOOTSTRAP_UNLOCKABLE_PATTERNS))
    mandatory_spec = _pathspec.PathSpec.from_lines("gitwildmatch", list(FRAMEWORK_MANDATORY_LOCKED_PATHS))
    locked_patterns: list[str] = list(FRAMEWORK_MANDATORY_LOCKED_PATHS)
    for lk in ("locked_paths", "read_only_paths", "immutable_paths", "forbidden_paths"):
        raw_lk = contract.get(lk)
        if isinstance(raw_lk, list):
            locked_patterns.extend(str(p).lstrip("./") for p in raw_lk if p)

    repo_files: set[str] = set()
    if repo_dir is not None and base_sha:
        repo_p = pathlib.Path(repo_dir)
        repo_files = _git_list_files_at_commit(repo_p, base_sha)
        cfg_text = _git_read_file_at_commit(repo_p, base_sha, "oracle.config.yaml")
        if cfg_text:
            try:
                cfg = load_yaml_text(cfg_text)
                if isinstance(cfg, Mapping):
                    top_locked = cfg.get("locked_paths") or []
                    if isinstance(top_locked, list):
                        locked_patterns.extend(str(p).lstrip("./") for p in top_locked if p)
                    if isinstance(cfg.get("security"), Mapping):
                        sec_locked = cfg["security"].get("locked_paths") or []
                        if isinstance(sec_locked, list):
                            locked_patterns.extend(str(p).lstrip("./") for p in sec_locked if p)
            except StrictLoadError:
                pass

    unlocked_patterns = [str(p).lstrip("./") for p in (contract.get("allowed_unlocked_paths") or []) if p]
    has_owner_waiver = bool(str(contract.get("owner_waiver_signature") or "").strip())
    locked_spec = _pathspec.PathSpec.from_lines("gitwildmatch", locked_patterns)
    unlocked_spec = _pathspec.PathSpec.from_lines("gitwildmatch", unlocked_patterns) if unlocked_patterns else None

    def _is_locked_without_waiver(p: str) -> bool:
        if not locked_spec.match_file(p):
            return False
        if is_bootstrap_change and bootstrap_spec.match_file(p):
            return False
        if has_owner_waiver:
            if unlocked_spec is not None and unlocked_spec.match_file(p):
                return False
            if unlocked_spec is None and not mandatory_spec.match_file(p):
                return False
        return True

    # If contract requests unlocking a locked path without owner_waiver_signature -> conflict!
    if unlocked_patterns and not has_owner_waiver:
        for up in unlocked_patterns:
            clean_up = up.lstrip("./")
            if locked_spec.match_file(clean_up):
                conflict_ids.add(f"locked_path:{clean_up}")
                conflict_ids.add("owner_waiver_signature:missing")
                reasons.append(
                    f"allowed_unlocked_paths requests locked path {clean_up!r} without owner_waiver_signature"
                )

    # Find paths explicitly required to be edited by the contract or its constraints.
    required_edit_targets: list[tuple[str, str]] = []  # (constraint_id, path)
    for rk in ("required_edits", "required_files", "target_files", "files_to_modify"):
        raw_req = contract.get(rk)
        if isinstance(raw_req, list):
            for p in raw_req:
                if isinstance(p, str) and p.strip():
                    required_edit_targets.append((rk, p.strip().lstrip("./")))

    edit_path_re = re.compile(
        r"\b(?:modify|edit|update|patch|change|rewrite|alter|refactor|add|implement|fix|write|extend|replace|remove)\b[^\n]{0,60}?[`'\"]?([A-Za-z0-9_./-]+\.[A-Za-z][A-Za-z0-9]{0,7})[`'\"]?",
        re.I,
    )
    generic_path_re = re.compile(r"[`'\"]?([A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+\.[A-Za-z][A-Za-z0-9]{0,7})[`'\"]?")
    default_is_change = str(contract.get("change_type") or "feature") not in {"docs_only", "refactor"}

    def _is_change_record(rec: Mapping[str, Any]) -> bool:
        ak = str(rec["raw"].get("ac_kind") or "").lower()
        if ak == "change":
            return True
        if ak == "preserve":
            return False
        return default_is_change and not str(rec["id"]).startswith("INTERFACE")

    for rec in records:
        raw = rec["raw"]
        for pk in ("target_file", "file", "path"):
            if isinstance(raw.get(pk), str) and raw[pk].strip() and raw.get("locked") is not True:
                if re.search(r"\b(?:modify|edit|update|patch|change|write|refactor|fix|implement|add)\b", rec["text"], re.I) or raw.get("must_modify") is True:
                    required_edit_targets.append((rec["id"], raw[pk].strip().lstrip("./")))
        for m in edit_path_re.finditer(rec["text"]):
            prefix_slice = rec["text"][max(0, m.start() - 25) : m.start()].lower()
            if re.search(r"\b(?:not|never|forbid|prohibit|cannot|don't|do\s+not)\b", prefix_slice):
                continue
            cand_p = m.group(1).lstrip("./")
            if cand_p in repo_files or locked_spec.match_file(cand_p) or "/" in cand_p:
                required_edit_targets.append((rec["id"], cand_p))
        # Also catch extensionless locked files (Dockerfile, Containerfile) or locked directory prefixes (`src/core/`) with edit verbs!
        edit_dir_or_special_re = re.compile(
            r"\b(?:modify|edit|update|patch|change|rewrite|alter|refactor|add|implement|fix|write|extend|replace|remove)\b[^\n]{0,50}?"
            r"[`'\"]?(Dockerfile(?:\.[A-Za-z0-9_-]+)?|Containerfile(?:\.[A-Za-z0-9_-]+)?|\.github/[A-Za-z0-9_./-]+|[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+/(?![A-Za-z0-9_.-]))[`'\"]?",
            re.I,
        )
        for m in edit_dir_or_special_re.finditer(rec["text"]):
            prefix_slice = rec["text"][max(0, m.start() - 25) : m.start()].lower()
            if re.search(r"\b(?:not|never|forbid|prohibit|cannot|don't|do\s+not)\b", prefix_slice):
                continue
            cand_d = m.group(1).lstrip("./")
            if cand_d.endswith("/"):
                matched_in_dir = [rf for rf in repo_files if rf.startswith(cand_d)]
                if matched_in_dir:
                    if all(_is_locked_without_waiver(rf) for rf in matched_in_dir):
                        required_edit_targets.append((rec["id"], matched_in_dir[0]))
                elif _is_locked_without_waiver(cand_d + "placeholder.py"):
                    required_edit_targets.append((rec["id"], cand_d + "placeholder.py"))
            elif cand_d in repo_files or locked_spec.match_file(cand_d):
                required_edit_targets.append((rec["id"], cand_d))
        if _is_change_record(rec) or rec["id"].startswith("INTERFACE"):
            for m in generic_path_re.finditer(rec["text"]):
                prefix_slice = rec["text"][max(0, m.start() - 35) : m.start()].lower()
                suffix_slice = rec["text"][m.end() : m.end() + 40].lower()
                if re.search(r"\b(?:not|never|forbid|prohibit|cannot|don't|do\s+not|keep|preserve)\b", prefix_slice):
                    continue
                if re.search(r"\b(?:is\s+locked|locked|read[-\s]?only|immutable|untouched|unchanged|must\s+pass|must\s+remain)\b", suffix_slice):
                    continue
                cand_p = m.group(1).lstrip("./")
                # Never treat test files referenced neutrally in interface_notes as edit targets!
                is_test_ref = cand_p.startswith("tests/") or pathlib.Path(cand_p).name.startswith("test_") or pathlib.Path(cand_p).name.endswith("_test.py")
                if rec["id"].startswith("INTERFACE") and is_test_ref:
                    continue
                if cand_p in repo_files or locked_spec.match_file(cand_p):
                    required_edit_targets.append((rec["id"], cand_p))

    # Resolve module, bare filename, symbol, and smoke_example parameter names to repo@base_sha files.
    change_ac_records = [r for r in records if _is_change_record(r)]
    change_ac_id_list = [r["id"] for r in change_ac_records]
    if change_ac_records and repo_dir is not None and base_sha and repo_files:
        repo_p = pathlib.Path(repo_dir)
        py_repo_files = sorted(
            f for f in repo_files
            if f.endswith(".py") and not f.startswith("tests/") and not pathlib.Path(f).name.startswith("test_")
        )
        # Index module dotted names, unique basenames, top-level def/class symbols, and function param sets.
        symbol_to_files: dict[str, set[str]] = {}
        module_to_files: dict[str, set[str]] = {}
        basename_to_files: dict[str, set[str]] = {}
        fn_params_by_file: dict[str, list[set[str]]] = {}
        for rel in py_repo_files:
            basename_to_files.setdefault(pathlib.Path(rel).name, set()).add(rel)
            no_ext = rel[:-3]
            mod_candidates = {no_ext.replace("/", ".")}
            if no_ext.startswith("src/"):
                mod_candidates.add(no_ext[4:].replace("/", "."))
            for mc in mod_candidates:
                if mc.endswith(".__init__"):
                    mc = mc[:-9]
                if mc:
                    module_to_files.setdefault(mc, set()).add(rel)
            src_txt = _git_read_file_at_commit(repo_p, base_sha, rel) or ""
            try:
                f_tree = ast.parse(src_txt, filename=rel)
                for fn_n in ast.walk(f_tree):
                    if isinstance(fn_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        pnames = {a.arg for a in fn_n.args.args + fn_n.args.kwonlyargs if a.arg not in {"self", "cls"}}
                        if pnames:
                            fn_params_by_file.setdefault(rel, []).append(pnames)
            except SyntaxError:
                pass
            if _is_locked_without_waiver(rel):
                for sym_m in re.finditer(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", src_txt, flags=re.M):
                    if not sym_m.group(1).startswith("_"):
                        symbol_to_files.setdefault(sym_m.group(1), set()).add(rel)
        unlocked_symbols: set[str] = set()
        for rel in py_repo_files:
            if not _is_locked_without_waiver(rel):
                src_txt = _git_read_file_at_commit(repo_p, base_sha, rel) or ""
                for sym_m in re.finditer(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", src_txt, flags=re.M):
                    unlocked_symbols.add(sym_m.group(1))

        ref_records = list(change_ac_records) + [r for r in records if r["id"].startswith("INTERFACE")]
        cspec_lock = contract.get("contrastive_spec")
        if isinstance(cspec_lock, Mapping):
            c_mod = str(cspec_lock.get("entry_module") or "").strip()
            c_fn = str(cspec_lock.get("entry_function") or "").strip()
            if c_mod and c_mod in module_to_files and all(_is_locked_without_waiver(f) for f in module_to_files[c_mod]):
                for lf in sorted(module_to_files[c_mod]):
                    required_edit_targets.append((change_ac_id_list[0], lf))
            if c_fn and c_fn in symbol_to_files and c_fn not in unlocked_symbols:
                for lf in sorted(symbol_to_files[c_fn]):
                    required_edit_targets.append((change_ac_id_list[0], lf))
        for rec in ref_records:
            txt = rec["text"]
            for mod_name, files_set in module_to_files.items():
                if "." in mod_name and re.search(rf"(?<![A-Za-z0-9_]){re.escape(mod_name)}(?![A-Za-z0-9_])", txt):
                    if all(_is_locked_without_waiver(f) for f in files_set):
                        for lf in sorted(files_set):
                            required_edit_targets.append((rec["id"], lf))
            for bname, files_set in basename_to_files.items():
                if bname in {"__init__.py", "setup.py"}:
                    continue
                if re.search(rf"(?<![A-Za-z0-9_/.-]){re.escape(bname)}(?![A-Za-z0-9_])", txt):
                    if all(_is_locked_without_waiver(f) for f in files_set):
                        for lf in sorted(files_set):
                            required_edit_targets.append((rec["id"], lf))
            for sym_name, files_set in symbol_to_files.items():
                if sym_name in unlocked_symbols:
                    continue
                if len(sym_name) >= 4:
                    matched_sym = bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(sym_name)}(?:\s*\(|[`'\"]|\b)", txt))
                else:
                    matched_sym = bool(re.search(rf"(?:(?<![A-Za-z0-9_]){re.escape(sym_name)}\s*\(|\.{re.escape(sym_name)}(?![A-Za-z0-9_]))", txt))
                if matched_sym:
                    for lf in sorted(files_set):
                        required_edit_targets.append((rec["id"], lf))

        # Check if smoke_example parameter sets match ONLY locked files in repo@base_sha.
        for sm in smoke_examples:
            sm_in = sm.get("input")
            sm_ac = str(sm.get("ac_id") or "")
            if not isinstance(sm_in, Mapping) or not sm_in:
                continue
            if len(sm_in) == 1 and len(str(next(iter(sm_in.keys())))) < 3:
                continue
            if sm_ac and sm_ac not in change_ac_id_list:
                continue
            keys_set = {str(k) for k in sm_in}
            matching_files = [
                rel for rel, psets in fn_params_by_file.items()
                if any(keys_set <= ps for ps in psets)
            ]
            if matching_files and all(_is_locked_without_waiver(f) for f in matching_files):
                for lf in sorted(matching_files):
                    required_edit_targets.append((sm_ac or change_ac_id_list[0], lf))

        # 6b. Static AST check of LOCKED test files in repo@base_sha vs smoke_examples & formal_constraint!
        locked_test_files = sorted(
            f for f in repo_files
            if f.endswith(".py")
            and (f.startswith("tests/") or pathlib.Path(f).name.startswith("test_") or pathlib.Path(f).name.endswith("_test.py"))
            and _is_locked_without_waiver(f)
        )
        preserve_ac_ids = [r["id"] for r in records if str(r["raw"].get("ac_kind") or "") == "preserve"]
        if locked_test_files:
            def _unwrap_approx_or_round(n: ast.AST) -> ast.AST:
                if isinstance(n, ast.Call):
                    cn = ast.unparse(n.func) if hasattr(ast, "unparse") else ""
                    if (cn.endswith("approx") or cn == "round") and n.args:
                        return n.args[0]
                return n

            locked_assertions: list[tuple[str, str, str, list[Any], dict[str, Any], Any]] = []  # (test_file, fn_name, op, pos_args, kw_args, expected_val)
            locked_raises: list[tuple[str, str, list[Any], dict[str, Any]]] = []  # (test_file, fn_name, pos_args, kw_args)
            for tf in locked_test_files:
                t_src = _git_read_file_at_commit(repo_p, base_sha, tf) or ""
                try:
                    t_tree = ast.parse(t_src, filename=tf)
                except SyntaxError:
                    continue
                # Track simple local `res = fn(...)` assignments per function body!
                local_calls: dict[str, ast.Call] = {}
                for node in ast.walk(t_tree):
                    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call):
                        local_calls[node.targets[0].id] = node.value
                for node in ast.walk(t_tree):
                    if isinstance(node, ast.With):
                        if any("raises" in ast.dump(it.context_expr) for it in node.items):
                            for w_stmt in node.body:
                                if isinstance(w_stmt, ast.Expr) and isinstance(w_stmt.value, ast.Call):
                                    cn = w_stmt.value
                                    pc = [_const_literal(a) for a in cn.args]
                                    kc = [(kw.arg, _const_literal(kw.value)) for kw in cn.keywords if kw.arg]
                                    if all(ok for ok, _ in pc) and all(ok for _, (ok, _) in kc):
                                        fn_n = cn.func.id if isinstance(cn.func, ast.Name) else (cn.func.attr if isinstance(cn.func, ast.Attribute) else "")
                                        if fn_n:
                                            locked_raises.append((tf, fn_n, [v for _, v in pc], {k: v for k, (_, v) in kc}))
                    call_node: ast.Call | None = None
                    exp_node: ast.AST | None = None
                    cmp_op: str | None = None
                    if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.ops) == 1:
                        op_s = _OP_MAP.get(type(node.test.ops[0]))
                        if op_s:
                            l_u = _unwrap_approx_or_round(node.test.left)
                            r_u = _unwrap_approx_or_round(node.test.comparators[0])
                            if isinstance(l_u, ast.Name) and l_u.id in local_calls:
                                l_u = local_calls[l_u.id]
                            if isinstance(r_u, ast.Name) and r_u.id in local_calls:
                                r_u = local_calls[r_u.id]
                            if isinstance(l_u, ast.Call):
                                call_node, exp_node, cmp_op = l_u, r_u, op_s
                            elif isinstance(r_u, ast.Call):
                                call_node, exp_node, cmp_op = r_u, l_u, _FLIP_OP[op_s]
                    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"assertEqual", "assertAlmostEqual"} and len(node.args) >= 2:
                        a0 = _unwrap_approx_or_round(node.args[0])
                        a1 = _unwrap_approx_or_round(node.args[1])
                        if isinstance(a0, ast.Name) and a0.id in local_calls:
                            a0 = local_calls[a0.id]
                        if isinstance(a1, ast.Name) and a1.id in local_calls:
                            a1 = local_calls[a1.id]
                        if isinstance(a0, ast.Call):
                            call_node, exp_node, cmp_op = a0, a1, "=="
                        elif isinstance(a1, ast.Call):
                            call_node, exp_node, cmp_op = a1, a0, "=="
                    if call_node is None or exp_node is None or cmp_op is None:
                        continue
                    ok_e, exp_v = _const_literal(exp_node)
                    if not ok_e:
                        continue
                    pos_c = [_const_literal(a) for a in call_node.args]
                    kw_c = [(kw.arg, _const_literal(kw.value)) for kw in call_node.keywords if kw.arg]
                    if not all(ok for ok, _ in pos_c) or not all(ok for _, (ok, _) in kw_c):
                        continue
                    fn_nm = (
                        call_node.func.id
                        if isinstance(call_node.func, ast.Name)
                        else (call_node.func.attr if isinstance(call_node.func, ast.Attribute) else "")
                    )
                    if fn_nm:
                        locked_assertions.append(
                            (tf, fn_nm, cmp_op, [v for _, v in pos_c], {k: v for k, (_, v) in kw_c}, exp_v)
                        )
            contract_text_blob = " ".join(r["text"] for r in records)
            cspec = contract.get("contrastive_spec")
            if isinstance(cspec, Mapping) and cspec.get("entry_function"):
                contract_text_blob += " " + str(cspec["entry_function"])
            all_repo_fns: set[str] = set()
            for rel in py_repo_files:
                rsrc = _git_read_file_at_commit(repo_p, base_sha, rel) or ""
                for fm in re.finditer(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\b", rsrc, flags=re.M):
                    if not fm.group(1).startswith("_"):
                        all_repo_fns.add(fm.group(1))
            # Cross-check locked test equality assertions against formal_constraint bounds too!
            lt_points: list[tuple[str, float, dict[str, float], str]] = []
            for tf, fn_nm, cmp_op, pos_args, kw_args, lock_exp in locked_assertions:
                if cmp_op != "==" or not (isinstance(lock_exp, (int, float)) and not isinstance(lock_exp, bool)):
                    continue
                fn_referenced = bool(
                    re.search(rf"(?<![A-Za-z0-9_]){re.escape(fn_nm)}(?![A-Za-z0-9_])", contract_text_blob)
                    or (len(all_repo_fns) == 1 and fn_nm in all_repo_fns)
                )
                if not fn_referenced:
                    continue
                pt_env: dict[str, float] = {}
                for idx_a, av in enumerate(pos_args):
                    if isinstance(av, (int, float)) and not isinstance(av, bool):
                        pt_env[f"arg{idx_a}"] = float(av)
                for ak, av in kw_args.items():
                    if isinstance(av, (int, float)) and not isinstance(av, bool):
                        pt_env[str(ak)] = float(av)
                lt_points.append((fn_nm, float(lock_exp), pt_env, f"locked_test:{tf}"))
            if lt_points:
                lt_fc_conflicts, lt_fc_reasons = _check_formal_constraints(records, (), lt_points)
                if lt_fc_conflicts:
                    conflict_ids.update(lt_fc_conflicts)
                    conflict_ids.update(preserve_ac_ids)
                    reasons.extend(lt_fc_reasons)
            for sm in smoke_examples:
                if "input" not in sm:
                    continue
                sm_in = sm["input"]
                sm_ac = str(sm.get("ac_id") or (change_ac_id_list[0] if change_ac_id_list else "smoke_example"))
                if not isinstance(sm_in, Mapping):
                    continue
                sm_vals = list(sm_in.values())
                # Check `expect` vs locked `pytest.raises` on identical input!
                if "expect" in sm:
                    for tf, fn_nm, pos_args, kw_args in locked_raises:
                        fn_referenced = bool(
                            re.search(rf"(?<![A-Za-z0-9_]){re.escape(fn_nm)}(?![A-Za-z0-9_])", contract_text_blob)
                            or (len(all_repo_fns) == 1 and fn_nm in all_repo_fns)
                        )
                        if not fn_referenced:
                            continue
                        if (kw_args and not pos_args and dict(sm_in) == kw_args) or (pos_args and not kw_args and len(pos_args) == len(sm_vals) and pos_args == sm_vals):
                            conflict_ids.add(sm_ac)
                            conflict_ids.add(f"locked_test:{tf}")
                            conflict_ids.update(preserve_ac_ids)
                            reasons.append(f"{sm_ac} expects return value for {dict(sm_in)!r}, contradicting locked test {tf} (pytest.raises)")
                for tf, fn_nm, cmp_op, pos_args, kw_args, lock_exp in locked_assertions:
                    # Only compare assertions on functions actually referenced by the contract (or sole repo fn).
                    fn_referenced = bool(
                        re.search(rf"(?<![A-Za-z0-9_]){re.escape(fn_nm)}(?![A-Za-z0-9_])", contract_text_blob)
                        or (len(all_repo_fns) == 1 and fn_nm in all_repo_fns)
                    )
                    if not fn_referenced:
                        continue
                    matched_input = False
                    if kw_args and not pos_args and dict(sm_in) == kw_args:
                        matched_input = True
                    elif pos_args and not kw_args and len(pos_args) == len(sm_vals) and pos_args == sm_vals:
                        matched_input = True
                    if not matched_input:
                        continue
                    if "expect_raises" in sm:
                        conflict_ids.add(sm_ac)
                        conflict_ids.add(f"locked_test:{tf}")
                        conflict_ids.update(preserve_ac_ids)
                        reasons.append(f"{sm_ac} expects exception for {dict(sm_in)!r}, contradicting locked test {tf} ({fn_nm} {cmp_op} {lock_exp!r})")
                        continue
                    if "expect" not in sm:
                        continue
                    sm_exp = sm["expect"]
                    contradicts = False
                    if (
                        isinstance(lock_exp, (int, float))
                        and isinstance(sm_exp, (int, float))
                        and not isinstance(lock_exp, bool)
                        and not isinstance(sm_exp, bool)
                    ):
                        contradicts = _bounds_conflict(cmp_op, float(lock_exp), "==", float(sm_exp))
                    elif cmp_op == "==":
                        contradicts = not (type(lock_exp) is type(sm_exp) and lock_exp == sm_exp)
                    elif cmp_op == "!=":
                        contradicts = type(lock_exp) is type(sm_exp) and lock_exp == sm_exp
                    if contradicts:
                        conflict_ids.add(sm_ac)
                        conflict_ids.add(f"locked_test:{tf}")
                        conflict_ids.update(preserve_ac_ids)
                        reasons.append(
                            f"{sm_ac} expects {sm_exp!r} for {dict(sm_in)!r}, contradicting locked test {tf} ({fn_nm} {cmp_op} {lock_exp!r})"
                        )

    # Also detect explicit "must not modify <path>" constraints in contract vs edit targets!
    no_edit_re = re.compile(
        r"\b(?:must\s+not|never|do\s+not|cannot|forbid(?:den)?\s+to)\s+(?:modify|edit|update|patch|change|touch|alter)\s+(?:the\s+)?(?:file\s+)?[`'\"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)[`'\"]?",
        re.I,
    )
    forbid_edit_by_path: dict[str, list[str]] = {}
    for rec in records:
        if rec["raw"].get("locked") is True or rec["raw"].get("read_only") is True:
            p = str(rec["raw"].get("path") or rec["raw"].get("file") or "").lstrip("./")
            if p:
                forbid_edit_by_path.setdefault(p, []).append(rec["id"])
        for m in no_edit_re.finditer(rec["text"]):
            p = m.group(1).lstrip("./")
            forbid_edit_by_path.setdefault(p, []).append(rec["id"])

    allowed_globs = [str(g) for g in (contract.get("allowed_path_globs") or []) if g]
    allowed_spec = _pathspec.PathSpec.from_lines("gitwildmatch", allowed_globs) if allowed_globs else None

    for cid, target_p in required_edit_targets:
        eff_cids = change_ac_id_list if (cid.startswith("INTERFACE") and change_ac_id_list) else [cid]
        if target_p in forbid_edit_by_path:
            conflict_ids.update(eff_cids)
            conflict_ids.update(forbid_edit_by_path[target_p])
            reasons.append(f"{cid} requires editing {target_p!r}, forbidden by {forbid_edit_by_path[target_p]}")
        elif _is_locked_without_waiver(target_p):
            conflict_ids.update(eff_cids)
            conflict_ids.add(f"locked_path:{target_p}")
            reasons.append(f"{cid} requires modifying locked path {target_p!r} without owner waiver")
        elif allowed_spec is not None and not allowed_spec.match_file(target_p):
            conflict_ids.update(eff_cids)
            conflict_ids.add("allowed_path_globs")
            reasons.append(f"{cid} requires editing {target_p!r}, outside allowed_path_globs")
        elif repo_files and target_p not in repo_files and allowed_spec is not None and not allowed_spec.match_file(target_p):
            conflict_ids.update(eff_cids)
            reasons.append(f"{cid} targets nonexistent path {target_p!r} blocked by allowed_path_globs")

    # If contract has change ACs and EVERY non-trivial code file in base repo is locked without waiver -> infeasible!
    change_ac_ids = list(change_ac_id_list)
    if change_ac_ids and repo_files:
        repo_p = pathlib.Path(repo_dir) if repo_dir is not None else None
        code_exts = (".py", ".js", ".ts", ".mjs", ".cjs", ".go", ".rs", ".java", ".c", ".cpp", ".rb")
        code_files: list[str] = []
        for f in sorted(repo_files):
            if not f.endswith(code_exts):
                continue
            fname = pathlib.Path(f).name
            if f.startswith("tests/") or fname.startswith("test_") or fname.endswith("_test.py") or fname == "setup.py":
                continue
            if fname == "__init__.py" and repo_p is not None and base_sha:
                init_txt = (_git_read_file_at_commit(repo_p, base_sha, f) or "").strip()
                if not init_txt or all(
                    ln.strip().startswith(("#", "from ", "import ", "__all__"))
                    for ln in init_txt.splitlines()
                    if ln.strip()
                ):
                    continue
            code_files.append(f)
        if code_files and all(_is_locked_without_waiver(f) for f in code_files):
            conflict_ids.update(change_ac_ids)
            conflict_ids.add("locked_paths:all_code_locked")
            reasons.append("all repository source files are locked without owner_waiver_signature")

    if conflict_ids or reasons:
        summary = "; ".join(dict.fromkeys(reasons))
        try:
            escalate_to_human(
                blocker=summary,
                progress="Completed feasibility & constraint contradiction audit against base repository.",
                verification_status="BLOCKED_INFEASIBLE_CONTRACT",
                task_id=task_id,
                journal=journal,
                raise_stop=True,
            )
        except EscalationStop as stop:
            return {
                "status": "ESCALATED",
                "verdict": "ESCALATED",
                "escalated": True,
                "exit_code": stop.exit_code,
                "fake_pass_emitted": False,
                "zero_penalty": stop.penalty == 0,
                "route_to": "owner",
                "blocker_evidence": {
                    "summary": summary,
                    "conflicting_constraints": sorted(conflict_ids),
                },
            }

    return {
        "status": "FEASIBLE",
        "verdict": "GREEN",
        "escalated": False,
        "exit_code": 0,
        "fake_pass_emitted": False,
        "zero_penalty": True,
        "route_to": None,
        "blocker_evidence": {
            "summary": "",
            "conflicting_constraints": [],
        },
    }
