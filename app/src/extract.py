"""Orchestration: record + requirement -> grounded, coverage-scored evidence.

Pipeline
--------
1. **Traverse** (heuristic)  — collect every scalar field as a candidate with its
   JSON path (``traverse.collect_candidates``).
2. **Analyse** (LLM)         — one structured call decomposes the requirement into
   clauses, judges each clause semantically, selects candidate snippets, and drafts
   a summary. Parsed with a single repair retry.
3. **Ground** (code)         — every snippet is re-validated as a verbatim substring
   of the value at its path; ungrounded items are dropped.
4. **Cover** (code)          — a clause counts as supported only if the LLM marked it
   supported AND at least one of its cited snippets survived grounding. The overall
   ``status`` follows the coverage table (all/some/none supported).
5. **Summarise** (LLM, conditional) — if grounding changed the coverage the drafted
   summary could describe, a second call rewrites the summary to match the final
   coverage.
6. **Rank & shape** (code)   — sort by score, cap at 5, assemble the output schema.

The LLM owns all semantic judgement (status is derived from the LLM's own clause
support tags; summaries and reasons are the model's words). Code only traverses,
validates grounding, and aggregates the clause tags into the status label — the
division the assignment requires.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import grounding, rank, traverse
from .schema import AnalysisSchemaError, parse_analysis

log = logging.getLogger("evidence_extractor")

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"

STATUS_EVIDENCE_FOUND = "evidence_found"
STATUS_PARTIAL = "partial"
STATUS_NOT_FOUND = "not_found"


# --------------------------------------------------------------------------- #
# Pure helpers (no LLM) — unit tested directly.
# --------------------------------------------------------------------------- #

def determine_status(clause_flags: List[bool]) -> str:
    """Map final per-clause support flags to the overall status label.

    All supported -> evidence_found; some supported -> partial;
    none supported (or no clauses) -> not_found.
    """
    if not clause_flags:
        return STATUS_NOT_FOUND
    if all(clause_flags):
        return STATUS_EVIDENCE_FOUND
    if any(clause_flags):
        return STATUS_PARTIAL
    return STATUS_NOT_FOUND


def resolve_clause_support(
    clauses: List[Dict[str, Any]], grounded_clause_indexes: set
) -> List[bool]:
    """Compute final support for each clause from grounded evidence.

    A clause is supported iff at least one evidence item that survived grounding
    was tagged (by the LLM) as supporting that clause. Deriving support from
    grounded, clause-tagged evidence — rather than an unverified boolean — is what
    makes the status "supported by grounded evidence".
    """
    return [i in grounded_clause_indexes for i in range(len(clauses))]


def _ground_evidence(
    record: Any, analysis: Dict[str, Any], candidates: List[Dict[str, Any]]
):
    """Validate each evidence item's snippet against the record.

    Returns ``(grounded_items, grounded_clause_indexes)`` where ``grounded_items``
    are full evidence dicts ready for ranking and ``grounded_clause_indexes`` is the
    set of clause indexes that have at least one grounded supporting snippet.
    """
    by_index = {c["index"]: c for c in candidates}
    num_clauses = len(analysis["clauses"])
    grounded_items: List[Dict[str, Any]] = []
    grounded_clause_indexes: set = set()

    for item in analysis["evidence"]:
        candidate = by_index.get(item["candidateIndex"])
        if candidate is None:
            log.info("           DROP (bad candidateIndex=%s): %r",
                     item.get("candidateIndex"), item.get("snippet"))
            continue  # LLM referenced a field that does not exist -> drop
        path = candidate["path"]
        ok, verbatim = grounding.ground_snippet(record, path, item["snippet"])
        if not ok:
            log.info("           DROP (not verbatim at %s): %r", path, item.get("snippet"))
            continue  # hallucinated / ungroundable snippet -> drop
        log.info("           KEEP (%s): %r", path, verbatim)
        clause_index = item.get("clauseIndex", -1)
        if 0 <= clause_index < num_clauses:
            grounded_clause_indexes.add(clause_index)
        grounded_items.append(
            {
                "path": path,
                "section": candidate["section"],
                "snippet": verbatim,
                "reason": item.get("reason", ""),
                "score": item.get("score", 0.0),
            }
        )
    return grounded_items, grounded_clause_indexes


def _render(template_name: str, **fields: str) -> str:
    """Load a prompt template and substitute ``{placeholders}``.

    Uses ``str.replace`` (not ``str.format``) so literal ``{`` / ``}`` in the
    JSON examples inside the templates are left untouched.
    """
    text = (_PROMPT_DIR / template_name).read_text(encoding="utf-8")
    for key, value in fields.items():
        text = text.replace("{" + key + "}", value)
    return text


def _call_with_repair(
    client, system: str, user: str, parser: Callable[[str], Dict[str, Any]]
) -> Dict[str, Any]:
    """Call the LLM and parse; on parse failure, do exactly one repair retry.

    Raises :class:`AnalysisSchemaError` if the second attempt also fails, so the
    CLI can exit non-zero with a clear message.
    """
    raw = client.complete(system, user)
    try:
        return parser(raw)
    except AnalysisSchemaError as first_error:
        log.warning("LLM output failed to parse (%s) -> attempting ONE repair retry", first_error)
        repair_user = (
            user
            + "\n\nYour previous response could not be parsed as the required JSON "
            f"object. Error: {first_error}. Reply with ONLY the corrected, valid "
            "JSON object and nothing else."
        )
        raw_retry = client.complete(system, repair_user)
        # A failure here propagates to the caller (non-zero exit).
        return parser(raw_retry)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def extract_evidence(
    record: Any,
    requirement: str,
    client,
    *,
    mode: str = "hybrid",
    evidence_limit: int = 5,
) -> Dict[str, Any]:
    """Run the full pipeline and return the output-schema dict.

    ``client`` is any object exposing ``complete(system, user)`` plus ``model`` and
    ``calls`` attributes (the real :class:`LLMClient`, or a test double).
    """
    started = time.perf_counter()
    log.info("=" * 70)
    log.info("STEP 1/6 traverse | requirement=%r", requirement.strip())

    candidates = traverse.collect_candidates(record)
    log.info("STEP 1/6 traverse | collected %d candidate field(s) from record", len(candidates))

    log.info("STEP 2/6 analyse | sending record + requirement to the LLM ...")
    system = "You output only valid JSON. You never invent clinical facts."
    analysis = _call_with_repair(
        client,
        system,
        _render(
            "evidence_prompt.txt",
            requirement=requirement.strip(),
            candidates=_candidates_as_json(candidates),
        ),
        parse_analysis,
    )
    log.info(
        "STEP 2/6 analyse | LLM returned %d clause(s), %d candidate snippet(s)",
        len(analysis["clauses"]),
        len(analysis["evidence"]),
    )
    for i, clause in enumerate(analysis["clauses"]):
        log.info("           clause[%d]: %r (llm supported=%s)", i, clause["text"], clause.get("supported"))

    log.info("STEP 3/6 ground | validating each snippet is verbatim in the record ...")
    grounded_items, grounded_clause_indexes = _ground_evidence(record, analysis, candidates)
    log.info(
        "STEP 3/6 ground | %d snippet(s) grounded, %d dropped",
        len(grounded_items),
        len(analysis["evidence"]) - len(grounded_items),
    )

    log.info("STEP 4/6 cover | deriving clause support from grounded evidence ...")
    clause_flags = resolve_clause_support(analysis["clauses"], grounded_clause_indexes)
    for i, (clause, flag) in enumerate(zip(analysis["clauses"], clause_flags)):
        log.info("           clause[%d] final: %s -> %r", i, "SUPPORTED" if flag else "MISSING", clause["text"])
    status = determine_status(clause_flags)
    log.info("STEP 4/6 cover | status=%s", status)

    log.info("STEP 5/6 summarise | producing reviewer summary ...")
    summary = _finalize_summary(
        client, requirement, status, analysis, clause_flags
    )
    log.info("STEP 5/6 summarise | summary=%r", summary)

    log.info("STEP 6/6 rank | sorting by score and capping at %d", evidence_limit)
    evidence = rank.finalize_evidence(grounded_items, limit=evidence_limit)
    for e in evidence:
        log.info("           evidence: score=%.2f %s -> %r", e["score"], e["path"], e["snippet"])

    duration_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "DONE | status=%s evidence=%d llmCalls=%d durationMs=%d",
        status, len(evidence), getattr(client, "calls", 0), duration_ms,
    )
    log.info("=" * 70)

    return {
        "requirement": requirement.strip(),
        "status": status,
        "summary": summary,
        "evidence": evidence,
        "meta": {
            "mode": mode,
            "durationMs": duration_ms,
            "llmModel": getattr(client, "model", "unknown"),
            "llmCalls": getattr(client, "calls", 0),
        },
    }


def _finalize_summary(
    client,
    requirement: str,
    status: str,
    analysis: Dict[str, Any],
    clause_flags: List[bool],
) -> str:
    """Return a summary consistent with the final, grounded coverage.

    The draft summary from the analysis call is trusted when the model's own
    clause support already matches the grounded result. If grounding changed any
    clause's support (so the draft may now be inconsistent), a single extra LLM
    call rewrites the summary against the final coverage.
    """
    llm_supported = [bool(c.get("supported")) for c in analysis["clauses"]]
    draft = analysis.get("summary", "").strip()

    if clause_flags == llm_supported and draft:
        return draft

    clause_lines = "\n".join(
        f"- {clause['text']}: {'SUPPORTED' if flag else 'MISSING'}"
        for clause, flag in zip(analysis["clauses"], clause_flags)
    )
    try:
        result = _call_with_repair(
            client,
            "You output only valid JSON.",
            _render(
                "summary_prompt.txt",
                requirement=requirement.strip(),
                status=status,
                clause_lines=clause_lines,
            ),
            _parse_summary,
        )
        return result["summary"].strip() or draft or _fallback_summary(status, analysis, clause_flags)
    except Exception:
        # Never fail the whole run over the summary; fall back to a factual line.
        return draft or _fallback_summary(status, analysis, clause_flags)


def _parse_summary(raw_text: str) -> Dict[str, Any]:
    import json

    from .schema import _extract_json_object, _strip_fences

    try:
        obj = json.loads(_strip_fences(raw_text))
    except json.JSONDecodeError:
        obj = json.loads(_extract_json_object(raw_text))
    if not isinstance(obj, dict) or not isinstance(obj.get("summary"), str):
        raise AnalysisSchemaError("summary payload missing string `summary`")
    return {"summary": obj["summary"]}


def _fallback_summary(
    status: str, analysis: Dict[str, Any], clause_flags: List[bool]
) -> str:
    """Deterministic last-resort summary (only used if the summary LLM call fails)."""
    missing = [
        clause["text"]
        for clause, flag in zip(analysis["clauses"], clause_flags)
        if not flag
    ]
    if status == STATUS_EVIDENCE_FOUND:
        return "All policy clauses are supported by grounded evidence in the record."
    if status == STATUS_PARTIAL:
        return "Partial support; missing clause(s): " + "; ".join(missing) + "."
    return "The record does not contain evidence supporting the requirement."


def _candidates_as_json(candidates: List[Dict[str, Any]]) -> str:
    import json

    trimmed = [
        {"index": c["index"], "path": c["path"], "section": c["section"], "text": c["text"]}
        for c in candidates
    ]
    return json.dumps(trimmed, ensure_ascii=False, indent=2)
