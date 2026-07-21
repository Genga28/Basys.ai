"""Parsing and validation of the LLM's structured output.

The model is asked for a specific JSON shape (see ``prompts/evidence_prompt.txt``).
Real models occasionally wrap JSON in markdown fences or add stray prose, so
:func:`parse_analysis` is tolerant about *envelope* issues but strict about
*structure* — a structurally invalid payload raises :class:`AnalysisSchemaError`,
which the orchestrator turns into a single repair retry.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List


class AnalysisSchemaError(ValueError):
    """Raised when the LLM output cannot be parsed into the expected analysis shape."""


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _strip_fences(text: str) -> str:
    """Remove a surrounding ```json ... ``` markdown fence if present."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped).strip()
    return stripped


def _extract_json_object(text: str) -> str:
    """Best-effort isolation of the outermost JSON object in ``text``."""
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def parse_analysis(raw_text: str) -> Dict[str, Any]:
    """Parse and validate the LLM analysis payload.

    Returns a normalised dict with keys ``clauses``, ``evidence`` and ``summary``.
    Raises :class:`AnalysisSchemaError` on any structural problem.
    """
    if not raw_text or not raw_text.strip():
        raise AnalysisSchemaError("empty LLM response")

    candidate = _strip_fences(raw_text)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        # Second chance: slice out the outermost {...} and try again.
        try:
            obj = json.loads(_extract_json_object(candidate))
        except json.JSONDecodeError as exc:
            raise AnalysisSchemaError(f"response was not valid JSON: {exc}") from exc

    if not isinstance(obj, dict):
        raise AnalysisSchemaError("top-level JSON value must be an object")

    clauses = _validate_clauses(obj.get("clauses"))
    evidence = _validate_evidence(obj.get("evidence"))
    summary = obj.get("summary", "")
    if not isinstance(summary, str):
        raise AnalysisSchemaError("`summary` must be a string")

    return {"clauses": clauses, "evidence": evidence, "summary": summary.strip()}


def _validate_clauses(clauses: Any) -> List[Dict[str, Any]]:
    if not isinstance(clauses, list) or not clauses:
        raise AnalysisSchemaError("`clauses` must be a non-empty array")
    out: List[Dict[str, Any]] = []
    for i, clause in enumerate(clauses):
        if not isinstance(clause, dict):
            raise AnalysisSchemaError(f"clauses[{i}] must be an object")
        text = clause.get("text")
        if not isinstance(text, str) or not text.strip():
            raise AnalysisSchemaError(f"clauses[{i}].text must be a non-empty string")
        # `supported` guides the model and the summary-consistency check; it is not
        # trusted for status (status is derived from grounded evidence). Optional.
        supported = clause.get("supported", True)
        if not isinstance(supported, bool):
            supported = True
        out.append({"text": text.strip(), "supported": supported})
    return out


def _validate_evidence(evidence: Any) -> List[Dict[str, Any]]:
    # An empty evidence list is legitimate (e.g. a not_found record).
    if evidence is None:
        return []
    if not isinstance(evidence, list):
        raise AnalysisSchemaError("`evidence` must be an array")
    out: List[Dict[str, Any]] = []
    for i, item in enumerate(evidence):
        if not isinstance(item, dict):
            raise AnalysisSchemaError(f"evidence[{i}] must be an object")
        candidate_index = item.get("candidateIndex")
        if not isinstance(candidate_index, int) or isinstance(candidate_index, bool):
            raise AnalysisSchemaError(f"evidence[{i}].candidateIndex must be an integer")
        snippet = item.get("snippet")
        if not isinstance(snippet, str):
            raise AnalysisSchemaError(f"evidence[{i}].snippet must be a string")
        reason = item.get("reason", "")
        if not isinstance(reason, str):
            raise AnalysisSchemaError(f"evidence[{i}].reason must be a string")
        score = item.get("score", 0.0)
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise AnalysisSchemaError(f"evidence[{i}].score must be a number")
        # clauseIndex: which clause this snippet supports (-1 = background context).
        clause_index = item.get("clauseIndex", -1)
        if isinstance(clause_index, bool) or not isinstance(clause_index, int):
            clause_index = -1
        out.append(
            {
                "candidateIndex": candidate_index,
                "clauseIndex": clause_index,
                "snippet": snippet,
                "reason": reason.strip(),
                "score": float(score),
            }
        )
    return out
