"""Ranking and shaping of the final evidence list.

Ranking logic (documented in the README):
  1. **Primary key — LLM semantic score.** Each grounded snippet carries a score
     in [0.0, 1.0] the model assigned for how strongly it supports its clause.
     Evidence is sorted by this score, descending.
  2. **Tie-break — section priority.** Structured clinical fields are generally
     stronger provenance than free text, so ties fall back to a section ranking
     (diagnoses > clinicalNotes > labs > medications > everything else).
  3. **Tie-break — path.** A final lexicographic tie-break on the JSON path keeps
     the ordering deterministic (important for reproducible output and tests).

We also clamp scores into range, de-duplicate identical (path, snippet) pairs, and
cap the list at ``limit`` (the schema allows 0-5 items).
"""

from __future__ import annotations

from typing import Any, Dict, List

_SECTION_PRIORITY = {
    "diagnoses": 4,
    "clinicalNotes": 3,
    "labs": 2,
    "medications": 1,
}


def _clamp(score: float) -> float:
    return max(0.0, min(1.0, score))


def finalize_evidence(items: List[Dict[str, Any]], *, limit: int = 5) -> List[Dict[str, Any]]:
    """Clamp, de-duplicate, sort, and truncate grounded evidence for output.

    Input items are dicts with ``path``, ``section``, ``snippet``, ``reason`` and
    ``score``. The returned items contain exactly the output-schema fields.
    """
    seen = set()
    cleaned: List[Dict[str, Any]] = []
    for item in items:
        key = (item["path"], item["snippet"])
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(
            {
                "path": item["path"],
                "section": item["section"],
                "snippet": item["snippet"],
                "reason": item.get("reason", ""),
                "score": round(_clamp(float(item.get("score", 0.0))), 4),
            }
        )

    cleaned.sort(
        key=lambda it: (
            -it["score"],
            -_SECTION_PRIORITY.get(it["section"], 0),
            it["path"],
        )
    )
    return cleaned[:limit]
