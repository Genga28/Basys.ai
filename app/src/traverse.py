"""Nested-JSON traversal utilities.

This module is deliberately schema-agnostic. It walks arbitrary nested objects and
arrays, emitting every scalar leaf together with a JSONPath-style pointer to it. The
published schema (diagnoses/clinicalNotes/labs/...) is *not* assumed — unknown keys
and extra nesting (e.g. ``clinicalNotes[].sections[]``, ``devices[]``) are handled
uniformly, which is required for robustness on the unseen evaluation records.

Nothing here makes clinical judgements; it only collects candidate text fields and
resolves paths. All semantic work is done by the LLM (see ``extract.py``).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Tuple

# bool is a subclass of int, so (str, int, float) also matches booleans. That is
# intentional: str(True) -> "True" is a perfectly valid (if rare) leaf value.
Scalar = (str, int, float)


def _child_path(parent: str, key: Any) -> str:
    """Build the JSONPath-style pointer for a child element.

    Dict keys use dot notation (``a.b``); list indices use bracket notation
    (``a[0]``). The root is the empty string.
    """
    if isinstance(key, int):
        return f"{parent}[{key}]"
    return f"{key}" if parent == "" else f"{parent}.{key}"


def iter_scalar_fields(node: Any, path: str = "") -> Iterator[Tuple[str, Any]]:
    """Yield ``(json_path, value)`` for every scalar leaf in a nested structure.

    Objects and arrays are traversed recursively to arbitrary depth. ``None`` and
    empty containers yield nothing.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            yield from iter_scalar_fields(value, _child_path(path, key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from iter_scalar_fields(value, _child_path(path, index))
    elif isinstance(node, Scalar):
        yield path, node
    # Anything else (None, or an unexpected type) is skipped silently.


def _section_of(path: str) -> str:
    """Return the top-level section name a path lives under.

    ``clinicalNotes[0].sections[1].text`` -> ``clinicalNotes``
    ``demographics.name``                 -> ``demographics``
    ``patientId``                         -> ``patientId``
    """
    first = path.split(".", 1)[0]
    return first.split("[", 1)[0]


def collect_candidates(
    record: Any,
    *,
    min_length: int = 1,
    max_candidates: int = 200,
    max_text_length: int = 4000,
) -> List[Dict[str, Any]]:
    """Collect candidate text fields the LLM may cite as evidence.

    Each candidate is ``{index, path, section, text}``. ``index`` is a stable
    handle the LLM uses to reference a field without having to re-type its path
    (which improves grounding reliability). Values are stringified so numeric
    leaves (e.g. a lab value) remain citable.

    Bounds (``max_candidates`` / ``max_text_length``) keep prompt size and cost
    predictable on large records; see the README "known limitations" note.
    """
    candidates: List[Dict[str, Any]] = []
    for path, value in iter_scalar_fields(record):
        text = value if isinstance(value, str) else str(value)
        if len(text.strip()) < min_length:
            continue
        if len(text) > max_text_length:
            text = text[:max_text_length]
        candidates.append(
            {
                "index": len(candidates),
                "path": path,
                "section": _section_of(path),
                "text": text,
            }
        )
        if len(candidates) >= max_candidates:
            break
    return candidates


# Matches either a dotted key segment or a ``[<int>]`` index segment.
_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def resolve_path(record: Any, path: str) -> Any:
    """Resolve a JSONPath-style pointer to its value in ``record``.

    Supports the subset produced by :func:`collect_candidates`:
    ``a.b[0].c``. The empty path returns the record itself. Raises
    ``KeyError`` / ``IndexError`` / ``TypeError`` for pointers that do not exist,
    which callers treat as a grounding failure rather than crashing.
    """
    node = record
    for match in _PATH_TOKEN.finditer(path):
        key, index = match.group(1), match.group(2)
        if index is not None:
            node = node[int(index)]
        else:
            node = node[key]
    return node
