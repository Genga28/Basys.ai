"""Code-enforced grounding.

The LLM may *select* paths and *write* reasons, but every ``snippet`` we return
must be a verbatim substring of the actual value at its ``path`` in the input
record. This module is the last line of defence against hallucinated chart text:
:func:`ground_snippet` re-resolves the path and confirms the substring in code,
independent of anything the model claimed.

A light "repair" step tolerates the common, harmless case where the model copies
text but normalises whitespace or letter-case. When repair succeeds we return the
*real* substring lifted from the source, so the emitted snippet is still verbatim.
Anything that cannot be located verbatim is dropped.
"""

from __future__ import annotations

import re
from typing import Any, Optional, Tuple

from .traverse import resolve_path


def _source_text(record: Any, path: str) -> Optional[str]:
    """Return the string form of the value at ``path``, or ``None`` if unresolvable."""
    try:
        value = resolve_path(record, path)
    except (KeyError, IndexError, TypeError):
        return None
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def _find_verbatim(source: str, snippet: str) -> Optional[str]:
    """Locate ``snippet`` in ``source`` tolerating whitespace/case differences.

    Returns the exact matching substring *from source* (so the result is verbatim),
    or ``None`` if no whitespace/case-insensitive match exists.
    """
    tokens = snippet.split()
    if not tokens:
        return None
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    match = re.search(pattern, source, flags=re.IGNORECASE)
    return source[match.start() : match.end()] if match else None


def ground_snippet(record: Any, path: str, snippet: Any) -> Tuple[bool, Optional[str]]:
    """Validate that ``snippet`` is grounded in the record at ``path``.

    Returns ``(True, verbatim_snippet)`` when grounded (the returned snippet is
    always an exact substring of the source value), or ``(False, None)`` when the
    snippet cannot be found and must be dropped.
    """
    if not isinstance(snippet, str) or snippet == "":
        return False, None

    source = _source_text(record, path)
    if source is None:
        return False, None

    # 1. Strict, verbatim substring — the contract the assignment requires.
    if snippet in source:
        return True, snippet

    # 2. Repair: the model copied the text but reformatted whitespace/case.
    #    Snap back to the true substring so the output stays verbatim.
    repaired = _find_verbatim(source, snippet.strip())
    if repaired is not None:
        return True, repaired

    return False, None


def is_grounded(record: Any, path: str, snippet: Any) -> bool:
    """Convenience boolean wrapper around :func:`ground_snippet`."""
    ok, _ = ground_snippet(record, path, snippet)
    return ok
