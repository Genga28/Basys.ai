"""Shared test fixtures and a deterministic LLM double.

The real ``LLMClient`` is never called in tests. :class:`FakeLLM` mimics its
public surface (``complete`` + ``model`` + ``calls``) and returns scripted JSON,
so we can exercise the full pipeline — grounding, coverage, ranking, repair — with
no network and no API key.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Union

import pytest

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


class FakeLLM:
    """Scripted stand-in for LLMClient.

    ``analysis_responses`` are returned in order for analysis-prompt calls (the
    repair retry consumes the next one). Summary-prompt calls (detected by the
    ``OVERALL STATUS:`` marker) return ``summary_response``.
    """

    def __init__(
        self,
        analysis_responses: Union[str, List[str]],
        summary_response: Optional[str] = None,
        model: str = "fake-model",
        max_calls: int = 10,
    ) -> None:
        self._analysis = [analysis_responses] if isinstance(analysis_responses, str) else list(analysis_responses)
        self._summary = summary_response or json.dumps({"summary": "Fake regenerated summary."})
        self.model = model
        self.max_calls = max_calls
        self.calls = 0
        self.seen_prompts: List[str] = []

    def complete(self, system: str, user: str, *, json_mode: bool = True) -> str:
        if self.calls >= self.max_calls:
            raise RuntimeError("FakeLLM call budget exceeded")
        self.calls += 1
        self.seen_prompts.append(user)
        if "OVERALL STATUS:" in user:
            return self._summary
        if self._analysis:
            return self._analysis.pop(0)
        raise RuntimeError("FakeLLM ran out of scripted analysis responses")


def _load(name: str):
    return json.loads((SAMPLES_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture
def requirement() -> str:
    return (SAMPLES_DIR / "policy_requirement.txt").read_text(encoding="utf-8").strip()


@pytest.fixture
def record_01():
    return _load("medical_record_01.json")


@pytest.fixture
def record_02():
    return _load("medical_record_02.json")


@pytest.fixture
def record_03():
    return _load("medical_record_03.json")


@pytest.fixture
def record_04():
    return _load("medical_record_04.json")
