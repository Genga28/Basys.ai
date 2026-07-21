"""End-to-end pipeline tests using the FakeLLM (mocked LLM responses).

These exercise grounding enforcement, coverage status, ranking, and the
one-shot JSON repair retry, all without any network calls.
"""

import json

import pytest

from src.extract import extract_evidence
from src.schema import AnalysisSchemaError
from src.traverse import collect_candidates

from conftest import FakeLLM


def _index_of(record, path):
    """Look up the stable candidate index for a given JSON path."""
    for candidate in collect_candidates(record):
        if candidate["path"] == path:
            return candidate["index"]
    raise AssertionError(f"path not found in candidates: {path}")


def _analysis(clauses, evidence, summary):
    return json.dumps({"clauses": clauses, "evidence": evidence, "summary": summary})


def test_both_clauses_supported_yields_evidence_found(record_01, requirement):
    diag_idx = _index_of(record_01, "diagnoses[0].description")
    freq_idx = _index_of(record_01, "clinicalNotes[0].text")
    analysis = _analysis(
        clauses=[
            {"index": 0, "text": "diabetes diagnosis", "supported": True},
            {"index": 1, "text": "glucose testing frequency", "supported": True},
        ],
        evidence=[
            {"candidateIndex": diag_idx, "clauseIndex": 0, "snippet": "Type 2 diabetes mellitus",
             "reason": "Confirms diabetes.", "score": 0.95},
            {"candidateIndex": freq_idx, "clauseIndex": 1, "snippet": "checks blood glucose 4 times daily",
             "reason": "Documents testing frequency.", "score": 0.9},
        ],
        summary="Record supports diabetes diagnosis and documents glucose testing frequency.",
    )
    llm = FakeLLM(analysis)

    result = extract_evidence(record_01, requirement, llm)

    assert result["status"] == "evidence_found"
    assert llm.calls == 1  # no repair, no summary-regen needed
    assert result["meta"]["mode"] == "hybrid"
    assert result["meta"]["llmModel"] == "fake-model"
    assert len(result["evidence"]) == 2
    # Sorted by score descending.
    assert result["evidence"][0]["score"] >= result["evidence"][1]["score"]
    for item in result["evidence"]:
        assert item["snippet"]  # non-empty
        assert 0.0 <= item["score"] <= 1.0


def test_one_clause_supported_yields_partial(record_04, requirement):
    diag_idx = _index_of(record_04, "diagnoses[0].description")
    analysis = _analysis(
        clauses=[
            {"index": 0, "text": "diabetes diagnosis", "supported": True},
            {"index": 1, "text": "glucose testing frequency", "supported": False},
        ],
        evidence=[
            {"candidateIndex": diag_idx, "clauseIndex": 0,
             "snippet": "Type 2 diabetes mellitus with hyperglycemia",
             "reason": "Confirms diabetes.", "score": 0.93},
        ],
        summary="Partial: diabetes diagnosis is documented but glucose testing frequency is missing.",
    )
    llm = FakeLLM(analysis)

    result = extract_evidence(record_04, requirement, llm)

    assert result["status"] == "partial"
    assert "glucose testing frequency" in result["summary"].lower()
    assert len(result["evidence"]) == 1


def test_neither_clause_supported_yields_not_found(record_02, requirement):
    analysis = _analysis(
        clauses=[
            {"index": 0, "text": "diabetes diagnosis", "supported": False},
            {"index": 1, "text": "glucose testing frequency", "supported": False},
        ],
        evidence=[],
        summary="No diabetes diagnosis or glucose testing frequency documented.",
    )
    llm = FakeLLM(analysis)

    result = extract_evidence(record_02, requirement, llm)

    assert result["status"] == "not_found"
    assert result["evidence"] == []


def test_hallucinated_snippet_is_dropped_and_downgrades_status(record_01, requirement):
    diag_idx = _index_of(record_01, "diagnoses[0].description")
    freq_idx = _index_of(record_01, "clinicalNotes[0].text")
    analysis = _analysis(
        clauses=[
            {"index": 0, "text": "diabetes diagnosis", "supported": True},
            {"index": 1, "text": "glucose testing frequency", "supported": True},
        ],
        evidence=[
            {"candidateIndex": diag_idx, "clauseIndex": 0, "snippet": "Type 2 diabetes mellitus",
             "reason": "Confirms diabetes.", "score": 0.95},
            # Invented text — not a substring of the note; must be dropped.
            {"candidateIndex": freq_idx, "clauseIndex": 1, "snippet": "checks blood glucose 9 times hourly",
             "reason": "Bogus.", "score": 0.9},
        ],
        summary="Both clauses supported.",
    )
    # Coverage changed by grounding -> a summary-regen call happens (2nd call).
    llm = FakeLLM(analysis, summary_response=json.dumps(
        {"summary": "Partial: glucose testing frequency is missing."}))

    result = extract_evidence(record_01, requirement, llm)

    assert result["status"] == "partial"
    assert llm.calls == 2
    snippets = [e["snippet"] for e in result["evidence"]]
    assert "checks blood glucose 9 times hourly" not in snippets
    assert len(result["evidence"]) == 1


def test_invalid_json_is_repaired_on_second_attempt(record_02, requirement):
    good = _analysis(
        clauses=[{"index": 0, "text": "diabetes diagnosis", "supported": False}],
        evidence=[],
        summary="Not supported.",
    )
    llm = FakeLLM(["this is not json at all", good])

    result = extract_evidence(record_02, requirement, llm)

    assert result["status"] == "not_found"
    assert llm.calls == 2  # first (bad) + repair (good)


def test_invalid_json_twice_raises(record_02, requirement):
    llm = FakeLLM(["not json", "still not json"])
    with pytest.raises(AnalysisSchemaError):
        extract_evidence(record_02, requirement, llm)


def test_evidence_is_capped_at_five(record_01, requirement):
    # Build 7 grounded evidence items; output must be truncated to 5.
    text_idx = _index_of(record_01, "clinicalNotes[0].text")
    source = record_01["clinicalNotes"][0]["text"]
    words = source.split()
    evidence = []
    for i in range(7):
        snippet = " ".join(words[: i + 2])  # distinct verbatim substrings
        evidence.append(
            {"candidateIndex": text_idx, "clauseIndex": 1, "snippet": snippet,
             "reason": f"r{i}", "score": 0.5 + i * 0.05}
        )
    analysis = _analysis(
        clauses=[
            {"index": 0, "text": "diabetes diagnosis", "supported": False},
            {"index": 1, "text": "glucose testing frequency", "supported": True},
        ],
        evidence=evidence,
        summary="Glucose testing frequency documented; diabetes diagnosis missing.",
    )
    llm = FakeLLM(analysis)

    result = extract_evidence(record_01, requirement, llm)
    assert len(result["evidence"]) == 5
