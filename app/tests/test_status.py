"""Tests for the multi-clause coverage status logic (pure, no LLM)."""

from src.extract import (
    STATUS_EVIDENCE_FOUND,
    STATUS_NOT_FOUND,
    STATUS_PARTIAL,
    determine_status,
    resolve_clause_support,
)


def test_determine_status_all_supported():
    assert determine_status([True, True]) == STATUS_EVIDENCE_FOUND


def test_determine_status_some_supported():
    assert determine_status([True, False]) == STATUS_PARTIAL


def test_determine_status_none_supported():
    assert determine_status([False, False]) == STATUS_NOT_FOUND


def test_determine_status_no_clauses():
    assert determine_status([]) == STATUS_NOT_FOUND


def test_clause_supported_when_grounded_evidence_tagged_to_it():
    clauses = [{"text": "diabetes"}]
    assert resolve_clause_support(clauses, grounded_clause_indexes={0}) == [True]


def test_clause_unsupported_when_no_grounded_evidence_tagged():
    # A clause with no grounded, clause-tagged evidence is unsupported.
    clauses = [{"text": "diabetes"}]
    assert resolve_clause_support(clauses, grounded_clause_indexes=set()) == [False]


def test_multi_clause_mixed_support_maps_to_partial():
    clauses = [
        {"text": "diabetes"},
        {"text": "glucose testing frequency"},
    ]
    # Only clause 0 has grounded supporting evidence.
    flags = resolve_clause_support(clauses, grounded_clause_indexes={0})
    assert flags == [True, False]
    assert determine_status(flags) == STATUS_PARTIAL
