"""Tests for nested-JSON traversal and path resolution."""

import pytest

from src.traverse import collect_candidates, iter_scalar_fields, resolve_path


def test_iter_scalar_fields_walks_arrays_and_objects():
    node = {"a": {"b": [{"c": "x"}, {"c": "y"}]}, "n": 3}
    pairs = dict(iter_scalar_fields(node))
    assert pairs["a.b[0].c"] == "x"
    assert pairs["a.b[1].c"] == "y"
    assert pairs["n"] == 3


def test_collect_candidates_reaches_deeply_nested_note_section(record_01):
    candidates = collect_candidates(record_01)
    paths = {c["path"] for c in candidates}
    # Deep nested note section must be discovered (not assumed flat).
    assert "clinicalNotes[0].sections[0].text" in paths
    # Extra/unknown schema field (devices[]) is traversed too.
    assert "devices[0].model" in paths


def test_collect_candidates_sets_top_level_section(record_01):
    by_path = {c["path"]: c for c in collect_candidates(record_01)}
    assert by_path["diagnoses[0].description"]["section"] == "diagnoses"
    assert by_path["clinicalNotes[0].sections[0].text"]["section"] == "clinicalNotes"
    assert by_path["demographics.name"]["section"] == "demographics"


def test_candidate_indexes_are_unique_and_sequential(record_01):
    candidates = collect_candidates(record_01)
    assert [c["index"] for c in candidates] == list(range(len(candidates)))


def test_missing_sections_do_not_crash():
    # A record lacking most published sections must still traverse cleanly.
    sparse = {"patientId": "X", "diagnoses": []}
    candidates = collect_candidates(sparse)
    assert any(c["path"] == "patientId" for c in candidates)


def test_resolve_path_round_trips_deep_pointer(record_01):
    value = resolve_path(record_01, "clinicalNotes[0].sections[0].text")
    assert value == "Diabetes management stable on current regimen."


def test_resolve_path_raises_on_missing_pointer(record_01):
    with pytest.raises((KeyError, IndexError, TypeError)):
        resolve_path(record_01, "clinicalNotes[99].text")


def test_unknown_keys_are_preserved():
    weird = {"totally": {"unforeseen": ["deep", {"leaf": "value"}]}}
    pairs = dict(iter_scalar_fields(weird))
    assert pairs["totally.unforeseen[0]"] == "deep"
    assert pairs["totally.unforeseen[1].leaf"] == "value"
