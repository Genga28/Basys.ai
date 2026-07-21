"""Tests for code-enforced grounding of snippets."""

from src.grounding import ground_snippet, is_grounded


def test_exact_substring_is_grounded(record_01):
    ok, snippet = ground_snippet(
        record_01, "diagnoses[0].description", "Type 2 diabetes mellitus"
    )
    assert ok is True
    assert snippet == "Type 2 diabetes mellitus"


def test_full_value_is_grounded(record_01):
    ok, snippet = ground_snippet(
        record_01,
        "clinicalNotes[0].text",
        "Patient checks blood glucose 4 times daily. Reports good adherence to monitoring plan.",
    )
    assert ok is True


def test_case_and_whitespace_differences_are_repaired_to_verbatim(record_01):
    # Model reformatted case/spacing; repair must snap back to the real substring.
    ok, snippet = ground_snippet(
        record_01, "diagnoses[0].description", "type 2   DIABETES mellitus"
    )
    assert ok is True
    # Returned snippet is the verbatim source substring, not the model's version.
    assert snippet == "Type 2 diabetes mellitus"


def test_invented_text_is_rejected(record_01):
    ok, snippet = ground_snippet(
        record_01, "clinicalNotes[0].text", "checks blood glucose 9 times hourly"
    )
    assert ok is False
    assert snippet is None


def test_numeric_value_is_stringified_for_grounding():
    record = {"labs": [{"value": 142}]}
    ok, snippet = ground_snippet(record, "labs[0].value", "142")
    assert ok is True
    assert snippet == "142"


def test_bad_path_is_not_grounded(record_01):
    assert is_grounded(record_01, "does.not[0].exist", "anything") is False


def test_empty_snippet_is_not_grounded(record_01):
    assert is_grounded(record_01, "diagnoses[0].description", "") is False
