from __future__ import annotations

from coding_round.question_bank import _extract_question_titles, _normalize_spaces


def test_extract_titles_standard_format():
    text = "Question 1 — Two Sum\nAnswer: hash map\nQuestion 2 - Reverse String\n"
    titles = _extract_question_titles(text)
    assert titles == ["Two Sum", "Reverse String"]


def test_extract_titles_case_insensitive():
    text = "question 3 — Valid Parentheses\n"
    assert _extract_question_titles(text) == ["Valid Parentheses"]


def test_extract_titles_ignores_non_question_lines():
    text = "Instructions: do your best\nTotal time: 60 minutes\n"
    assert _extract_question_titles(text) == []


def test_extract_titles_dedupes_none():
    text = "Question 1 — A\nQuestion 2 — B\n"
    assert len(_extract_question_titles(text)) == 2


def test_normalize_spaces_collapses_whitespace():
    assert _normalize_spaces("  hello   world \n\t again ") == "hello world again"
