from __future__ import annotations

from vector_store.init_vector_store import (
    _build_question_record,
    _extract_questions_from_text,
    _format_role_name,
    _normalize_spaces,
)


def test_extract_numbered_questions():
    text = "\n".join(
        [
            "1. What is a REST API and how does it work?",
            "Some answer text that should stop extraction.",
            "2) Explain database indexing trade-offs in detail",
        ]
    )
    questions = _extract_questions_from_text(text)
    assert len(questions) == 2
    assert questions[0].startswith("What is a REST API")
    assert "indexing" in questions[1]


def test_extract_questions_stops_at_answer_sections():
    text = "\n".join(
        [
            "1. What is a message queue used for?",
            "Answer: it decouples producers",
            "2. What is a circuit breaker pattern?",
        ]
    )
    questions = _extract_questions_from_text(text)
    assert len(questions) == 2
    assert "decouples" not in questions[0]


def test_extract_questions_wrapped_lines_are_joined():
    text = "\n".join(
        [
            "1. Explain horizontal versus vertical scaling",
            "and when each approach is preferable",
        ]
    )
    questions = _extract_questions_from_text(text)
    assert len(questions) == 1
    assert "preferable" in questions[0]


def test_extract_questions_fallback_to_question_marks():
    text = "What is a load balancer and why is it useful for reliability? Some prose. What is caching?"
    questions = _extract_questions_from_text(text)
    assert any("load balancer" in q for q in questions)


def test_extract_questions_dedupes():
    text = "\n".join(
        [
            "1. What is idempotency in API design?",
            "2. What is idempotency in API design?",
        ]
    )
    questions = _extract_questions_from_text(text)
    assert len(questions) == 1


def test_format_role_name_from_folder():
    assert _format_role_name("backend_engineer") == "Backend Engineer"


def test_format_role_name_preserves_abbreviations():
    assert _format_role_name("ml_engineer") == "ML Engineer"
    assert _format_role_name("sde-2") == "SDE 2"


def test_format_role_name_empty_fallback():
    assert _format_role_name("___") == "General Technical Candidate"


def test_build_question_record_is_deterministic():
    record_a = _build_question_record("Backend Engineer", "path.pdf", 1, "What is ACID?")
    record_b = _build_question_record("Backend Engineer", "path.pdf", 1, "What is ACID?")
    assert record_a.id == record_b.id
    assert record_a.role == "Backend Engineer"
    assert record_a.difficulty == "medium"


def test_normalize_spaces():
    assert _normalize_spaces("a   b\t c") == "a b c"
