from __future__ import annotations

import pytest

from tests.helpers import make_question, make_role


def test_warmup_record_has_expected_fields(seeded_store):
    from interview_engine import InterviewSession

    session = InterviewSession(roles=[make_role()], store=seeded_store)
    warmup = session._warmup_record
    assert warmup.id == "warmup_1"
    assert warmup.difficulty == "easy"
    assert warmup.expected_concepts


def test_fallback_coding_record_exists(seeded_store):
    from interview_engine import InterviewSession

    session = InterviewSession(roles=[make_role()], store=seeded_store)
    fallback = session._fallback_coding_round_record
    assert fallback.id == "coding_round_1"
    assert fallback.role == "coding_round"


def test_coding_role_is_registered_in_question_map(seeded_store):
    from interview_engine import InterviewSession

    session = InterviewSession(roles=[make_role()], store=seeded_store)
    assert "coding_round" in session.questions_by_role


def test_to_serializable_handles_unanswered_questions(seeded_store):
    from interview_engine import InterviewSession

    session = InterviewSession(roles=[make_role()], store=seeded_store)
    session.get_next_question()
    data = session.to_serializable()
    entry = data["questions"]["Backend Engineer"][0]
    assert entry["score"] is None
    assert entry["answer_text"] is None
    assert entry["ideal_answer"]


def test_record_then_serialize_roundtrip_values(seeded_store):
    from interview_engine import InterviewSession

    session = InterviewSession(roles=[make_role()], store=seeded_store)
    q = session.get_next_question()
    session.record_answer_evaluation(
        question_id=q.id,
        answer_text="answer text",
        score=42,
        reasoning="because",
        strengths=["s1", "s2"],
        weaknesses=["w1"],
    )
    entry = session.to_serializable()["questions"]["Backend Engineer"][0]
    assert entry["score"] == 42
    assert entry["reasoning"] == "because"
    assert entry["strengths"] == ["s1", "s2"]
    assert entry["weaknesses"] == ["w1"]
