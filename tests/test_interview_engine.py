from __future__ import annotations

import pytest

from tests.helpers import make_question, make_role


@pytest.fixture
def session(seeded_store):
    from interview_engine import InterviewSession

    return InterviewSession(roles=[make_role()], store=seeded_store)


def test_session_requires_roles(seeded_store):
    from interview_engine import InterviewSession

    with pytest.raises(ValueError, match="role"):
        InterviewSession(roles=[], store=seeded_store)


def test_first_question_is_warmup(session):
    q = session.get_next_question()
    assert q.id == "warmup_1"


def test_single_role_quota_is_ten(session):
    assert session.questions_per_role == {"Backend Engineer": 10}


def test_two_roles_split_quota_five_each(seeded_store):
    from interview_engine import InterviewSession

    session = InterviewSession(
        roles=[make_role("Backend Engineer"), make_role("Data Scientist")],
        store=seeded_store,
    )
    assert session.questions_per_role == {"Backend Engineer": 5, "Data Scientist": 5}


def test_more_than_two_roles_capped_at_two(seeded_store):
    from interview_engine import InterviewSession

    roles = [
        make_role("Backend Engineer", 0.9),
        make_role("Data Scientist", 0.8),
        make_role("ML Engineer", 0.7),
    ]
    session = InterviewSession(roles=roles, store=seeded_store)
    assert len(session.roles) == 2
    assert [r.name for r in session.roles] == ["Backend Engineer", "Data Scientist"]


def test_full_flow_serves_warmup_technical_then_coding(seeded_store):
    from interview_engine import InterviewSession

    session = InterviewSession(roles=[make_role()], store=seeded_store)
    ids = []
    while True:
        q = session.get_next_question()
        if q is None:
            break
        ids.append(q.id)
        session.record_answer_evaluation(q.id, "answer", 50, "ok", [], [])
    assert ids[0] == "warmup_1"
    assert ids[-1].startswith("coding_")
    # The seeded pool has only 3 Backend Engineer questions, so the quota
    # shrinks gracefully instead of the interview getting stuck.
    assert len(ids) == 5  # warmup + 3 technical + 1 coding


def test_no_duplicate_questions_served(seeded_store):
    from interview_engine import InterviewSession

    session = InterviewSession(roles=[make_role()], store=seeded_store)
    ids = []
    while True:
        q = session.get_next_question()
        if q is None:
            break
        assert q.id not in ids
        ids.append(q.id)


def test_has_more_questions_false_after_completion(session):
    while True:
        q = session.get_next_question()
        if q is None:
            break
        session.record_answer_evaluation(q.id, "answer", 50, "ok", [], [])
    assert session.has_more_questions() is False
    assert session.get_next_question() is None


def test_full_flow_serves_full_quota_when_pool_allows(seeded_store, monkeypatch):
    from interview_engine import InterviewSession
    from tests.helpers import make_question as mq

    # Quota 10 = warmup + 9 technical; the warmup counts toward the quota.
    for i in range(4, 10):
        seeded_store.add_questions([mq(f"be_{i}")])
    session = InterviewSession(roles=[make_role()], store=seeded_store)
    ids = []
    while True:
        q = session.get_next_question()
        if q is None:
            break
        ids.append(q.id)
    # Quota 10 includes the warmup: warmup + 9 technical + 1 coding.
    assert len(ids) == 11


def test_record_answer_evaluation_returns_false_for_unknown(session):
    assert session.record_answer_evaluation("missing", "text", 1, "r", [], []) is False


def test_record_answer_evaluation_updates_item(session):
    q = session.get_next_question()
    updated = session.record_answer_evaluation(q.id, "my answer", 75, "good", ["s"], ["w"])
    assert updated is True
    stored = session.questions_by_role[session.role_order[0]][0]
    assert stored.answer_text == "my answer"
    assert stored.score == 75
    assert stored.strengths == ["s"]


def test_to_serializable_roundtrip(session):
    q = session.get_next_question()
    session.record_answer_evaluation(q.id, "answer", 80, "r", ["s"], [])
    data = session.to_serializable()
    assert "roles" in data and "questions" in data
    role_questions = data["questions"][session.role_order[0]]
    assert role_questions[0]["id"] == "warmup_1"
    assert role_questions[0]["score"] == 80


def test_coding_round_fallback_when_no_bank(seeded_store, monkeypatch):
    from interview_engine import InterviewSession
    import interview_engine.engine as engine_module

    monkeypatch.setattr(
        engine_module,
        "load_coding_round_questions",
        lambda: [],
    )
    session = InterviewSession(roles=[make_role()], store=seeded_store)
    ids = []
    while True:
        q = session.get_next_question()
        if q is None:
            break
        ids.append(q.id)
    assert ids[-1] == "coding_round_1"
