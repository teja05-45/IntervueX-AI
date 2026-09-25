from __future__ import annotations

import pytest

from tests.helpers import make_question


def test_safe_llm_score_clamps_to_valid_range():
    from evaluation_engine.evaluator import AnswerEvaluator

    assert AnswerEvaluator._safe_llm_score(0) == 0
    assert AnswerEvaluator._safe_llm_score(1) == 1
    assert AnswerEvaluator._safe_llm_score(2) == 2
    assert AnswerEvaluator._safe_llm_score(5) == 2
    assert AnswerEvaluator._safe_llm_score(-3) == 0


def test_safe_llm_score_handles_non_numeric():
    from evaluation_engine.evaluator import AnswerEvaluator

    assert AnswerEvaluator._safe_llm_score(None) == 1
    assert AnswerEvaluator._safe_llm_score("abc") == 1
    assert AnswerEvaluator._safe_llm_score("") == 1
    assert AnswerEvaluator._safe_llm_score("1.7") == 1


def test_concept_coverage_counts_matches():
    from evaluation_engine.evaluator import AnswerEvaluator

    concepts = ["ACID", "atomicity", "durability"]
    answer = "A transaction guarantees atomicity and durability."
    coverage = AnswerEvaluator._concept_coverage(concepts, answer)
    assert coverage == pytest.approx(2 / 3)


def test_concept_coverage_empty_concepts_is_zero():
    from evaluation_engine.evaluator import AnswerEvaluator

    assert AnswerEvaluator._concept_coverage([], "any answer") == 0.0


def test_evaluate_answer_blends_llm_and_semantic_scores(seeded_store, stub_llm):
    from evaluation_engine import AnswerEvaluator

    evaluator = AnswerEvaluator(store=seeded_store)
    result = evaluator.evaluate_answer(
        question_id="be_1",
        role_name="Backend Engineer",
        question="What is a transaction?",
        ideal_answer="Ideal answer for be_1",
        expected_concepts=["concept one", "concept two"],
        candidate_answer="An answer mentioning concept one and concept two",
    )
    assert 0 <= result["score"] <= 100
    assert result["llm_score"] == 2
    assert result["concept_coverage"] == 1.0


def test_evaluate_answer_handles_malformed_llm_json(seeded_store, stub_llm):
    from evaluation_engine import AnswerEvaluator

    stub_llm.eval_payload = {"score": "not-a-number"}
    evaluator = AnswerEvaluator(store=seeded_store)
    result = evaluator.evaluate_answer(
        question_id="be_1",
        role_name="Backend Engineer",
        question="q",
        ideal_answer="ideal",
        expected_concepts=["concept one"],
        candidate_answer="concept one",
    )
    # Malformed score falls back to default 1, blended score stays in range.
    assert 0 <= result["score"] <= 100


def test_evaluate_answer_recovers_fenced_llm_json(seeded_store, stub_llm, monkeypatch):
    from evaluation_engine import AnswerEvaluator
    import evaluation_engine.evaluator as evaluator_module

    def fenced(system_prompt, user_prompt, max_tokens=512, **kwargs):
        return '```json\n{"score": 2, "reasoning": "good", "strengths": ["a"], "weaknesses": []}\n```'

    monkeypatch.setattr(evaluator_module.llm_client, "chat", fenced)
    evaluator = AnswerEvaluator(store=seeded_store)
    result = evaluator.evaluate_answer(
        question_id="be_1",
        role_name="Backend Engineer",
        question="q",
        ideal_answer="ideal",
        expected_concepts=["concept one"],
        candidate_answer="concept one explained",
    )
    assert result["llm_score"] == 2
    assert result["reasoning"] == "good"


def test_evaluate_answer_without_store_uses_llm_only(stub_llm):
    from evaluation_engine import AnswerEvaluator

    evaluator = AnswerEvaluator(store=None)
    result = evaluator.evaluate_answer(
        question_id="be_1",
        role_name="Backend Engineer",
        question="q",
        ideal_answer="ideal",
        expected_concepts=["concept one"],
        candidate_answer="concept one",
    )
    assert result["semantic_score"] == pytest.approx(result["llm_score"])
    assert 0 <= result["score"] <= 100


def test_aggregate_role_scores_normalization(seeded_store):
    from evaluation_engine import AnswerEvaluator

    evaluator = AnswerEvaluator(store=seeded_store)
    state = {
        "questions": {
            "Backend Engineer": [
                {"score": 100, "strengths": [], "weaknesses": []},
                {"score": 50, "strengths": [], "weaknesses": []},
            ]
        }
    }
    results = evaluator.aggregate_role_scores(state)
    assert len(results) == 1
    role = results[0]
    assert role.total_score == 150
    assert role.max_possible == 200
    assert role.normalized_score == pytest.approx(75.0)


def test_aggregate_role_scores_skips_roles_without_scores(seeded_store):
    from evaluation_engine import AnswerEvaluator

    evaluator = AnswerEvaluator(store=seeded_store)
    state = {
        "questions": {
            "Backend Engineer": [{"score": None, "strengths": [], "weaknesses": []}],
            "coding_round": [{"score": None, "strengths": [], "weaknesses": []}],
        }
    }
    results = evaluator.aggregate_role_scores(state)
    assert results == []


def test_aggregate_role_scores_handles_empty_state():
    from evaluation_engine import AnswerEvaluator

    evaluator = AnswerEvaluator(store=None)
    assert evaluator.aggregate_role_scores({"questions": {}}) == []


def test_generate_final_summary_returns_llm_text(stub_llm):
    from evaluation_engine import AnswerEvaluator

    evaluator = AnswerEvaluator(store=None)
    summary = evaluator.generate_final_summary({"questions": {}}, [])
    assert summary == "Stub final summary."


def test_generate_final_summary_survives_llm_failure(stub_llm):
    from evaluation_engine import AnswerEvaluator

    stub_llm.error = RuntimeError("provider down")
    evaluator = AnswerEvaluator(store=None)
    summary = evaluator.generate_final_summary({"questions": {}}, [])
    assert summary == "Summary unavailable."
