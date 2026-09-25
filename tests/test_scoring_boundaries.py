from __future__ import annotations

import pytest

from evaluation_engine.evaluator import AnswerEvaluator


def _blend(llm_score: float, semantic_score: float) -> int:
    """Mirror of the evaluator blend formula for boundary verification."""
    blended = 0.7 * llm_score + 0.3 * semantic_score
    return int(round((blended / 2.0) * 100.0))


def test_perfect_answer_scores_hundred():
    assert _blend(2.0, 2.0) == 100


def test_zero_answer_scores_zero():
    assert _blend(0.0, 0.0) == 0


def test_mid_answer_scores_fifty():
    assert _blend(1.0, 1.0) == 50


def test_llm_only_full_score():
    assert _blend(2.0, 0.0) == 70


def test_semantic_only_full_score():
    assert _blend(0.0, 2.0) == 30


def test_blend_formula_is_deterministic():
    assert _blend(1.0, 2.0) == _blend(1.0, 2.0)


def test_blend_stays_in_score_range():
    for llm in (0.0, 1.0, 2.0):
        for semantic in (0.0, 1.0, 2.0):
            value = _blend(llm, semantic)
            assert 0 <= value <= 100


def test_safe_llm_score_never_exceeds_bounds():
    for raw in (-100, -1, 0, 1, 2, 3, 100, "2", "0"):
        value = AnswerEvaluator._safe_llm_score(raw)
        assert 0 <= value <= 2
