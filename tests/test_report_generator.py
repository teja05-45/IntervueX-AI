from __future__ import annotations

import pytest

from evaluation_engine import RoleEvaluationResult
from report_generator import generate_report


def _role_result(name: str, scores: list[int]) -> RoleEvaluationResult:
    return RoleEvaluationResult(
        role_name=name,
        per_question_scores=scores,
        total_score=float(sum(scores)),
        max_possible=len(scores) * 100,
        normalized_score=(sum(scores) / (len(scores) * 100) * 100) if scores else 0.0,
        strengths=["s"],
        weaknesses=["w"],
    )


def test_report_includes_scored_roles_with_meta():
    state = {
        "roles": {"Backend Engineer": {"confidence": 0.9, "rationale": "fit"}},
        "questions": {
            "Backend Engineer": [
                {"answer_text": "a", "score": 80},
                {"answer_text": "b", "score": 60},
            ]
        },
    }
    report = generate_report(state, [_role_result("Backend Engineer", [80, 60])], final_summary="ok")
    assert report["total_raw_score"] == 140
    assert report["max_possible"] == 200
    assert report["final_summary"] == "ok"
    assert report["roles"][0]["role_rationale"] == "fit"


def test_report_includes_unscored_roles():
    state = {
        "roles": {},
        "questions": {
            "Backend Engineer": [{"answer_text": "a", "score": 80}],
            "coding_round": [{"answer_text": "code", "score": None}],
        },
    }
    report = generate_report(state, [_role_result("Backend Engineer", [80])])
    role_names = [r["role_name"] for r in report["roles"]]
    assert "coding_round" in role_names
    coding = next(r for r in report["roles"] if r["role_name"] == "coding_round")
    assert coding["total_raw_score"] == 0
    assert coding["max_possible"] == 0
    # Totals must not double count: only scored roles contribute.
    assert report["total_raw_score"] == 80
    assert report["max_possible"] == 100


def test_report_counts_answered_questions():
    state = {
        "roles": {},
        "questions": {
            "Backend Engineer": [
                {"answer_text": "a", "score": 80},
                {"answer_text": None, "score": None},
            ]
        },
    }
    report = generate_report(state, [])
    assert report["roles"][0]["answered_questions"] == 1
    assert report["roles"][0]["total_questions"] == 2


def test_report_total_questions_counts_all():
    state = {
        "roles": {},
        "questions": {
            "A": [{}, {}, {}],
            "B": [{}],
        },
    }
    report = generate_report(state, [])
    assert report["total_questions"] == 4


def test_report_empty_state_is_safe():
    report = generate_report({"roles": {}, "questions": {}}, [])
    assert report["roles"] == []
    assert report["total_questions"] == 0
    assert "total_raw_score" not in report
