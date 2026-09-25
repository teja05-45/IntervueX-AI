from __future__ import annotations

from typing import Dict, List, Any

from evaluation_engine import RoleEvaluationResult


def generate_report(
    interview_state: Dict[str, Any],
    role_results: List[RoleEvaluationResult],
    final_summary: str = "",
) -> Dict[str, Any]:
    """
    Build the final role-wise report payload.

    Roles without any scores (warmup, coding round) are still listed with a
    zeroed total so consumers see every part of the interview was accounted for.
    """
    report_roles: List[Dict[str, Any]] = []
    roles_meta = interview_state.get("roles", {})
    scored = {r.role_name: r for r in role_results}

    # Every role that has questions appears in the report, in session order.
    for role_name, questions in interview_state.get("questions", {}).items():
        result = scored.get(role_name)
        meta = roles_meta.get(role_name, {})
        if result is not None:
            total = result.total_score
            max_possible = result.max_possible
        else:
            total = 0.0
            max_possible = 0
        report_roles.append(
            {
                "role_name": role_name,
                "confidence": meta.get("confidence", None),
                "role_rationale": meta.get("rationale", ""),
                "total_raw_score": total,
                "max_possible": max_possible,
                "answered_questions": sum(
                    1 for q in questions if q.get("answer_text") is not None
                ),
                "total_questions": len(questions),
            }
        )

    overall_summary: Dict[str, Any] = {
        "roles": report_roles,
        "total_questions": sum(len(v) for v in interview_state.get("questions", {}).values()),
        "final_summary": final_summary,
    }
    if report_roles:
        overall_summary["total_raw_score"] = sum(r["total_raw_score"] for r in report_roles)
        overall_summary["max_possible"] = sum(r["max_possible"] for r in report_roles)
    return overall_summary
