from __future__ import annotations

from role_extractor import DetectedRole
from vector_store import QuestionRecord


def make_question(qid: str, role: str = "Backend Engineer", difficulty: str = "medium") -> QuestionRecord:
    return QuestionRecord(
        id=qid,
        question=f"Question {qid} about {role.lower()}",
        role=role,
        difficulty=difficulty,
        ideal_answer=f"Ideal answer for {qid}",
        expected_concepts=["concept one", "concept two"],
    )


def make_role(name: str = "Backend Engineer", confidence: float = 0.9) -> DetectedRole:
    return DetectedRole(name=name, confidence=confidence, rationale="test role")
