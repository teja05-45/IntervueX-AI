"""End-to-end smoke test against a running backend.

Usage:
    python scripts/smoke_test.py [base_url]

The script exercises the core API flow without audio (which needs a real
recording) and requires a configured LLM provider for full evaluation.
"""
from __future__ import annotations

import json
import sys
import urllib.request


def request(base: str, path: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{base}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req) as resp:
        payload = resp.read()
    return json.loads(payload) if payload else None


def main() -> int:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")

    health = request(base, "/health")
    assert health == {"status": "ok"}, health
    print("health: OK")

    session = request(
        base,
        "/interview/start",
        method="POST",
        body={"resume_text": "Backend engineer with Python, Django, PostgreSQL, and AWS experience. " * 3},
    )
    session_id = session["session_id"]
    print(f"session started: {session_id[:8]}... roles={[r['name'] for r in session['roles']]}")

    answered = 0
    while True:
        question = request(base, f"/interview/{session_id}/question")
        if not question:
            break
        print(f"  Q{answered + 1}: [{question['role']}] {question['question'][:70]}...")
        if question["role"] == "coding_round":
            answer = "def first_unique(s):\n    from collections import Counter\n    c = Counter(s)\n    for i, ch in enumerate(s):\n        if c[ch] == 1:\n            return i\n    return -1"
        else:
            answer = (
                "A strong answer covering the key concepts, trade-offs, "
                "and practical considerations for this question."
            )
        request(
            base,
            f"/interview/{session_id}/answer",
            method="POST",
            body={"question_id": question["id"], "answer_text": answer},
        )
        answered += 1

    report = request(base, f"/interview/{session_id}/report")
    print(f"report: total_questions={report['total_questions']} total_raw_score={report.get('total_raw_score')}")
    for role in report["roles"]:
        print(f"  {role['role_name']}: {role['total_raw_score']}/{role['max_possible']}")

    export = request(base, f"/interview/{session_id}/export")
    assert "questions" in export
    print(f"export: OK ({sum(len(v) for v in export['questions'].values())} questions logged)")

    request(base, f"/interview/{session_id}", method="DELETE")
    print("cleanup: OK")
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
