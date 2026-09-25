"""Integration test mirroring scripts/smoke_test.py: full flow, no LLM key."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import api as api_module
from api import app


@pytest.fixture
def client(monkeypatch):
    from tests.conftest import FakeEmbedder
    import chromadb
    import uuid

    embedder = FakeEmbedder()
    monkeypatch.setattr("vector_store.store.SentenceTransformer", lambda model: embedder)

    original_store_class = api_module.InterviewVectorStore

    def make_store():
        store = original_store_class.__new__(original_store_class)
        client_mem = chromadb.Client()
        suffix = uuid.uuid4().hex[:8]
        store._client = client_mem
        store._collection = client_mem.get_or_create_collection(f"smoke_q_{suffix}")
        store._answer_collection = client_mem.get_or_create_collection(f"smoke_a_{suffix}")
        store._embedder = embedder
        return store

    monkeypatch.setattr(api_module, "InterviewVectorStore", make_store)

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_smoke_flow_with_text_roles(client):
    response = client.post(
        "/interview/start",
        json={"roles": [{"name": "Backend Engineer", "confidence": 0.9, "rationale": "smoke"}]},
    )
    assert response.status_code == 200
    session_id = response.json()["session_id"]
    assert response.json()["total_questions"] == 11

    answered = 0
    while True:
        question = client.get(f"/interview/{session_id}/question").json()
        if not question:
            break
        if question["role"] == "coding_round":
            answer = "def first_unique(s):\n    from collections import Counter\n    return next((i for i, c in enumerate(s) if s.count(c) == 1), -1)"
        else:
            answer = "A strong answer covering key concepts, trade-offs, and practical considerations."
        submitted = client.post(
            f"/interview/{session_id}/answer",
            json={"question_id": question["id"], "answer_text": answer},
        )
        assert submitted.status_code == 200
        answered += 1

    assert answered == 11

    report = client.get(f"/interview/{session_id}/report").json()
    assert report["total_questions"] == 11
    assert report["total_raw_score"] > 0
    assert any(r["role_name"] == "coding_round" for r in report["roles"])

    export = client.get(f"/interview/{session_id}/export")
    assert export.status_code == 200
    assert "attachment" in export.headers.get("content-disposition", "")

    assert client.delete(f"/interview/{session_id}").json() == {"status": "deleted"}
    assert client.get(f"/interview/{session_id}/question").status_code == 404
