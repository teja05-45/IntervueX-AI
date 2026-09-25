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
        store._collection = client_mem.get_or_create_collection(f"iso_q_{suffix}")
        store._answer_collection = client_mem.get_or_create_collection(f"iso_a_{suffix}")
        store._embedder = embedder
        return store

    monkeypatch.setattr(api_module, "InterviewVectorStore", make_store)

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def _start_session(client, marker: str) -> str:
    response = client.post(
        "/interview/start",
        json={"roles": [{"name": "Backend Engineer", "confidence": 0.9, "rationale": marker}]},
    )
    assert response.status_code == 200
    return response.json()["session_id"]


def test_export_contains_only_own_session_data(client):
    sid_a = _start_session(client, "session-A")
    sid_b = _start_session(client, "session-B")

    export_a = client.get(f"/interview/{sid_a}/export").json()
    export_b = client.get(f"/interview/{sid_b}/export").json()

    rationale_a = export_a["roles"]["Backend Engineer"]["rationale"]
    rationale_b = export_b["roles"]["Backend Engineer"]["rationale"]
    # Each export reflects only its own session's metadata.
    assert rationale_a == "session-A"
    assert rationale_b == "session-B"
    # Questions appear only after they have been served to that session.
    assert client.get(f"/interview/{sid_a}/question").json()["id"] == "warmup_1"
    export_a = client.get(f"/interview/{sid_a}/export").json()
    assert export_a["questions"]["Backend Engineer"][0]["id"] == "warmup_1"
    assert client.get(f"/interview/{sid_b}/question").json()["id"] == "warmup_1"


def test_answers_do_not_leak_between_sessions(client):
    sid_a = _start_session(client, "A")
    sid_b = _start_session(client, "B")

    question_a = client.get(f"/interview/{sid_a}/question").json()
    submitted = client.post(
        f"/interview/{sid_a}/answer",
        json={"question_id": question_a["id"], "answer_text": "unique answer for A " + "a" * 20},
    )
    assert submitted.status_code == 200

    # Session B's warmup must still be unanswered.
    client.get(f"/interview/{sid_b}/question")
    export_b = client.get(f"/interview/{sid_b}/export").json()
    warmup_b = export_b["questions"]["Backend Engineer"][0]
    assert warmup_b["answer_text"] is None


def test_warmup_is_first_and_needs_no_llm(client, stub_llm):
    sid = _start_session(client, "warmup-check")
    calls_before = len(stub_llm.calls)
    question = client.get(f"/interview/{sid}/question").json()
    assert question["id"] == "warmup_1"
    response = client.post(
        f"/interview/{sid}/answer",
        json={"question_id": question["id"], "answer_text": "self introduction " + "w" * 20},
    )
    assert response.status_code == 200
    assert len(stub_llm.calls) == calls_before  # no evaluation call for warmup
