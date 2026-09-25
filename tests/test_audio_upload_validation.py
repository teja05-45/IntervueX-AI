from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import api as api_module
from api import MAX_UPLOAD_BYTES, app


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
        store._collection = client_mem.get_or_create_collection(f"big_q_{suffix}")
        store._answer_collection = client_mem.get_or_create_collection(f"big_a_{suffix}")
        store._embedder = embedder
        return store

    monkeypatch.setattr(api_module, "InterviewVectorStore", make_store)

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def test_oversized_resume_rejected(client):
    big = b"x" * (MAX_UPLOAD_BYTES + 1)
    response = client.post(
        "/resume/parse", files={"file": ("big.txt", big, "text/plain")}
    )
    assert response.status_code == 413


def test_oversized_audio_rejected(client):
    response = client.post(
        "/interview/start",
        json={"roles": [{"name": "Backend Engineer", "confidence": 0.9, "rationale": "r"}]},
    )
    session_id = response.json()["session_id"]
    question = client.get(f"/interview/{session_id}/question").json()
    big = b"a" * (MAX_UPLOAD_BYTES + 1)
    response = client.post(
        f"/interview/{session_id}/answer/audio",
        params={"question_id": question["id"]},
        files={"file": ("big.webm", big, "audio/webm")},
    )
    assert response.status_code == 413


def test_max_upload_limit_is_ten_mb():
    assert MAX_UPLOAD_BYTES == 10 * 1024 * 1024
