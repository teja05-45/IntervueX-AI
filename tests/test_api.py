from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import api as api_module
from api import app


@pytest.fixture
def client(monkeypatch):
    # Use in-memory chroma via the seeded_store pattern; api.py builds its own
    # stores, so patch the classes it instantiates.
    from tests.conftest import FakeEmbedder
    import chromadb
    import uuid

    embedder = FakeEmbedder()
    monkeypatch.setattr("vector_store.store.SentenceTransformer", lambda model: embedder)

    # Capture the class before it is replaced, or make_store would call itself.
    original_store_class = api_module.InterviewVectorStore

    def make_store():
        store = original_store_class.__new__(original_store_class)
        client_mem = chromadb.Client()
        suffix = uuid.uuid4().hex[:8]
        store._client = client_mem
        store._collection = client_mem.get_or_create_collection(f"api_q_{suffix}")
        store._answer_collection = client_mem.get_or_create_collection(f"api_a_{suffix}")
        store._embedder = embedder
        return store

    monkeypatch.setattr(api_module, "InterviewVectorStore", make_store)

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


def _start_session(client) -> str:
    response = client.post(
        "/interview/start",
        json={"roles": [{"name": "Backend Engineer", "confidence": 0.9, "rationale": "r"}]},
    )
    assert response.status_code == 200, response.text
    return response.json()["session_id"]


def _answer_all(client, session_id: str, expect_coding: bool = True):
    while True:
        response = client.get(f"/interview/{session_id}/question")
        if response.status_code != 200 or response.json() is None:
            return
        question = response.json()
        answer_payload = {
            "question_id": question["id"],
            "answer_text": f"Answer to {question['id']} covering concept one and concept two",
        }
        submitted = client.post(f"/interview/{session_id}/answer", json=answer_payload)
        assert submitted.status_code == 200, submitted.text
        if not submitted.json()["has_more_questions"]:
            return


# --- health and static ---


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_root_serves_frontend(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"html" in response.content.lower()


# --- resume routes ---


def test_resume_analyze_requires_file(client):
    response = client.post("/resume/analyze")
    assert response.status_code == 422


def test_resume_analyze_rejects_empty_file(client):
    response = client.post("/resume/analyze", files={"file": ("r.txt", b"", "text/plain")})
    assert response.status_code == 400
    assert "empty" in response.text.lower()


def test_resume_analyze_rejects_corrupt_pdf(client):
    response = client.post("/resume/analyze", files={"file": ("r.pdf", b"junk", "application/pdf")})
    assert response.status_code == 400
    assert "pdf" in response.text.lower()


def test_resume_parse_text_ok(client):
    text = b"Jane Doe Senior Backend Engineer with ten years of experience"
    response = client.post("/resume/parse", files={"file": ("r.txt", text, "text/plain")})
    assert response.status_code == 200
    assert "Jane Doe" in response.json()["cleaned_text"]


def test_roles_extract_requires_text(client):
    # Pydantic enforces the field constraints (blank text fails min_length).
    response = client.post("/roles/extract", json={"resume_text": ""})
    assert response.status_code == 422


def test_roles_extract_validates_max_roles(client):
    response = client.post(
        "/roles/extract", json={"resume_text": "x" * 50, "max_roles": "not-a-number"}
    )
    assert response.status_code == 422


def test_roles_extract_rejects_out_of_range_max_roles(client, stub_llm):
    stub_llm.role_payload = {
        "roles": [
            {"name": "Backend Engineer", "confidence": 0.9, "rationale": "a"},
            {"name": "Data Scientist", "confidence": 0.8, "rationale": "b"},
            {"name": "ML Engineer", "confidence": 0.7, "rationale": "c"},
        ]
    }
    response = client.post("/roles/extract", json={"resume_text": "x" * 50, "max_roles": 99})
    assert response.status_code == 422
    ok = client.post("/roles/extract", json={"resume_text": "x" * 50, "max_roles": 2})
    assert ok.status_code == 200
    assert len(ok.json()["roles"]) <= 2


# --- interview lifecycle ---


def test_start_interview_requires_roles_or_resume(client):
    response = client.post("/interview/start", json={})
    assert response.status_code == 400


def test_start_interview_returns_session(client):
    response = client.post(
        "/interview/start",
        json={"roles": [{"name": "Backend Engineer", "confidence": 0.9, "rationale": "r"}]},
    )
    data = response.json()
    assert response.status_code == 200
    assert data["total_questions"] == 11  # warmup + 9 technical + coding
    assert data["roles"][0]["name"] == "Backend Engineer"
    assert data["session_id"]


def test_start_interview_from_resume_text(client, stub_llm):
    response = client.post(
        "/interview/start",
        json={"resume_text": "Experienced backend engineer with Python and Go " * 3},
    )
    assert response.status_code == 200


def test_missing_session_returns_404(client):
    assert client.get("/interview/missing/question").status_code == 404
    assert client.get("/interview/missing/report").status_code == 404
    assert client.get("/interview/missing/export").status_code == 404
    assert client.delete("/interview/missing").status_code == 404


def test_unknown_question_returns_404(client):
    session_id = _start_session(client)
    response = client.post(
        f"/interview/{session_id}/answer",
        json={"question_id": "nope", "answer_text": "hello"},
    )
    assert response.status_code == 404


def test_whitespace_answer_normalized(client):
    session_id = _start_session(client)
    question = client.get(f"/interview/{session_id}/question").json()
    response = client.post(
        f"/interview/{session_id}/answer",
        json={"question_id": question["id"], "answer_text": "   "},
    )
    # Whitespace-only answers are normalized to a timeout marker so the
    # session never wedges on an empty submission.
    assert response.status_code == 200


def test_duplicate_answer_returns_409(client):
    session_id = _start_session(client)
    question = client.get(f"/interview/{session_id}/question").json()
    payload = {"question_id": question["id"], "answer_text": "first answer " + "x" * 30}
    first = client.post(f"/interview/{session_id}/answer", json=payload)
    assert first.status_code == 200
    second = client.post(f"/interview/{session_id}/answer", json=payload)
    assert second.status_code == 409


def test_delete_session_then_inaccessible(client):
    session_id = _start_session(client)
    assert client.delete(f"/interview/{session_id}").json() == {"status": "deleted"}
    assert client.get(f"/interview/{session_id}/question").status_code == 404


def test_full_interview_flow_and_report(client):
    session_id = _start_session(client)
    _answer_all(client, session_id)

    report = client.get(f"/interview/{session_id}/report")
    assert report.status_code == 200
    data = report.json()
    assert data["total_questions"] == 11
    role_names = [r["role_name"] for r in data["roles"]]
    assert "coding_round" in role_names  # unscored role still reported
    assert data["total_raw_score"] > 0

    # Report can be generated twice without duplicating state
    assert client.get(f"/interview/{session_id}/report").status_code == 200


def test_export_downloads_json_attachment(client):
    session_id = _start_session(client)
    _answer_all(client, session_id)
    response = client.get(f"/interview/{session_id}/export")
    assert response.status_code == 200
    assert "attachment" in response.headers.get("content-disposition", "")
    data = response.json()
    assert "questions" in data and "roles" in data


def test_audio_answer_rejects_unsupported_type(client):
    session_id = _start_session(client)
    question = client.get(f"/interview/{session_id}/question").json()
    response = client.post(
        f"/interview/{session_id}/answer/audio",
        params={"question_id": question["id"]},
        files={"file": ("a.mp4", b"data", "video/mp4")},
    )
    assert response.status_code == 415


def test_audio_answer_rejects_empty_upload(client):
    session_id = _start_session(client)
    question = client.get(f"/interview/{session_id}/question").json()
    response = client.post(
        f"/interview/{session_id}/answer/audio",
        params={"question_id": question["id"]},
        files={"file": ("a.webm", b"", "audio/webm")},
    )
    assert response.status_code == 400


def test_audio_answer_rejects_corrupt_audio(client, monkeypatch):
    # Point the whisper model cache at something harmless; corrupt data fails
    # inside transcription with a wrapped error, not a 500.
    session_id = _start_session(client)
    question = client.get(f"/interview/{session_id}/question").json()
    response = client.post(
        f"/interview/{session_id}/answer/audio",
        params={"question_id": question["id"]},
        files={"file": ("a.webm", b"not audio", "audio/webm")},
    )
    assert response.status_code in (400, 422, 500)
    # After the fix, corrupt audio maps to a client error, not a 500.
    assert response.status_code != 500


def test_coding_round_rejects_audio(client):
    session_id = _start_session(client)
    # Answer everything with text until the coding round shows up.
    while True:
        question = client.get(f"/interview/{session_id}/question").json()
        if question is None:
            return
        if question["role"] == "coding_round":
            response = client.post(
                f"/interview/{session_id}/answer/audio",
                params={"question_id": question["id"]},
                files={"file": ("a.webm", b"data", "audio/webm")},
            )
            assert response.status_code == 400
            return
        submitted = client.post(
            f"/interview/{session_id}/answer",
            json={"question_id": question["id"], "answer_text": "answer " + "y" * 30},
        )
        assert submitted.status_code == 200


def test_llm_failure_returns_503_not_500(client, stub_llm, monkeypatch):
    session_id = _start_session(client)
    question = client.get(f"/interview/{session_id}/question").json()  # warmup, no LLM
    client.post(
        f"/interview/{session_id}/answer",
        json={"question_id": question["id"], "answer_text": "intro answer " + "z" * 30},
    )
    # Now the next answer triggers evaluation; break the LLM.
    from llm_client import LLMError
    import llm_client as llm_package

    def broken(system_prompt, user_prompt, max_tokens=512, **kwargs):
        raise LLMError("provider unreachable")

    monkeypatch.setattr(llm_package.llm_client, "chat", broken)
    question = client.get(f"/interview/{session_id}/question").json()
    response = client.post(
        f"/interview/{session_id}/answer",
        json={"question_id": question["id"], "answer_text": "technical answer " + "z" * 30},
    )
    assert response.status_code == 503
