from __future__ import annotations

import json
import os
import sys

import pytest

# Make project root importable regardless of pytest invocation directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Tests must never talk to a real LLM provider.
os.environ.setdefault("GROQ_API_KEY", "")

from llm_client import llm_client  # noqa: E402
from prompts import (  # noqa: E402
    ANSWER_EVAL_SYSTEM_PROMPT,
    FINAL_SUMMARY_SYSTEM_PROMPT,
    ROLE_EXTRACTION_SYSTEM_PROMPT,
)


class StubLLM:
    """Deterministic in-process replacement for the LLM client.

    Dispatches on the system prompt so each subsystem (role extraction,
    evaluation, summary) receives a realistic canned response. Test cases
    can override payloads or force errors.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.role_payload: dict = {
            "roles": [
                {"name": "Backend Engineer", "confidence": 0.9, "rationale": "stub role"}
            ]
        }
        self.eval_payload: dict = {
            "score": 2,
            "reasoning": "stub reasoning",
            "strengths": ["stub strength"],
            "weaknesses": ["stub weakness"],
        }
        self.summary_text = "Stub final summary."
        self.error: Exception | None = None

    def __call__(self, system_prompt: str, user_prompt: str, max_tokens: int = 512, **kwargs) -> str:
        self.calls.append(
            {"system_prompt": system_prompt, "user_prompt": user_prompt, "max_tokens": max_tokens}
        )
        if self.error is not None:
            raise self.error
        if system_prompt is ROLE_EXTRACTION_SYSTEM_PROMPT or "recruiter" in system_prompt:
            return json.dumps(self.role_payload)
        if system_prompt is ANSWER_EVAL_SYSTEM_PROMPT or "strict but fair" in system_prompt:
            return json.dumps(self.eval_payload)
        if system_prompt is FINAL_SUMMARY_SYSTEM_PROMPT or "senior interviewer" in system_prompt:
            return self.summary_text
        return "stub response"


@pytest.fixture(autouse=True)
def stub_llm(monkeypatch):
    """Patch the shared LLM client so no test can hit a real provider."""
    stub = StubLLM()
    monkeypatch.setattr(llm_client, "chat", stub)
    yield stub


class FakeEmbedder:
    """Deterministic hash-based embedder standing in for SentenceTransformers.

    Texts that share tokens get proportional vector overlap, so semantic
    scoring behaves sensibly without loading a real model.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(self, texts, show_progress_bar=False, **kwargs):
        self.calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def _vector(self, text: str):
        import hashlib
        import math

        vec = [0.0] * self.dim
        tokens = str(text).lower().split()
        if not tokens:
            return vec
        for token in tokens:
            # Stable hash: python's hash() is randomized per process, which
            # would break vector comparisons across embedder instances.
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def seeded_store(fake_embedder, monkeypatch):
    """InterviewVectorStore with a fake embedder and in-memory chroma."""
    import uuid

    import chromadb

    from vector_store import InterviewVectorStore
    from tests.helpers import make_question

    monkeypatch.setattr("vector_store.store.SentenceTransformer", lambda model: fake_embedder)

    # Unique names per test: chroma's in-memory system is shared per process.
    suffix = uuid.uuid4().hex[:8]
    store = InterviewVectorStore.__new__(InterviewVectorStore)
    client = chromadb.Client()
    store._client = client
    store._collection = client.get_or_create_collection(f"test_questions_{suffix}")
    store._answer_collection = client.get_or_create_collection(f"test_questions_{suffix}_answers")
    store._embedder = fake_embedder
    store.add_questions(
        [
            make_question("be_1"),
            make_question("be_2"),
            make_question("be_3"),
            make_question("ds_1", role="Data Scientist"),
            make_question("ds_2", role="Data Scientist"),
        ]
    )
    return store
