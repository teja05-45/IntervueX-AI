from __future__ import annotations

import pytest

from tests.helpers import make_question


def test_add_questions_makes_them_retrievable(seeded_store):
    records = seeded_store.get_random_questions_for_role(role="Backend Engineer", n=5)
    assert len(records) == 3
    assert all(r.role == "Backend Engineer" for r in records)


def test_get_questions_excludes_asked_ids(seeded_store):
    records = seeded_store.get_random_questions_for_role(
        role="Backend Engineer", n=5, exclude_ids=["be_1"]
    )
    ids = {r.id for r in records}
    assert "be_1" not in ids
    assert len(records) == 2


def test_get_questions_for_unknown_role_returns_empty(seeded_store):
    records = seeded_store.get_random_questions_for_role(role="Astronaut", n=5)
    assert records == []


def test_seed_if_empty_seeds_once(seeded_store, monkeypatch):
    from vector_store import InterviewVectorStore

    calls = {"n": 0}

    def fake_build():
        calls["n"] += 1
        return [make_question(f"seed_{calls['n']}")]

    import vector_store.store as store_module

    monkeypatch.setattr(store_module, "build_sample_questions", fake_build, raising=False)
    # seeded_store fixture already added 5 questions, so seeding is skipped.
    assert seeded_store.count() == 5
    assert seeded_store.seed_if_empty() is False
    assert seeded_store.count() == 5


def test_semantic_score_empty_answer_is_zero(seeded_store):
    result = seeded_store.semantic_answer_score(question_id="be_1", candidate_answer="   ")
    assert result == {"similarity": 0.0, "score": 0.0}


def test_semantic_score_unknown_question_is_zero(seeded_store):
    result = seeded_store.semantic_answer_score(question_id="missing", candidate_answer="answer")
    assert result == {"similarity": 0.0, "score": 0.0}


def test_semantic_score_identical_text_scores_high(seeded_store):
    seeded_store._answer_collection.upsert(
        ids=["be_1"],
        documents=["the quick brown fox jumps"],
        metadatas=[{"role": "Backend Engineer"}],
        embeddings=seeded_store._embed(["the quick brown fox jumps"]),
    )
    result = seeded_store.semantic_answer_score(
        question_id="be_1", candidate_answer="the quick brown fox jumps"
    )
    assert result["similarity"] == pytest.approx(1.0, abs=1e-6)
    assert result["score"] == 2.0


def test_semantic_score_bounded_in_unit_interval(seeded_store):
    seeded_store._answer_collection.upsert(
        ids=["be_2"],
        documents=["some ideal answer text"],
        metadatas=[{"role": "Backend Engineer"}],
        embeddings=seeded_store._embed(["some ideal answer text"]),
    )
    result = seeded_store.semantic_answer_score(
        question_id="be_2", candidate_answer="completely different words entirely"
    )
    assert 0.0 <= result["similarity"] <= 1.0
    assert 0.0 <= result["score"] <= 2.0


def test_embed_accepts_plain_list_output(seeded_store):
    class ListEmbedder:
        def encode(self, texts, show_progress_bar=False, **kwargs):
            return [[0.1, 0.2] for _ in texts]

    seeded_store._embedder = ListEmbedder()
    vectors = seeded_store._embed(["a", "b"])
    assert vectors == [[0.1, 0.2], [0.1, 0.2]]


def test_expected_concepts_json_recovery(seeded_store):
    seeded_store._collection.upsert(
        ids=["legacy_1"],
        documents=["a legacy question about databases"],
        metadatas=[
            {
                "role": "Backend Engineer",
                "difficulty": "easy",
                "ideal_answer": "ideal",
                "expected_concepts": "[concept one, concept two",  # malformed JSON
            }
        ],
        embeddings=seeded_store._embed(["a legacy question about databases"]),
    )
    records = seeded_store.get_random_questions_for_role(role="Backend Engineer", n=10)
    legacy = next(r for r in records if r.id == "legacy_1")
    assert legacy.expected_concepts == ["[concept one, concept two"]


def test_answer_collection_backfill_from_question_collection(fake_embedder, monkeypatch):
    import uuid

    import chromadb

    from vector_store import InterviewVectorStore

    monkeypatch.setattr("vector_store.store.SentenceTransformer", lambda model: fake_embedder)
    store = InterviewVectorStore.__new__(InterviewVectorStore)
    client = chromadb.Client()
    suffix = uuid.uuid4().hex[:8]
    store._client = client
    store._collection = client.get_or_create_collection(f"backfill_questions_{suffix}")
    store._answer_collection = client.get_or_create_collection(f"backfill_answers_{suffix}")
    store._embedder = fake_embedder

    store._collection.upsert(
        ids=["q_1"],
        documents=["What is ACID?"],
        metadatas=[
            {
                "role": "Backend Engineer",
                "difficulty": "easy",
                "ideal_answer": "Atomicity, consistency, isolation, durability.",
                "expected_concepts": '["ACID"]',
            }
        ],
        embeddings=store._embed(["What is ACID?"]),
    )
    store.ensure_answer_collection()
    stored = store._answer_collection.get(ids=["q_1"])
    assert stored["documents"] == ["Atomicity, consistency, isolation, durability."]
