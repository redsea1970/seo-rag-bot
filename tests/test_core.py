
from types import SimpleNamespace

import pytest

import answer_generator
from answer_generator import generate_answer
from retrieval import Retrieval, bm25, tokenize


class FakeCollection:
    def __init__(
        self,
        ids=None,
        documents=None,
        metadatas=None,
        vector_ids=None,
        distances=None,
    ):
        self.ids = ids or []
        self.documents = documents or []
        self.metadatas = metadatas or []
        self.vector_ids = vector_ids or self.ids
        self.distances = (
            distances if distances is not None
            else [0.0] * len(self.vector_ids)
        )

    def get(self, include):
        return {
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas,
        }

    def query(self, query_embeddings, n_results, include):
        return {
            "ids": [self.vector_ids[:n_results]],
            "distances": [self.distances[:n_results]],
        }


class FakeVectorStore:
    def __init__(self, collection):
        self.collection = collection
        self.embed_calls = 0

    def _embed(self, text):
        self.embed_calls += 1
        return [0.1, 0.2]


def make_store(vector_ids=None, distances=None):
    collection = FakeCollection(
        ids=["doc1", "doc2"],
        documents=[
            "\u043a\u043e\u043d\u0442\u0435\u043d\u0442 SEO",
            "\u043f\u043e\u0433\u043e\u0434\u0430",
        ],
        metadatas=[
            {"source": "google.md"},
            {"source": "yandex.md"},
        ],
        vector_ids=vector_ids,
        distances=distances,
    )
    return FakeVectorStore(collection)


def test_tokenize_supports_cyrillic_and_english():
    result = tokenize(
        "\u041a\u0430\u043a SEO-\u043a\u043e\u043d\u0442\u0435\u043d\u0442 123"
    )

    assert result == [
        "\u043a\u0430\u043a",
        "seo",
        "\u043a\u043e\u043d\u0442\u0435\u043d\u0442",
        "123",
    ]


def test_bm25_returns_empty_list_for_empty_documents():
    assert bm25("query", []) == []


def test_bm25_ranks_relevant_document_higher():
    scores = bm25(
        "\u043a\u043e\u043d\u0442\u0435\u043d\u0442",
        [
            "\u043a\u043e\u043d\u0442\u0435\u043d\u0442 SEO",
            "\u043f\u043e\u0433\u043e\u0434\u0430",
        ],
    )

    assert scores[0] > scores[1]
    assert scores[0] > 0


def test_search_rejects_empty_query():
    retrieval = Retrieval(make_store())

    with pytest.raises(ValueError, match="query must not be empty"):
        retrieval.search("   ")


def test_search_rejects_non_positive_n_results():
    retrieval = Retrieval(make_store())

    with pytest.raises(ValueError, match="n_results must be positive"):
        retrieval.search("SEO", n_results=0)


def test_search_rejects_unknown_method():
    retrieval = Retrieval(make_store())

    with pytest.raises(ValueError, match="method must be"):
        retrieval.search("SEO", method="unknown")


def test_search_returns_empty_for_empty_collection():
    store = FakeVectorStore(FakeCollection())
    retrieval = Retrieval(store)

    assert retrieval.search("SEO") == []
    assert store.embed_calls == 0


def test_bm25_search_returns_document_and_source():
    retrieval = Retrieval(make_store())

    results = retrieval.search(
        "\u043a\u043e\u043d\u0442\u0435\u043d\u0442",
        method="bm25",
        n_results=1,
    )

    assert len(results) == 1
    assert results[0]["id"] == "doc1"
    assert results[0]["source"] == "google.md"
    assert results[0]["method"] == "bm25"
    assert results[0]["score"] > 0


def test_vector_search_returns_similarity_score():
    retrieval = Retrieval(
        make_store(
            vector_ids=["doc2", "doc1"],
            distances=[0.1, 0.4],
        )
    )

    results = retrieval.search("SEO", method="vector", n_results=1)

    assert len(results) == 1
    assert results[0]["id"] == "doc2"
    assert results[0]["source"] == "yandex.md"
    assert results[0]["score"] == pytest.approx(0.9)
    assert results[0]["method"] == "vector"


def test_hybrid_search_combines_bm25_and_vector_ranks():
    retrieval = Retrieval(
        make_store(
            vector_ids=["doc2", "doc1"],
            distances=[0.1, 0.4],
        )
    )

    results = retrieval.search(
        "\u043a\u043e\u043d\u0442\u0435\u043d\u0442",
        method="hybrid",
        n_results=2,
    )

    by_id = {result["id"]: result for result in results}

    assert len(results) == 2
    assert by_id["doc1"]["bm25_rank"] == 1
    assert by_id["doc1"]["vector_rank"] == 2
    assert by_id["doc2"]["bm25_rank"] == 2
    assert by_id["doc2"]["vector_rank"] == 1
    assert all(result["method"] == "hybrid" for result in results)


def test_generate_answer_returns_abstention_without_results(monkeypatch):
    def unexpected_call(**kwargs):
        pytest.fail("Ollama must not be called without search results")

    monkeypatch.setattr(answer_generator.ollama, "chat", unexpected_call)

    result = generate_answer("SEO question", [])

    assert result["answer"]
    assert result["sources"] == []


def test_generate_answer_rejects_empty_question():
    with pytest.raises(ValueError, match="question must not be empty"):
        generate_answer("   ", [{"source": "google.md", "text": "SEO"}])


def test_generate_answer_strips_response_and_deduplicates_sources(
    monkeypatch,
):
    captured = {}

    def fake_chat(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            message=SimpleNamespace(content="  \u041e\u0442\u0432\u0435\u0442  ")
        )

    monkeypatch.setattr(answer_generator.ollama, "chat", fake_chat)

    results = [
        {
            "id": "google:1",
            "source": "google.md",
            "text": "\u041f\u0435\u0440\u0432\u044b\u0439 \u0444\u0440\u0430\u0433\u043c\u0435\u043d\u0442",
        },
        {
            "id": "google:1",
            "source": "google.md",
            "text": "\u041f\u043e\u0432\u0442\u043e\u0440\u043d\u044b\u0439 \u0444\u0440\u0430\u0433\u043c\u0435\u043d\u0442",
        },
        {
            "id": "google:2",
            "source": "google.md",
            "text": "\u0414\u0440\u0443\u0433\u043e\u0439 \u0444\u0440\u0430\u0433\u043c\u0435\u043d\u0442",
        },
    ]

    result = generate_answer("SEO question", results)

    assert result["answer"] == "\u041e\u0442\u0432\u0435\u0442"
    assert result["sources"] == [
        {"source": "google.md", "id": "google:1"},
        {"source": "google.md", "id": "google:2"},
    ]
    assert captured["model"] == answer_generator.LLM_MODEL
    assert captured["stream"] is False
    assert len(captured["messages"]) == 2
