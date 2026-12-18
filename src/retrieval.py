import math
import re
from collections import Counter


RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zа-яё0-9]+", text.lower())


def bm25(
    query: str,
    documents: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    if not documents:
        return []

    tokenized = [tokenize(document) for document in documents]
    query_tokens = tokenize(query)

    n = len(tokenized)
    avgdl = sum(map(len, tokenized)) / n

    if avgdl == 0:
        return [0.0] * n

    frequencies = [Counter(document) for document in tokenized]

    df = Counter(
        token
        for token in set(query_tokens)
        for document in tokenized
        if token in document
    )

    scores = []

    for document, freq in zip(tokenized, frequencies):
        score = 0.0

        for token in query_tokens:
            if token not in freq:
                continue

            idf = math.log(
                1 + (n - df[token] + 0.5) / (df[token] + 0.5)
            )

            tf = freq[token]
            denominator = (
                tf + k1 * (1 - b + b * len(document) / avgdl)
            )

            score += idf * tf * (k1 + 1) / denominator

        scores.append(score)

    return scores


class Retrieval:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.collection = vector_store.collection

    def _get_documents(self) -> tuple[list[str], list[dict], list[str]]:
        data = self.collection.get(
            include=["documents", "metadatas"],
        )

        return (
            data["ids"],
            data["documents"],
            data["metadatas"],
        )

    def search(
        self,
        query: str,
        method: str = "hybrid",
        n_results: int = 5,
    ) -> list[dict]:
        if not query.strip():
            raise ValueError("query must not be empty")

        if n_results <= 0:
            raise ValueError("n_results must be positive")

        if method not in {"bm25", "vector", "hybrid"}:
            raise ValueError(
                "method must be 'bm25', 'vector' or 'hybrid'"
            )

        ids, documents, metadatas = self._get_documents()

        if not ids:
            return []

        if method == "bm25":
            return self._search_bm25(
                query, ids, documents, metadatas, n_results
            )

        embedding = self.vector_store._embed(query)

        vector_result = self.collection.query(
            query_embeddings=[embedding],
            n_results=len(ids),
            include=["distances"],
        )

        vector_ids = vector_result["ids"][0]
        distances = vector_result["distances"][0]

        if method == "vector":
            return self._search_vector(
                ids,
                documents,
                metadatas,
                vector_ids,
                distances,
                n_results,
            )

        return self._search_hybrid(
            ids,
            documents,
            metadatas,
            vector_ids,
            distances,
            query,
            n_results,
        )

    @staticmethod
    def _search_bm25(
        query,
        ids,
        documents,
        metadatas,
        n_results,
    ):
        scores = bm25(query, documents)

        order = sorted(
            range(len(ids)),
            key=lambda index: scores[index],
            reverse=True,
        )

        return [
            {
                "id": ids[index],
                "text": documents[index],
                "source": metadatas[index]["source"],
                "score": scores[index],
                "method": "bm25",
            }
            for index in order[:n_results]
        ]

    @staticmethod
    def _search_vector(
        ids,
        documents,
        metadatas,
        vector_ids,
        distances,
        n_results,
    ):
        document_data = {
            doc_id: (document, metadata)
            for doc_id, document, metadata
            in zip(ids, documents, metadatas)
        }

        return [
            {
                "id": doc_id,
                "text": document_data[doc_id][0],
                "source": document_data[doc_id][1]["source"],
                "score": 1.0 - distance,
                "distance": distance,
                "method": "vector",
            }
            for doc_id, distance in zip(vector_ids, distances)
        ][:n_results]

    @staticmethod
    def _search_hybrid(
        ids,
        documents,
        metadatas,
        vector_ids,
        distances,
        query,
        n_results,
    ):
        bm25_scores = bm25(query, documents)

        bm25_order = [
            ids[index]
            for index in sorted(
                range(len(ids)),
                key=lambda index: bm25_scores[index],
                reverse=True,
            )
        ]

        bm25_ranks = {
            doc_id: rank
            for rank, doc_id in enumerate(bm25_order, 1)
        }

        vector_ranks = {
            doc_id: rank
            for rank, doc_id in enumerate(vector_ids, 1)
        }

        vector_distances = dict(zip(vector_ids, distances))

        rrf_scores = {
            doc_id: (
                1 / (RRF_K + bm25_ranks[doc_id])
                + 1 / (RRF_K + vector_ranks[doc_id])
            )
            for doc_id in ids
        }

        order = sorted(
            ids,
            key=lambda doc_id: rrf_scores[doc_id],
            reverse=True,
        )

        document_data = {
            doc_id: (document, metadata)
            for doc_id, document, metadata
            in zip(ids, documents, metadatas)
        }

        return [
            {
                "id": doc_id,
                "text": document_data[doc_id][0],
                "source": document_data[doc_id][1]["source"],
                "score": rrf_scores[doc_id],
                "distance": vector_distances[doc_id],
                "bm25_rank": bm25_ranks[doc_id],
                "vector_rank": vector_ranks[doc_id],
                "method": "hybrid",
            }
            for doc_id in order[:n_results]
        ]