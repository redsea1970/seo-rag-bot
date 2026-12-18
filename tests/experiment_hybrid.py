import re
import math
from collections import Counter
from pathlib import Path

import chromadb
import ollama


PROJECT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT / "chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
RRF_K = 60

TESTS = [
    ("google_seo", "Как Google обрабатывает JavaScript при сканировании сайта?"),
    ("yandex_seo", "Какие директивы поддерживает Яндекс в файле robots.txt?"),
    ("google_seo", "Какие факторы влияют на возможность сканирования Googlebot?"),
    ("yandex_seo", "Как работает директива Clean-param?"),
    ("yandex_seo", "Что означает директива Disallow в robots.txt Яндекса?"),
]


def tokenize(text):
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


def bm25(query, documents, k1=1.5, b=0.75):
    tokenized = [tokenize(doc) for doc in documents]
    query_tokens = tokenize(query)
    n = len(tokenized)
    avgdl = sum(map(len, tokenized)) / n
    frequencies = [Counter(doc) for doc in tokenized]
    df = Counter(
        token for token in set(query_tokens)
        for doc in tokenized if token in doc
    )

    scores = []
    for doc, freq in zip(tokenized, frequencies):
        score = 0.0
        for token in query_tokens:
            if token not in freq:
                continue
            idf = math.log(
                1 + (n - df[token] + 0.5) / (df[token] + 0.5)
            )
            tf = freq[token]
            denominator = tf + k1 * (1 - b + b * len(doc) / avgdl)
            score += idf * tf * (k1 + 1) / denominator
        scores.append(score)

    return scores


client = chromadb.PersistentClient(path=str(DB_PATH))

for collection_name, query in TESTS:
    collection = client.get_collection(collection_name)
    data = collection.get(include=["documents"])
    ids = data["ids"]
    documents = data["documents"]

    bm25_scores = bm25(query, documents)
    bm25_order = sorted(
        range(len(ids)),
        key=lambda i: bm25_scores[i],
        reverse=True,
    )
    bm25_ranks = {ids[i]: rank for rank, i in enumerate(bm25_order, 1)}

    embedding = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query,
    )["embeddings"][0]

    vector_result = collection.query(
        query_embeddings=[embedding],
        n_results=len(ids),
        include=["distances"],
    )
    vector_order = vector_result["ids"][0]
    vector_ranks = {
        doc_id: rank for rank, doc_id in enumerate(vector_order, 1)
    }

    rrf_scores = {
        doc_id: (
            1 / (RRF_K + bm25_ranks[doc_id])
            + 1 / (RRF_K + vector_ranks[doc_id])
        )
        for doc_id in ids
    }

    combined = sorted(
        ids,
        key=lambda doc_id: rrf_scores[doc_id],
        reverse=True,
    )

    print(f"\n{'=' * 90}")
    print(f"{collection_name}: {query}")
    print("RRF TOP-10 (BM25 rank | Vector rank | RRF score)")

    for rank, doc_id in enumerate(combined[:10], 1):
        index = ids.index(doc_id)
        document = documents[index]
        heading = next(
            (line for line in document.splitlines()
             if line.startswith("### ")),
            document.splitlines()[0],
        )
        print(
            f"{rank}. BM25={bm25_ranks[doc_id]:2} "
            f"Vector={vector_ranks[doc_id]:2} "
            f"RRF={rrf_scores[doc_id]:.5f} | {heading}"
        )
