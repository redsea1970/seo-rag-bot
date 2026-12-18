import re
import math
from collections import Counter
from pathlib import Path

import chromadb
import ollama

from retrieval_benchmark import BENCHMARK


PROJECT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT / "chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"
RRF_K = 60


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


def target_rank(order, target_ids):
    for rank, doc_id in enumerate(order, 1):
        if doc_id in target_ids:
            return rank
    return None


client = chromadb.PersistentClient(path=str(DB_PATH))
results = {"BM25": [], "VECTOR": [], "RRF": []}
missing = []

for collection_name, _, target_heading in BENCHMARK:
    query = target_heading.rstrip("?") + "?"
    collection = client.get_collection(collection_name)
    data = collection.get(include=["documents"])
    ids = data["ids"]
    documents = data["documents"]

    target_ids = {
        doc_id
        for doc_id, document in zip(ids, documents)
        if f"### {target_heading}" in document.splitlines()
    }

    if not target_ids:
        missing.append((collection_name, target_heading))
        print(f"MISSING TARGET: {collection_name} | {target_heading}")
        continue

    bm25_scores = bm25(query, documents)
    bm25_order = [
        ids[i] for i in sorted(
            range(len(ids)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
    ]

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

    bm25_ranks = {
        doc_id: rank for rank, doc_id in enumerate(bm25_order, 1)
    }
    vector_ranks = {
        doc_id: rank for rank, doc_id in enumerate(vector_order, 1)
    }

    rrf_order = sorted(
        ids,
        key=lambda doc_id: (
            1 / (RRF_K + bm25_ranks[doc_id])
            + 1 / (RRF_K + vector_ranks[doc_id])
        ),
        reverse=True,
    )

    ranks = {
        "BM25": target_rank(bm25_order, target_ids),
        "VECTOR": target_rank(vector_order, target_ids),
        "RRF": target_rank(rrf_order, target_ids),
    }

    for method, rank in ranks.items():
        results[method].append(rank or 0)

    print(
        f"{collection_name:10} | "
        f"BM25={str(ranks['BM25']):>4} | "
        f"VECTOR={str(ranks['VECTOR']):>4} | "
        f"RRF={str(ranks['RRF']):>4} | "
        f"{query}"
    )


print("\n" + "=" * 65)
print("AGGREGATE METRICS")
print(f"Evaluated: {len(results['BM25'])}/{len(BENCHMARK)}")
print(f"Missing targets: {len(missing)}")

for method, ranks in results.items():
    total = len(BENCHMARK)
    hit1 = sum(rank == 1 for rank in ranks)
    hit3 = sum(0 < rank <= 3 for rank in ranks)
    mrr = sum(1 / rank if rank else 0 for rank in ranks) / total

    print(
        f"{method:7} | "
        f"Hit@1={hit1}/{total} ({hit1 / total:.1%}) | "
        f"Hit@3={hit3}/{total} ({hit3 / total:.1%}) | "
        f"MRR={mrr:.4f}"
    )
