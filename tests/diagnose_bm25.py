import sys
import re
import math
from pathlib import Path
from collections import Counter

import chromadb

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

from retrieval_benchmark import BENCHMARK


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


client = chromadb.PersistentClient(path=str(PROJECT / "chroma_db"))

for number, (collection_name, query, heading) in enumerate(BENCHMARK, 1):
    collection = client.get_collection(collection_name)
    data = collection.get(include=["documents"])
    ids = data["ids"]
    documents = data["documents"]

    scores = bm25(query, documents)
    order = sorted(
        range(len(ids)),
        key=lambda i: scores[i],
        reverse=True,
    )

    target_index = next(
        (
            i for i, doc in enumerate(documents)
            if f"### {heading}" in doc.splitlines()
        ),
        None,
    )

    target_rank = (
        next(
            (rank for rank, i in enumerate(order, 1) if i == target_index),
            None,
        )
        if target_index is not None
        else None
    )

    print("\n" + "=" * 100)
    print(f"CASE {number}/{len(BENCHMARK)} | {collection_name}")
    print(f"QUERY: {query}")
    print(f"TARGET: {heading}")
    print(f"TARGET RANK: {target_rank}")
    print("\nTOP 5 BM25:")

    for rank, i in enumerate(order[:5], 1):
        marker = " [TARGET]" if i == target_index else ""
        print(f"\n--- RANK {rank} | SCORE {scores[i]:.4f} | {ids[i]}{marker} ---")
        print(documents[i])

print("\n" + "=" * 100)
print("DIAGNOSTICS COMPLETE")
