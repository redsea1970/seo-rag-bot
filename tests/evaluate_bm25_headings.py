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
            idf = math.log(1 + (n - df[token] + 0.5) / (df[token] + 0.5))
            tf = freq[token]
            denominator = tf + k1 * (1 - b + b * len(doc) / avgdl)
            score += idf * tf * (k1 + 1) / denominator
        scores.append(score)
    return scores

client = chromadb.PersistentClient(path=str(PROJECT / "chroma_db"))
ranks = []

for collection_name, _, heading in BENCHMARK:
    collection = client.get_collection(collection_name)
    data = collection.get(include=["documents"])
    ids, documents = data["ids"], data["documents"]

    query = heading.rstrip("?") + "?"
    target_id = next(
        doc_id for doc_id, doc in zip(ids, documents)
        if f"### {heading}" in doc.splitlines()
    )

    scores = bm25(query, documents)
    order = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    rank = next(i + 1 for i, index in enumerate(order) if ids[index] == target_id)
    ranks.append(rank)

    print(f"{collection_name:10} | rank={rank:3} | {heading}")

print("\nEXACT-HEADING BASELINE")
print(f"Hit@1: {sum(r == 1 for r in ranks)}/35")
print(f"Hit@3: {sum(r <= 3 for r in ranks)}/35")
print(f"MRR: {sum(1/r for r in ranks)/35:.4f}")
