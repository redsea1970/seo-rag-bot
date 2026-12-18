import re
import math
from pathlib import Path
from collections import Counter

import chromadb


PROJECT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT / "chroma_db"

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
    data = collection.get(include=["documents", "metadatas"])

    documents = data["documents"]
    scores = bm25(query, documents)

    ranked = sorted(
        enumerate(scores),
        key=lambda item: item[1],
        reverse=True,
    )

    print(f"\n{'=' * 75}")
    print(f"{collection_name}: {query}")

    for rank, (index, score) in enumerate(ranked[:10], 1):
        document = documents[index]
        heading = next(
            (line for line in document.splitlines()
             if line.startswith("### ")),
            document.splitlines()[0],
        )
        print(f"{rank}. BM25={score:.4f} | {heading}")
