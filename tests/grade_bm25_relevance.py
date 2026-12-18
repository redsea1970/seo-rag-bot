import sys
import re
import math
import json
import csv
from pathlib import Path
from collections import Counter

import chromadb
import ollama

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))

from retrieval_benchmark import BENCHMARK

MODEL = "qwen2.5:3b"
OUTPUT_JSON = PROJECT / "tests" / "bm25_relevance.json"
OUTPUT_CSV = PROJECT / "tests" / "bm25_relevance.csv"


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


def main():
    client = chromadb.PersistentClient(path=str(PROJECT / "chroma_db"))
    results = []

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
        )[:5]

        target_index = next(
            (
                i for i, doc in enumerate(documents)
                if f"### {heading}" in doc.splitlines()
            ),
            None,
        )
        target_rank = next(
            (rank for rank, i in enumerate(order, 1) if i == target_index),
            None,
        )

        candidates = [
            {
                "rank": rank,
                "id": ids[i],
                "score": round(scores[i], 4),
                "is_target": i == target_index,
                "text": documents[i],
            }
            for rank, i in enumerate(order, 1)
        ]

        prompt = {
            "task": (
                "Оцени релевантность каждого фрагмента именно пользовательскому "
                "запросу. Не считай фрагмент релевантным только потому, что он "
                "относится к той же теме. Оценивай содержание."
            ),
            "query": query,
            "target_heading": heading,
            "scale": {
                "0": "Не отвечает на запрос и не содержит полезной информации для ответа.",
                "1": "Содержит частично полезную информацию, но не даёт полноценного ответа.",
                "2": "Непосредственно отвечает на запрос или содержит существенную часть ответа."
            },
            "candidates": candidates,
            "required_output": {
                "evaluations": [
                    {
                        "rank": 1,
                        "relevance": 0,
                        "reason": "Краткое объяснение на русском"
                    }
                ]
            },
            "rules": [
                "Верни ровно пять оценок, по одной на каждый rank.",
                "relevance должен быть целым числом 0, 1 или 2.",
                "Не изменяй rank.",
                "Не используй is_target как основание для оценки релевантности.",
                "Верни только JSON."
            ]
        }

        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": json.dumps(prompt, ensure_ascii=False)
                }
            ],
            format="json",
            options={"temperature": 0}
        )

        parsed = json.loads(response["message"]["content"])
        evaluations = parsed["evaluations"]

        if len(evaluations) != 5:
            raise ValueError(f"Запрос {number}: ожидалось 5 оценок")

        by_rank = {item["rank"]: item for item in evaluations}

        for candidate in candidates:
            evaluation = by_rank[candidate["rank"]]
            relevance = evaluation["relevance"]

            if relevance not in (0, 1, 2):
                raise ValueError(
                    f"Некорректная оценка: query={number}, "
                    f"rank={candidate['rank']}, value={relevance}"
                )

            results.append({
                "query_number": number,
                "collection": collection_name,
                "query": query,
                "target_heading": heading,
                "target_rank_top5": target_rank or "",
                "rank": candidate["rank"],
                "chunk_id": candidate["id"],
                "bm25_score": candidate["score"],
                "is_target": candidate["is_target"],
                "relevance": relevance,
                "reason": evaluation["reason"],
                "chunk_text": candidate["text"],
            })

        print(
            f"[{number}/{len(BENCHMARK)}] {collection_name}: "
            f"target rank={target_rank}, "
            f"TOP-5 relevance={[by_rank[r]['relevance'] for r in range(1, 6)]}",
            flush=True
        )

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\nCOMPLETE")
    print(f"Evaluated chunks: {len(results)}")
    print(f"JSON: {OUTPUT_JSON}")
    print(f"CSV:  {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
