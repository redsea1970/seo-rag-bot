import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieval_benchmark import BENCHMARK
import chromadb

PROJECT = Path(__file__).resolve().parents[1]
client = chromadb.PersistentClient(path=str(project / "chroma_db"))

for collection_name, query, heading in BENCHMARK:
    collection = client.get_collection(collection_name)
    data = collection.get(include=["documents"])
    for doc_id, document in zip(data["ids"], data["documents"]):
        if f"### {heading}" in document.splitlines():
            if len(document) > 0:
                print(f"\n{collection_name} | {heading} | {len(document)} chars")
                print(document[:1000])
            break
