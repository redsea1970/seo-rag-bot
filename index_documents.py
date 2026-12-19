from pathlib import Path

from src.document_loader import load_markdown_files, split_into_chunks
from src.vector_store import VectorStore


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DB_DIR = PROJECT_ROOT / "chroma_db"

DATABASES = {
    "google_seo_guide.md": "google_seo",
    "yandex_seo_guide.md": "yandex_seo",
}


def main():
    documents = load_markdown_files(DATA_DIR)
    indexed_total = 0

    for document in documents:
        collection_name = DATABASES.get(document["source"])

        if collection_name is None:
            continue

        chunks = split_into_chunks(
            document["text"],
            document["source"],
        )

        vector_store = VectorStore(
            persist_dir=DB_DIR,
            collection_name=collection_name,
        )

        indexed = vector_store.add_documents(chunks)
        indexed_total += indexed

        print(f"{document['source']}: {indexed} chunks -> {collection_name}")

    print(f"TOTAL INDEXED: {indexed_total}")


if __name__ == "__main__":
    main()