from pathlib import Path

import chromadb
import ollama


class VectorStore:
    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "seo_knowledge",
        embedding_model: str = "nomic-embed-text",
    ):
        self.embedding_model = embedding_model
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, text: str) -> list[float]:
        response = ollama.embed(
            model=self.embedding_model,
            input=text,
        )
        return response["embeddings"][0]

    def add_documents(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0

        ids = [
            f"{chunk['source']}:{index}"
            for index, chunk in enumerate(chunks)
        ]
        texts = [chunk["text"] for chunk in chunks]
        embeddings = [self._embed(text) for text in texts]
        metadatas = [{"source": chunk["source"]} for chunk in chunks]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def search(self, query: str, n_results: int = 3) -> list[dict]:
        if not query.strip():
            raise ValueError("query must not be empty")

        if n_results <= 0:
            raise ValueError("n_results must be positive")

        if self.collection.count() == 0:
            return []

        result = self.collection.query(
            query_embeddings=[self._embed(query)],
            n_results=min(n_results, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        return [
            {
                "text": document,
                "source": metadata["source"],
                "distance": distance,
            }
            for document, metadata, distance in zip(
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]
