"""ChromaDB vector store wrapper."""
from __future__ import annotations

from dataclasses import dataclass

import chromadb

from .chunking import Chunk


@dataclass
class Hit:
    text: str
    source: str
    section: str
    distance: float


class VectorStore:
    def __init__(self, path: str | None, embedder, collection: str = "school_erp"):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=path) if path else chromadb.EphemeralClient()
        # Separate collection per embedder: vectors from different models are not comparable.
        self.name = f"{collection}_{embedder.name}".replace("-", "_")
        self.col = self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})

    def reset(self) -> None:
        self.client.delete_collection(self.name)
        self.col = self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        self.col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "section": c.section} for c in chunks],
            embeddings=self.embedder.embed([c.text for c in chunks]),
        )

    def count(self) -> int:
        return self.col.count()

    def search(self, query: str, k: int = 4) -> list[Hit]:
        res = self.col.query(query_embeddings=self.embedder.embed([query]), n_results=k)
        return [
            Hit(d, m["source"], m["section"], dist)
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]
