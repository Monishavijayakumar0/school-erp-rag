"""End-to-end RAG pipeline: ingest -> retrieve -> answer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_folder
from .embeddings import get_embedder
from .llm import NO_ANSWER, get_llm
from .store import Hit, VectorStore


@dataclass
class Answer:
    text: str
    sources: list[Hit]


class RagPipeline:
    def __init__(self, db_path: str | None = "chroma_db", offline: bool = False):
        self.embedder = get_embedder(offline)
        self.llm = get_llm(offline)
        self.store = VectorStore(db_path, self.embedder)

    def ingest(self, folder: Path, rebuild: bool = True) -> int:
        if rebuild:
            self.store.reset()
        chunks = chunk_folder(folder)
        self.store.add(chunks)
        return len(chunks)

    def ask(self, question: str, k: int = 4) -> Answer:
        hits = self.store.search(question, k)
        if not hits or hits[0].distance > self.embedder.max_distance:
            return Answer(NO_ANSWER, [])
        return Answer(self.llm.answer(question, hits), hits)
