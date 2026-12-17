"""Command line interface: python -m rag.cli ingest | ask "..." | chat"""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import RagPipeline

DATA = Path(__file__).resolve().parent.parent / "data"


def show(ans) -> None:
    print(f"\n{ans.text}\n")
    for i, h in enumerate(ans.sources, 1):
        print(f"  [{i}] {h.source} / {h.section}  (distance {h.distance:.2f})")
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="School ERP help-desk RAG assistant")
    p.add_argument("command", choices=["ingest", "ask", "chat"])
    p.add_argument("question", nargs="?")
    p.add_argument("--offline", action="store_true", help="use offline embeddings/answers (no API key)")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("-k", type=int, default=4)
    a = p.parse_args()

    rag = RagPipeline(offline=a.offline)
    print(f"[embedder={rag.embedder.name}, llm={rag.llm.name}]")
    if a.command == "ingest":
        print(f"Indexed {rag.ingest(Path(a.data))} chunks.")
    elif rag.store.count() == 0:
        print(f"Index empty, indexing {rag.ingest(Path(a.data))} chunks first...")
    if a.command == "ask":
        if not a.question:
            p.error("ask needs a question")
        show(rag.ask(a.question, a.k))
    elif a.command == "chat":
        print("Type a question, or 'quit'.")
        while (q := input("> ").strip()).lower() not in {"quit", "exit"}:
            if q:
                show(rag.ask(q, a.k))


if __name__ == "__main__":
    main()
