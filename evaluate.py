"""Measure retrieval quality: does the right document appear in the top-k results?

Usage: python evaluate.py [--offline] [-k 3]
Reports hit rate@k and MRR over data/eval_questions.json, plus out-of-scope refusals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag.pipeline import RagPipeline

ROOT = Path(__file__).parent
OUT_OF_SCOPE = [
    "What is the capital of France?",
    "Who won the cricket world cup?",
    "How do I bake a chocolate cake?",
]


def evaluate(rag: RagPipeline, k: int = 3) -> dict:
    items = json.loads((ROOT / "data" / "eval_questions.json").read_text())
    hits_at_k, rr, misses = 0, 0.0, []
    for it in items:
        sources = [h.source for h in rag.store.search(it["q"], k)]
        if it["source"] in sources:
            hits_at_k += 1
            rr += 1 / (sources.index(it["source"]) + 1)
        else:
            misses.append((it["q"], it["source"], sources))
    refused = sum(1 for q in OUT_OF_SCOPE if not rag.ask(q).sources)
    return {
        "n": len(items),
        "hit_rate": hits_at_k / len(items),
        "mrr": rr / len(items),
        "refused_out_of_scope": f"{refused}/{len(OUT_OF_SCOPE)}",
        "misses": misses,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true")
    p.add_argument("-k", type=int, default=3)
    a = p.parse_args()
    rag = RagPipeline(db_path=None, offline=a.offline)
    rag.ingest(ROOT / "data")
    r = evaluate(rag, a.k)
    print(f"embedder={rag.embedder.name}  questions={r['n']}  k={a.k}")
    print(f"hit rate@{a.k}: {r['hit_rate']:.0%}   MRR: {r['mrr']:.2f}   out-of-scope refused: {r['refused_out_of_scope']}")
    for q, want, got in r["misses"]:
        print(f"  MISS: {q!r} wanted {want}, got {got}")


if __name__ == "__main__":
    main()
