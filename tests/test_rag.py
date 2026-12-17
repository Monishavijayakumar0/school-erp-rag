from pathlib import Path

import pytest

from rag.chunking import chunk_document, split_sections, window
from rag.embeddings import HashingEmbedder
from rag.llm import NO_ANSWER, build_prompt
from rag.pipeline import RagPipeline

DATA = Path(__file__).resolve().parent.parent / "data"


def test_split_sections():
    s = split_sections("# T\n\n## A\none two\n\n## B\nthree")
    assert [h for h, _ in s] == ["A", "B"]


def test_window_overlap():
    w = window(list("abcdefghij"), 4, 1)
    assert w[0] == list("abcd") and w[1][0] == "d"
    assert w[-1][-1] == "j"


def test_window_rejects_bad_overlap():
    with pytest.raises(ValueError):
        window(["a"], 3, 3)


def test_chunks_carry_metadata():
    chunks = chunk_document(DATA / "fees.md")
    assert chunks and all(c.source == "fees.md" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.embed(["reset password"])[0], e.embed(["reset password"])[0]
    assert a == b
    assert abs(sum(x * x for x in a) - 1) < 1e-6


@pytest.fixture(scope="module")
def rag():
    r = RagPipeline(db_path=None, offline=True)
    r.ingest(DATA)
    return r


def test_retrieves_right_document(rag):
    assert rag.store.search("how do I reset my password", 2)[0].source == "accounts.md"
    assert rag.store.search("late fee percentage", 2)[0].source == "fees.md"


def test_refuses_out_of_scope(rag):
    ans = rag.ask("How do I bake a chocolate cake?")
    assert ans.text == NO_ANSWER and ans.sources == []


def test_prompt_is_grounded(rag):
    hits = rag.store.search("pass mark", 2)
    p = build_prompt("What is the pass mark?", hits)
    assert "ONLY from the numbered context" in p and "[1]" in p
