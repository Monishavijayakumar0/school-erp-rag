"""Embedding backends: Gemini (online) or a deterministic hashing model (offline/tests)."""
from __future__ import annotations

import hashlib
import math
import os
import re

import numpy as np

DIM = 4096
STOP = {"the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are", "be", "can", "i", "my", "how", "do", "what", "does", "it", "by", "with", "at", "as", "this", "that"}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if t not in STOP]


def _hash(token: str) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16)


class HashingEmbedder:
    """Bag-of-words + bigram hashing vectors. No network, fully deterministic."""

    name = "offline-hashing"
    max_distance = 0.80  # tuned on the sample data (hashing vectors are sparse)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = []
        for t in texts:
            v = np.zeros(DIM)
            toks = tokenize(t)
            grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for g in grams:
                h = _hash(g)
                v[h % DIM] += 1.0
            n = math.sqrt(float((v * v).sum())) or 1.0
            vecs.append((v / n).tolist())
        return vecs


class GeminiEmbedder:
    name = "gemini"
    # Not tuned: unrelated text still has moderate cosine distance with dense embeddings,
    # so out-of-scope questions are refused by the prompt ("I don't know ...") instead.
    max_distance = 1.0

    def __init__(self, model: str | None = None):
        from google import genai

        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = model or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 50):
            res = self.client.models.embed_content(model=self.model, contents=texts[i : i + 50])
            out.extend(e.values for e in res.embeddings)
        return out


def get_embedder(offline: bool = False):
    if offline or not os.getenv("GEMINI_API_KEY"):
        return HashingEmbedder()
    return GeminiEmbedder()
