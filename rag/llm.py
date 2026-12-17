"""Answer generation: grounded Gemini prompt, or an extractive offline fallback."""
from __future__ import annotations

import os

from .store import Hit

SYSTEM_PROMPT = """You are a help-desk assistant for a School ERP platform.
Answer ONLY from the numbered context passages below.
Rules:
- If the context does not contain the answer, reply exactly: "I don't know based on the available documents."
- Be concise (max 4 sentences) and give steps as a short numbered list when the question asks how to do something.
- Cite the passages you used as [1], [2] after the relevant sentence.
- Never invent policies, dates, fees or screen names."""

NO_ANSWER = "I don't know based on the available documents."


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(f"[{i}] ({h.source} / {h.section})\n{h.text}" for i, h in enumerate(hits, 1))
    return f"{SYSTEM_PROMPT}\n\nContext:\n{ctx}\n\nQuestion: {question}\nAnswer:"


class GeminiLLM:
    name = "gemini"

    def __init__(self, model: str | None = None):
        from google import genai

        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

    def answer(self, question: str, hits: list[Hit]) -> str:
        res = self.client.models.generate_content(
            model=self.model,
            contents=build_prompt(question, hits),
            config={"temperature": 0.1},
        )
        return (res.text or NO_ANSWER).strip()


class ExtractiveLLM:
    """Offline fallback: returns the best passage. Lets the pipeline run without an API key."""

    name = "offline-extractive"

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return NO_ANSWER
        return f"{hits[0].text} [1]"


def get_llm(offline: bool = False):
    if offline or not os.getenv("GEMINI_API_KEY"):
        return ExtractiveLLM()
    return GeminiLLM()
