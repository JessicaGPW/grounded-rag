"""Build a grounded answer from retrieved passages.

Rules for every answerer:
- Only use the retrieved passages.
- Always return the sources that back the answer.
- If retrieval is weak or empty, say "I don't know" instead of guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from grounded_rag.config import Settings
from grounded_rag.store import Hit

IDK = "I don't know based on the indexed documents."


@dataclass(frozen=True)
class Answer:
    answer: str
    sources: list[Hit]
    grounded: bool  # False when the app declined to answer


class Answerer(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> Answer: ...


def _relevant(hits: list[Hit], min_score: float) -> list[Hit]:
    return [h for h in hits if h.score >= min_score]


class ExtractiveAnswerer:
    """No LLM: return the best passage verbatim, with its source. Works without an API key."""

    def __init__(self, min_score: float) -> None:
        self.min_score = min_score

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        relevant = _relevant(hits, self.min_score)
        if not relevant:
            return Answer(IDK, [], grounded=False)
        best = relevant[0]
        return Answer(f"From {best.source}:\n\n{best.text}", relevant, grounded=True)


SYSTEM_PROMPT = """You answer questions using ONLY the numbered passages provided.
Cite every claim with the passage number in square brackets, like [1] or [2][3].
If the passages do not contain the answer, reply exactly: I don't know based on the indexed documents.
Be concise. Do not use outside knowledge."""


def format_passages(hits: list[Hit]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        where = hit.source + (f" (page {hit.page})" if hit.page else "")
        blocks.append(f"[{i}] {where}\n{hit.text}")
    return "\n\n".join(blocks)


class AnthropicAnswerer:
    """Generate the answer with Claude. Needs ANTHROPIC_API_KEY in the environment."""

    def __init__(self, model: str, max_tokens: int, min_score: float, client: Any = None) -> None:
        if client is None:  # tests pass a fake client, so they need neither the extra nor a key
            from anthropic import Anthropic

            client = Anthropic()
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self.min_score = min_score

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        relevant = _relevant(hits, self.min_score)
        if not relevant:
            return Answer(IDK, [], grounded=False)
        message = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Passages:\n\n{format_passages(relevant)}\n\nQuestion: {question}",
                }
            ],
        )
        text = "".join(block.text for block in message.content if block.type == "text").strip()
        if text.startswith("I don't know"):
            return Answer(IDK, [], grounded=False)
        cited = cited_passages(text, relevant)
        if not cited:  # an answer that cites nothing cannot be traced back to the docs
            return Answer(IDK, [], grounded=False)
        return Answer(text, cited, grounded=True)


_CITATION = re.compile(r"\[(\d+)\]")


def cited_passages(text: str, hits: list[Hit]) -> list[Hit]:
    """Return the passages cited as [n], in order of first citation. Invalid numbers are ignored."""
    numbers = dict.fromkeys(int(n) for n in _CITATION.findall(text))
    return [hits[n - 1] for n in numbers if 1 <= n <= len(hits)]


def build_answerer(settings: Settings) -> Answerer:
    if settings.llm_provider == "anthropic":
        return AnthropicAnswerer(
            settings.anthropic_model, settings.max_answer_tokens, settings.effective_min_score
        )
    return ExtractiveAnswerer(settings.effective_min_score)
