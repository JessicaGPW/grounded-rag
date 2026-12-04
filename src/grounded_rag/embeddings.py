"""Embedding backends behind one small interface."""

from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol

from grounded_rag.config import Settings


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX embedding model via fastembed. No API key, no GPU."""

    def __init__(self, model_name: str) -> None:
        # onnxruntime (under fastembed) can send usage telemetry to Microsoft. Off unless the user opts in.
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        vector: list[float] = next(iter(self._model.query_embed(text))).tolist()
        return vector


_TOKEN = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "use",
        "using",
        "what",
        "when",
        "where",
        "which",
        "with",
        "you",
        "your",
    ]
)


class HashingEmbedder:
    """Deterministic lexical embedding (feature hashing of words and word pairs).

    It needs no model download, so tests and offline runs behave the same everywhere.
    It is a baseline, not a replacement for a semantic model.
    """

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        words = [w for w in _TOKEN.findall(text.lower()) if w not in _STOP]
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        vec = [0.0] * self.dim
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[index] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hash":
        return HashingEmbedder()
    return FastEmbedEmbedder(settings.embedding_model)


def embedder_id(settings: Settings) -> str:
    return "hash" if settings.embedder == "hash" else f"fastembed:{settings.embedding_model}"
