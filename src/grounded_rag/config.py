from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    data_dir: Path = Path("data")
    collection: str = "docs"

    # "fastembed" runs a small local embedding model (downloaded once from Hugging Face).
    # "hash" is a dependency-free lexical fallback used in tests and offline environments.
    embedder: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    chunk_size: int = 1200  # characters
    chunk_overlap: int = 150
    top_k: int = 5
    # Below this similarity the app says "I don't know". None = per-embedder default.
    # Calibrate it with the eval set: it is the main knob between "answers too much" and "refuses too much".
    min_score: float | None = None

    # "none" answers with the retrieved passages only (no API key needed).
    llm_provider: Literal["none", "anthropic"] = "none"
    anthropic_model: str = "claude-sonnet-5-5"
    max_answer_tokens: int = 700

    @property
    def effective_min_score(self) -> float:
        if self.min_score is not None:
            return self.min_score
        # Both chosen with `evals/run_evals.py --calibrate` on the tune split of the FastAPI
        # golden set and checked on the test split (see evals/results). Recalibrate after
        # changing the corpus, the chunking or the embedding model.
        return {"hash": 0.2042, "fastembed": 0.677}[self.embedder]

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache
def get_settings() -> Settings:
    return Settings()
