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
    anthropic_model: str = "claude-sonnet-4-5"
    max_answer_tokens: int = 700

    @property
    def effective_min_score(self) -> float:
        if self.min_score is not None:
            return self.min_score
        # hash: calibrated on the FastAPI golden set (see evals/results).
        # fastembed: a starting point, not calibrated yet.
        return {"hash": 0.15, "fastembed": 0.5}[self.embedder]

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache
def get_settings() -> Settings:
    return Settings()
