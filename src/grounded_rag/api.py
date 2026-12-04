"""HTTP API. Run with: uv run fastapi dev src/grounded_rag/api.py"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from grounded_rag import __version__
from grounded_rag.config import get_settings
from grounded_rag.pipeline import RagPipeline
from grounded_rag.store import Hit

app = FastAPI(
    title="grounded-rag",
    version=__version__,
    summary="Answers over your docs, with sources. Says 'I don't know' instead of guessing.",
)


@lru_cache
def get_pipeline() -> RagPipeline:
    return RagPipeline(get_settings())


Pipeline = Annotated[RagPipeline, Depends(get_pipeline)]


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int | None = Field(default=None, ge=1, le=20)


class Source(BaseModel):
    source: str
    section: str
    page: int | None
    score: float
    text: str


class SearchResponse(BaseModel):
    results: list[Source]


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    sources: list[Source]


def _sources(hits: list[Hit]) -> list[Source]:
    return [Source(source=h.source, section=h.section, page=h.page, score=h.score, text=h.text) for h in hits]


@app.get("/health")
def health(pipeline: Pipeline) -> dict[str, object]:
    s = pipeline.settings
    return {
        "status": "ok",
        "version": __version__,
        "chunks_indexed": pipeline.store.count(),
        "embedder": s.embedder,
        "llm_provider": s.llm_provider,
    }


@app.post("/search")
def search(query: Query, pipeline: Pipeline) -> SearchResponse:
    return SearchResponse(results=_sources(pipeline.search(query.question, query.k)))


@app.post("/ask")
def ask(query: Query, pipeline: Pipeline) -> AskResponse:
    result = pipeline.ask(query.question, query.k)
    return AskResponse(answer=result.answer, grounded=result.grounded, sources=_sources(result.sources))
