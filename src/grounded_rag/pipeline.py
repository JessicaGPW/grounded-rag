"""Wire settings, embedder, store and answerer together."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from grounded_rag.answer import Answer, Answerer, build_answerer
from grounded_rag.config import Settings
from grounded_rag.embeddings import build_embedder, embedder_id
from grounded_rag.ingest.chunker import chunk_document
from grounded_rag.ingest.loaders import load_folder
from grounded_rag.store import Hit, VectorStore


@dataclass
class IngestReport:
    documents: int
    chunks: int


class RagPipeline:
    def __init__(
        self, settings: Settings, store: VectorStore | None = None, answerer: Answerer | None = None
    ):
        self.settings = settings
        self.store = store or VectorStore(
            settings.chroma_dir,
            settings.collection,
            build_embedder(settings),
            embedder_name=embedder_id(settings),
        )
        self.answerer = answerer or build_answerer(settings)

    def ingest(self, folder: Path, reset: bool = False) -> IngestReport:
        if reset:
            self.store.reset()
        docs = load_folder(folder)
        chunks = [
            c for d in docs for c in chunk_document(d, self.settings.chunk_size, self.settings.chunk_overlap)
        ]
        self.store.add(chunks)
        return IngestReport(documents=len(docs), chunks=len(chunks))

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        return self.store.search(query, k or self.settings.top_k)

    def ask(self, question: str, k: int | None = None) -> Answer:
        return self.answerer.answer(question, self.search(question, k))
