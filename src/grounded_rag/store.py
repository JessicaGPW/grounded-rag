"""Vector store on top of a persistent Chroma collection (cosine distance)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings

from grounded_rag.embeddings import Embedder
from grounded_rag.ingest.chunker import Chunk


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    source: str
    section: str
    score: float  # cosine similarity, higher is better
    page: int | None = None


class VectorStore:
    def __init__(
        self, path: Path | None, collection: str, embedder: Embedder, embedder_name: str = ""
    ) -> None:
        settings = ChromaSettings(anonymized_telemetry=False)
        if path is None:
            self._client = chromadb.EphemeralClient(settings=settings)
        else:
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path), settings=settings)
        self._name = collection
        self._embedder = embedder
        self._embedder_name = embedder_name
        self._collection = self._open()
        # Vectors from two models are not comparable. The check runs on add/search, not here,
        # so `ingest --reset` can still open a store built with another embedder and rebuild it.
        indexed_with = str((self._collection.metadata or {}).get("embedder", ""))
        self._mismatch = ""
        if embedder_name and indexed_with and indexed_with != embedder_name and self.count():
            self._mismatch = (
                f"Index was built with embedder '{indexed_with}' but the app is using '{embedder_name}'. "
                "Re-run ingest with --reset."
            )

    def _check_embedder(self) -> None:
        if self._mismatch:
            raise RuntimeError(self._mismatch)

    def _open(self) -> Collection:
        return self._client.get_or_create_collection(
            name=self._name,
            embedding_function=None,  # we always pass our own vectors
            metadata={"hnsw:space": "cosine", "embedder": self._embedder_name or "unknown"},
        )

    def reset(self) -> None:
        if self._name in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(self._name)
        self._collection = self._open()
        self._mismatch = ""

    def count(self) -> int:
        return int(self._collection.count())

    def add(self, chunks: list[Chunk], batch_size: int = 64) -> int:
        self._check_embedder()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors: list[Sequence[float]] = list(self._embedder.embed_documents([c.text for c in batch]))
            self._collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=vectors,
                metadatas=[{"source": c.source, "section": c.section, **c.metadata} for c in batch],
            )
        return len(chunks)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        self._check_embedder()
        if self.count() == 0:
            return []
        query_vector: list[Sequence[float]] = [self._embedder.embed_query(query)]
        result = self._collection.query(
            query_embeddings=query_vector,
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        documents, metadatas, distances = result["documents"], result["metadatas"], result["distances"]
        if documents is None or metadatas is None or distances is None:  # all three were requested above
            raise RuntimeError("Chroma did not return the requested fields")
        hits = []
        for id_, text, meta, dist in zip(
            result["ids"][0], documents[0], metadatas[0], distances[0], strict=True
        ):
            page = meta.get("page")
            hits.append(
                Hit(
                    id=id_,
                    text=text,
                    source=str(meta.get("source", "")),
                    section=str(meta.get("section", "")),
                    score=round(1.0 - float(dist), 4),
                    page=page if isinstance(page, int) else None,
                )
            )
        return hits
