"""Vector store on top of a persistent Chroma collection (cosine distance)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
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
        indexed_with = (self._collection.metadata or {}).get("embedder", "")
        if embedder_name and indexed_with and indexed_with != embedder_name and self.count():
            raise RuntimeError(
                f"Index was built with embedder '{indexed_with}' but the app is using '{embedder_name}'. "
                "Re-run ingest with --reset."
            )

    def _open(self):
        return self._client.get_or_create_collection(
            name=self._name,
            embedding_function=None,  # we always pass our own vectors
            metadata={"hnsw:space": "cosine", "embedder": self._embedder_name or "unknown"},
        )

    def reset(self) -> None:
        if self._name in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(self._name)
        self._collection = self._open()

    def count(self) -> int:
        return self._collection.count()

    def add(self, chunks: list[Chunk], batch_size: int = 64) -> int:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=self._embedder.embed_documents([c.text for c in batch]),
                metadatas=[{"source": c.source, "section": c.section, **c.metadata} for c in batch],
            )
        return len(chunks)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for id_, text, meta, dist in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            page = meta.get("page")
            hits.append(
                Hit(
                    id=id_,
                    text=text,
                    source=str(meta.get("source", "")),
                    section=str(meta.get("section", "")),
                    score=round(1.0 - float(dist), 4),
                    page=int(page) if page is not None else None,
                )
            )
        return hits
