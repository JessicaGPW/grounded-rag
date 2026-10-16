"""Split documents into chunks that keep their heading path.

Markdown is split on headings first, so a chunk never mixes two sections.
Long sections are then cut on paragraph boundaries with a small overlap.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from grounded_rag.ingest.loaders import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    section: str
    metadata: dict[str, str | int]


def _sections(text: str) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs. Headings inside code fences are ignored."""
    path: list[str] = []
    current: list[str] = []
    out: list[tuple[str, str]] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(current).strip()
        if body:
            out.append((" > ".join(path), body))
        current.clear()

    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = path[: level - 1] + [match.group(2)]
            continue
        current.append(line)
    flush()
    return out


def _split_long(body: str, size: int, overlap: int) -> list[str]:
    if len(body) <= size:
        return [body]
    paragraphs = [p for p in body.split("\n\n") if p.strip()]
    pieces: list[str] = []
    buf = ""
    for para in paragraphs:
        while len(para) > size:  # a single giant paragraph (or code block)
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(para[:size])
            para = para[size - overlap :]
        candidate = f"{buf}\n\n{para}" if buf else para
        if len(candidate) <= size:
            buf = candidate
        else:
            pieces.append(buf)
            tail = buf[-overlap:] if overlap else ""
            buf = f"{tail}\n\n{para}".strip() if tail else para
    if buf:
        pieces.append(buf)
    return pieces


def chunk_document(doc: Document, size: int = 1200, overlap: int = 150) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    sections = _sections(doc.text) if doc.metadata.get("kind") == "markdown" else [("", doc.text)]
    chunks: list[Chunk] = []
    for section, body in sections:
        for piece in _split_long(body, size, overlap):
            header = f"{section}\n\n" if section else ""
            text = f"{header}{piece}".strip()
            key = f"{doc.source}|{doc.metadata.get('page', '')}|{len(chunks)}|{text}"
            digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
            chunks.append(Chunk(digest, text, doc.source, section, dict(doc.metadata)))
    return chunks
