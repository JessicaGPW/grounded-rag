"""Turn files into clean text documents with a source we can cite."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}


@dataclass(frozen=True)
class Document:
    text: str
    source: str  # path relative to the ingest root, e.g. "tutorial/first-steps.md"
    metadata: dict[str, str | int] = field(default_factory=dict)


_HTML_TAG = re.compile(r"<[^>]+>")
_HEADING_ANCHOR = re.compile(r"\s*\{\s*#[\w\-]+\s*\}\s*$", re.M)  # "# Title { #title }"
_SNIPPET_INCLUDE = re.compile(r"^\{\*.*?\*\}\s*$", re.M)  # "{* ../../docs_src/x.py *}"
_ADMONITION = re.compile(r"^///\s*(\w+)?.*$", re.M)  # mkdocs "/// tip" blocks
_MANY_BLANKS = re.compile(r"\n{3,}")


def clean_markdown(text: str) -> str:
    text = _SNIPPET_INCLUDE.sub("", text)
    text = _HEADING_ANCHOR.sub("", text)
    text = _ADMONITION.sub(lambda m: f"{m.group(1).capitalize()}:" if m.group(1) else "", text)
    text = _HTML_TAG.sub("", text)
    text = text.replace("&apos;", "'").replace("&quot;", '"').replace("&amp;", "&")
    text = text.replace("&lt;", "<").replace("&gt;", ">")
    return _MANY_BLANKS.sub("\n\n", text).strip()


def load_file(path: Path, root: Path) -> list[Document]:
    rel = path.relative_to(root).as_posix()
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return [Document(clean_markdown(path.read_text(encoding="utf-8")), rel, {"kind": "markdown"})]
    if suffix == ".txt":
        return [Document(path.read_text(encoding="utf-8").strip(), rel, {"kind": "text"})]
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        docs = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(Document(text, rel, {"kind": "pdf", "page": number}))
        return docs
    raise ValueError(f"Unsupported file type: {path}")


def load_folder(root: Path) -> list[Document]:
    root = root.resolve()
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED and path.name != "SOURCE.txt":
            docs.extend(d for d in load_file(path, root) if d.text)
    return docs
