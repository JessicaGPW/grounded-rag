"""Turn files into clean text documents with a source we can cite."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}

# Code files referenced by mkdocs snippet includes ("{* ../../docs_src/x.py *}") are stored in this
# folder inside the ingest root. They are inlined into the pages that cite them, not indexed alone.
INCLUDES_DIR = "docs_src"


@dataclass(frozen=True)
class Document:
    text: str
    source: str  # path relative to the ingest root, e.g. "tutorial/first-steps.md"
    metadata: dict[str, str | int] = field(default_factory=dict)


_HTML_TAG = re.compile(r"<[^>]+>")
_HEADING_ANCHOR = re.compile(r"\s*\{\s*#[\w\-]+\s*\}\s*$", re.M)  # "# Title { #title }"
_SNIPPET_INCLUDE = re.compile(r"^\{\*\s*(\S+)(.*?)\*\}\s*$", re.M)  # "{* ../../docs_src/x.py ln[1:9] *}"
_SNIPPET_LINES = re.compile(r"\bln\[([\d:,\s]+)\]")
_SNIPPET_TITLE = re.compile(r'\btitle\["([^"]*)"\]')
_ADMONITION = re.compile(r"^///\s*(\w+)?.*$", re.M)  # mkdocs "/// tip" blocks
_MANY_BLANKS = re.compile(r"\n{3,}")


def select_lines(code: str, spec: str) -> str:
    """Apply an mkdocs line selection such as `1:9,12` (1-based, inclusive; `5:` means to the end)."""
    lines = code.splitlines()
    picked: list[str] = []
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if ":" in part:
            start, end = part.split(":", 1)
            first, last = int(start or 1), int(end) if end else len(lines)
        else:
            first = last = int(part)
        picked.extend(lines[first - 1 : last])
    return "\n".join(picked)


def resolve_include(target: str, options: str, includes_root: Path | None) -> str:
    """Return the code a snippet include points to, or "" when the file is not available."""
    if includes_root is None:
        return ""
    target = target.replace("\\", "/")
    marker = f"{INCLUDES_DIR}/"
    if marker not in target:
        return ""
    base = includes_root.resolve()
    path = (base / target[target.index(marker) + len(marker) :]).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        return ""
    code = path.read_text(encoding="utf-8")
    if lines := _SNIPPET_LINES.search(options):
        code = select_lines(code, lines.group(1))
    title = _SNIPPET_TITLE.search(options)
    caption = f"{title.group(1)}:\n\n" if title else ""
    return f"{caption}```python\n{code.strip()}\n```"


def clean_markdown(text: str, includes_root: Path | None = None) -> str:
    text = _SNIPPET_INCLUDE.sub(lambda m: resolve_include(m.group(1), m.group(2), includes_root), text)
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
        includes = root / INCLUDES_DIR
        text = clean_markdown(path.read_text(encoding="utf-8"), includes if includes.is_dir() else None)
        return [Document(text, rel, {"kind": "markdown"})]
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
        if path.relative_to(root).parts[0] == INCLUDES_DIR:
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED and path.name != "SOURCE.txt":
            docs.extend(d for d in load_file(path, root) if d.text)
    return docs
