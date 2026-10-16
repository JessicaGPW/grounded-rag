from grounded_rag.ingest.chunker import chunk_document
from grounded_rag.ingest.loaders import Document, clean_markdown, load_folder


def test_clean_markdown_removes_mkdocs_noise():
    raw = "# Title { #title }\n\n{* ../../docs_src/x.py *}\n\n/// tip\n\nUse <b>this</b> &amp; that.\n\n///"
    cleaned = clean_markdown(raw)
    assert cleaned.startswith("# Title")
    assert "{ #title }" not in cleaned and "docs_src" not in cleaned and "<b>" not in cleaned
    assert "Tip:" in cleaned and "this & that" in cleaned


def test_load_folder_reads_md_and_txt_with_relative_sources(docs_dir):
    docs = load_folder(docs_dir)
    assert sorted(d.source for d in docs) == ["cors.md", "errors.md", "notes.txt"]


def test_chunks_keep_heading_path_and_ignore_headings_in_code():
    text = "# A\n\n## B\n\nbody b\n\n```python\n# not a heading\n```\n\n## C\n\nbody c"
    chunks = chunk_document(Document(text, "x.md", {"kind": "markdown"}), size=200, overlap=20)
    assert [c.section for c in chunks] == ["A > B", "A > C"]
    assert "# not a heading" in chunks[0].text
    assert all(c.text.startswith(c.section) for c in chunks)


def test_long_sections_are_split_with_stable_ids():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    doc = Document(body, "long.txt", {"kind": "text"})
    first = chunk_document(doc, size=300, overlap=50)
    second = chunk_document(doc, size=300, overlap=50)
    assert len(first) > 1
    assert all(len(c.text) <= 300 for c in first)
    assert [c.id for c in first] == [c.id for c in second]
