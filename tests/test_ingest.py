from grounded_rag.ingest.chunker import chunk_document
from grounded_rag.ingest.loaders import Document, clean_markdown, load_folder, select_lines


def test_clean_markdown_removes_mkdocs_noise():
    raw = "# Title { #title }\n\n{* ../../docs_src/x.py *}\n\n/// tip\n\nUse <b>this</b> &amp; that.\n\n///"
    cleaned = clean_markdown(raw)
    assert cleaned.startswith("# Title")
    assert "{ #title }" not in cleaned and "docs_src" not in cleaned and "<b>" not in cleaned
    assert "Tip:" in cleaned and "this & that" in cleaned


def test_select_lines_handles_ranges_singles_and_open_ends():
    code = "\n".join(f"line{i}" for i in range(1, 11))
    assert select_lines(code, "2:3,5") == "line2\nline3\nline5"
    assert select_lines(code, "9:") == "line9\nline10"


def test_snippet_includes_are_replaced_by_the_code(tmp_path):
    src = tmp_path / "docs_src" / "app"
    src.mkdir(parents=True)
    (src / "main.py").write_text("import x\n\ndef read():\n    raise HTTPException(404)\n", encoding="utf-8")
    raw = '{* ../../docs_src/app/main.py ln[3:4] hl[4] title["app/main.py"] *}'
    cleaned = clean_markdown(raw, tmp_path / "docs_src")
    assert cleaned == "app/main.py:\n\n```python\ndef read():\n    raise HTTPException(404)\n```"


def test_missing_or_escaping_includes_are_dropped(tmp_path):
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "secret.py").write_text("TOKEN = 1", encoding="utf-8")
    raw = "A\n\n{* ../../docs_src/missing.py *}\n\n{* ../../docs_src/../secret.py *}\n\nB"
    assert clean_markdown(raw, tmp_path / "docs_src") == "A\n\nB"


def test_load_folder_inlines_code_and_does_not_index_docs_src(tmp_path):
    (tmp_path / "docs_src").mkdir()
    (tmp_path / "docs_src" / "a.py").write_text("print('hi')", encoding="utf-8")
    (tmp_path / "docs_src" / "notes.md").write_text("# Not a page", encoding="utf-8")
    (tmp_path / "page.md").write_text("# Page\n\n{* ../docs_src/a.py *}", encoding="utf-8")
    docs = load_folder(tmp_path)
    assert [d.source for d in docs] == ["page.md"]
    assert "print('hi')" in docs[0].text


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
