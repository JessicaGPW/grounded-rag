import pytest

from grounded_rag.answer import IDK
from grounded_rag.embeddings import HashingEmbedder
from grounded_rag.store import VectorStore


def test_search_returns_the_right_source_first(pipeline):
    hits = pipeline.search("how to allow a frontend on another origin with CORSMiddleware")
    assert hits[0].source == "cors.md"
    assert 0 < hits[0].score <= 1


def test_ask_answers_with_sources(pipeline):
    answer = pipeline.ask("How do I add custom headers to an HTTPException error response?")
    assert answer.grounded
    assert answer.sources[0].source == "errors.md"
    assert "headers" in answer.answer


def test_ask_says_i_dont_know_when_out_of_scope(pipeline):
    answer = pipeline.ask("What is the capital of Australia?")
    assert not answer.grounded
    assert answer.answer == IDK
    assert answer.sources == []


def test_reingest_with_reset_does_not_duplicate(pipeline, docs_dir):
    before = pipeline.store.count()
    pipeline.ingest(docs_dir, reset=True)
    assert pipeline.store.count() == before


def test_store_refuses_a_different_embedder(tmp_path):
    store = VectorStore(tmp_path / "db", "guard", HashingEmbedder(), embedder_name="hash")
    from grounded_rag.ingest.chunker import Chunk

    store.add([Chunk("1", "hello world", "a.md", "", {})])
    with pytest.raises(RuntimeError, match="--reset"):
        VectorStore(tmp_path / "db", "guard", HashingEmbedder(), embedder_name="fastembed:x")
