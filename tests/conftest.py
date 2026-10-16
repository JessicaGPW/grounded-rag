from pathlib import Path

import pytest

from grounded_rag.config import Settings
from grounded_rag.embeddings import HashingEmbedder
from grounded_rag.pipeline import RagPipeline
from grounded_rag.store import VectorStore

DOCS = {
    "errors.md": """# Handling Errors

## Use HTTPException

To return an HTTP response with an error to the client, raise `HTTPException` with a
`status_code` such as 404 and a `detail` message like "Item not found".

## Add custom headers

You can pass `headers` to `HTTPException` to add custom headers to the error response.
""",
    "cors.md": """# CORS

## Use CORSMiddleware

Add `CORSMiddleware` to allow a frontend running on another origin to call your API.
List the allowed origins, methods and headers.

```python
# a heading-looking line inside code must not split sections
# Not a heading
app.add_middleware(CORSMiddleware, allow_origins=["https://example.com"])
```
""",
    "notes.txt": "Background tasks run after the response is sent, for example to send an email.",
}


@pytest.fixture
def docs_dir(tmp_path: Path) -> Path:
    for name, text in DOCS.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", embedder="hash", llm_provider="none", chunk_size=400)


@pytest.fixture
def pipeline(settings: Settings, docs_dir: Path) -> RagPipeline:
    store = VectorStore(None, f"test_{id(settings)}", HashingEmbedder(), embedder_name="hash")
    p = RagPipeline(settings, store=store)
    p.ingest(docs_dir, reset=True)
    return p
