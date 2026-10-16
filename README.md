# grounded-rag

Ask questions over a pile of docs and get answers **with sources**. When the docs don't cover the question, the app says **"I don't know"** instead of guessing. Every change is measured against an **eval set** that exists from day 1.

Built in public by [Jessica Baptista](https://www.linkedin.com/in/baptistajessica). Demo corpus: the [FastAPI tutorial docs](https://github.com/fastapi/fastapi) (MIT).

## Status

Day 1 of the build. What works today:

- [x] Ingestion of `.md`, `.txt` and `.pdf` into section-aware chunks (headings are kept as context, headings inside code blocks are ignored)
- [x] Local embeddings (no API key) and a persistent vector store
- [x] `POST /search` and `POST /ask` with sources, plus `GET /health`
- [x] "I don't know" below a similarity threshold
- [x] Golden set of 20 questions (18 answerable + 2 out of scope) and an eval runner
- [x] Tests and CI (lint, tests, evals)
- [ ] LLM-generated answers with citations (code is in place, needs an API key to turn on)
- [ ] Re-ranking step on top of retrieval
- [ ] Agent that can say "I need more context" and search again
- [ ] React + TypeScript front end
- [ ] Deploy + live demo

## How it works

```
docs ──> load + clean ──> chunk by section ──> embed ──> vector store
                                                              │
question ──> embed ──> top-k search ──> score ≥ threshold? ──┤
                                          │ no                │ yes
                                          ▼                   ▼
                                  "I don't know"      answer + sources
```

- **Answerers.** `none` (default) returns the best passage verbatim with its source, so the whole pipeline runs without any key. `anthropic` asks Claude to answer *only* from the numbered passages and cite them.
- **Embedders.** `fastembed` runs `BAAI/bge-small-en-v1.5` locally (ONNX, CPU). `hash` is a dependency-free lexical baseline used in tests and CI so results are reproducible everywhere.
- **The threshold** (`RAG_MIN_SCORE`) is the main knob between "answers too much" and "refuses too much", so it is set per embedder and tuned with the evals, not by feel.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/fetch_fastapi_docs.py          # downloads 51 tutorial pages (pinned release)
uv run grounded-rag ingest data/raw/fastapi --reset
uv run grounded-rag ask "How do I return a 404 when an item does not exist?"
uv run fastapi dev src/grounded_rag/api.py           # API + interactive docs at /docs
```

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How do I mark a path operation as deprecated?"}'
```

Configuration lives in environment variables (see [`.env.example`](.env.example)). To generate answers with Claude, set `RAG_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`, and install the extra: `uv sync --extra anthropic`.

Switching embedders requires re-ingesting with `--reset`; the store refuses to mix vectors from different models.

## Evals

```bash
uv run python evals/run_evals.py
```

[`evals/golden_set.jsonl`](evals/golden_set.jsonl) has 20 questions written from the docs, each with the source that should answer it. Two questions are deliberately out of scope (geography, PyTorch) and must get "I don't know". Per question the runner checks:

- **retrieval**: is the expected source in the top-k, and at which rank (hit@1, hit@k, MRR)
- **grounding**: is the answer marked grounded and returned with sources
- **abstention**: does the app refuse out-of-scope questions

### Baseline (2026-10-16, `hash` embedder, k=5, extractive answerer)

| Metric | Value |
|---|---|
| hit@1 | 0.833 |
| hit@5 | 1.000 |
| MRR | 0.903 |
| Answered with source | 1.000 |
| Abstained when out of scope | 1.000 |

Honest notes on this baseline:

- The threshold for `hash` (0.15) was tuned on this same set, so these numbers are optimistic. The margin is thin: the weakest in-scope question scored 0.158 and the strongest out-of-scope one 0.138. More questions, and a held-out split, come next.
- With the first threshold I tried (0.35), retrieval was already at hit@5 = 1.0, but only 6 of 18 answerable questions were answered. The pipeline found the right page and then refused to use it. That is exactly the kind of regression that vibe-checking three questions would miss.
- The FastAPI docs pull code examples from separate files (`{* docs_src/... *}`). The loader drops those includes for now, so chunks contain the explanations but not the code.
- The `fastembed` threshold (0.5) is a starting point and has not been calibrated yet.

Full results: [`evals/results/`](evals/results/).

## Project layout

```
src/grounded_rag/
  config.py        settings (env vars, .env)
  ingest/          loaders (md/txt/pdf) and section-aware chunker
  embeddings.py    fastembed + hashing baseline behind one interface
  store.py         Chroma collection with cosine similarity
  answer.py        extractive and Claude answerers, "I don't know" rule
  pipeline.py      ingest / search / ask
  api.py           FastAPI app
  cli.py           grounded-rag ingest | ask
evals/             golden set, runner, results
scripts/           corpus download
tests/             unit + API tests (offline, hashing embedder)
```

## License

MIT. The demo corpus is downloaded at runtime from FastAPI (MIT, © Sebastián Ramírez) and is not stored in this repository.
