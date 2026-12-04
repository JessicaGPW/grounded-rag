# grounded-rag

Ask questions over a pile of docs and get answers **with sources**. When the docs don't cover the question, the app says **"I don't know"** instead of guessing. Every change is measured against an **eval set** that exists from day 1.

Built in public by [Jessica Baptista](https://www.linkedin.com/in/baptistajessica). Demo corpus: the [FastAPI tutorial docs](https://github.com/fastapi/fastapi) (MIT).

## Status

Day 1 of the build. What works today:

- [x] Ingestion of `.md`, `.txt` and `.pdf` into section-aware chunks (headings are kept as context, headings inside code blocks are ignored)
- [x] Local embeddings (no API key) and a persistent vector store
- [x] `POST /search` and `POST /ask` with sources, plus `GET /health`
- [x] "I don't know" below a similarity threshold
- [x] Golden set of 40 questions (32 answerable + 8 out of scope) with a tune/test split, an eval runner and threshold calibration
- [x] Tests and CI (lint, strict typing, tests, dependency audit, evals on the default embedder)
- [x] Hardened Docker image and Compose file (offline API, non-root, read-only), tested end to end in CI
- [ ] LLM-generated answers with citations (code and offline tests are in place; not yet run against the real API)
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

- **Answerers.** `none` (default) returns the best passage verbatim with its source, so the whole pipeline runs without any key. `anthropic` asks Claude to answer *only* from the numbered passages and cite them. Only the passages it cites are returned as sources, and an answer without a valid citation is replaced by "I don't know".
- **Embedders.** `fastembed` runs `BAAI/bge-small-en-v1.5` locally (ONNX, CPU) and is what CI evaluates. `hash` is a dependency-free lexical baseline used by the unit tests and as a point of comparison.
- **The threshold** (`RAG_MIN_SCORE`) is the main knob between "answers too much" and "refuses too much", so it is set per embedder and calibrated with the evals, not by feel.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/fetch_fastapi_docs.py          # 51 tutorial pages + the code they include (pinned release)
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

onnxruntime (used by fastembed) can send usage telemetry to Microsoft. The app turns it off with `ORT_DISABLE_TELEMETRY=1` unless you set that variable yourself. Chroma's telemetry is off too.

## Run with Docker

Requires Docker with Compose. No Python or uv needed on your machine.

```bash
docker compose run --rm ingest    # downloads the corpus and builds the index (once)
docker compose up -d api          # API + interactive docs at http://localhost:8000/docs
docker compose down               # stop (the index is kept in a named volume)
```

- The embedding model is baked into the image, so the API runs without internet access. CI runs the evals inside the image with `--network none`.
- The container runs as a non-root user, with a read-only filesystem, all Linux capabilities dropped and `no-new-privileges`. Only the index volume and `/tmp` are writable.
- The port is published on `127.0.0.1` only, so other machines on your network cannot reach it.
- Base images are pinned by digest and dependencies are installed from `uv.lock`, which checks every package hash.
- To answer with Claude, put `RAG_LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in a `.env` file next to `compose.yaml`. The extra is already in the image. `.env` is never copied into the image.
- The image is about 1 GB. Most of it is onnxruntime, the model and chromadb's dependencies (its Kubernetes client alone is ~120 MB, unused here but required by the package).

## Evals

```bash
uv run python evals/run_evals.py               # score with the configured threshold
uv run python evals/run_evals.py --calibrate   # choose the threshold on "tune", report it on "test"
```

[`evals/golden_set.jsonl`](evals/golden_set.jsonl) has 40 questions written from the docs, each with the source that should answer it. Eight are deliberately out of scope (cooking, geography, PyTorch, Kubernetes, MongoDB...) and must get "I don't know". Per question the runner checks:

- **retrieval**: is the expected source in the top-k, and at which rank (hit@1, hit@k, MRR)
- **grounding**: is the answer marked grounded and returned with sources
- **abstention**: does the app refuse out-of-scope questions

The questions are split in half. **tune** (16 answerable + 4 out of scope) is the only half used to choose the threshold. **test** (same mix) is only used to report how that threshold does on questions it never saw. `--calibrate` picks the middle of the widest score gap that passes the most tune questions.

### Results (2026-12-04, k=5, extractive answerer)

| Metric | `fastembed`, test split | `fastembed`, all 40 | `hash`, all 40 |
|---|---|---|---|
| Threshold (calibrated on tune) | 0.677 | 0.677 | 0.2042 |
| hit@1 | 0.875 | 0.844 | 0.719 |
| hit@5 | 1.000 | 1.000 | 0.938 |
| MRR | 0.927 | 0.911 | 0.814 |
| Answered with source | 1.000 | 1.000 | 0.938 |
| Abstained when out of scope | 1.000 | 1.000 | 0.875 |

Honest notes:

- The margin on the test split is small on the refusal side: the closest out-of-scope question (Kubernetes) scored 0.664, just under the 0.677 threshold, while the weakest answerable one scored 0.742. One more near-miss question could flip it.
- The FastAPI docs pull their code examples from separate files (`{* docs_src/... *}`). The loader now inlines them. That helped `fastembed` (hit@1 0.833 → 0.889 and hit@5 0.944 → 1.0 on the first 20 questions) and hurt `hash`, whose word counts get noisy with code. CI evaluates `fastembed`, the default.
- Before this, the `hash` threshold (0.15) had been tuned on the same 20 questions it was scored on, and `fastembed` had never been calibrated. With 0.5 it answered the PyTorch question; the calibrated value refuses it.
- With the first threshold I tried on day 1 (0.35), retrieval was already at hit@5 = 1.0, but only 6 of 18 answerable questions were answered. The pipeline found the right page and then refused to use it. That is exactly the kind of regression that vibe-checking three questions would miss.

Full results: [`evals/results/`](evals/results/) (the day 1 baseline is kept for comparison).

## Project layout

```
src/grounded_rag/
  config.py        settings (env vars, .env)
  ingest/          loaders (md/txt/pdf) and section-aware chunker
  embeddings.py    fastembed + hashing baseline behind one interface
  store.py         Chroma collection with cosine similarity
  answer.py        extractive and Claude answerers, "I don't know" rule
  pipeline.py      ingest / search / ask
  evaluation.py    golden set scoring and threshold calibration
  api.py           FastAPI app
  cli.py           grounded-rag ingest | ask
evals/             golden set, runner, results
scripts/           corpus download
tests/             unit + API tests (offline: hashing embedder, fake Claude client)
```

## License

MIT. The demo corpus is downloaded at runtime from FastAPI (MIT, © Sebastián Ramírez) and is not stored in this repository.
