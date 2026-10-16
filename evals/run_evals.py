"""Run the golden set against the current index.

Checks per question:
- retrieval: is the expected source in the top-k? at which rank?
- abstention: for out-of-scope questions, does the app say "I don't know"?
- grounding (answerable questions): does the answer come with a source and is it marked grounded?

Usage: uv run python evals/run_evals.py [--k 5] [--out evals/results/latest.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from grounded_rag.config import get_settings
from grounded_rag.pipeline import RagPipeline


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(pipeline: RagPipeline, golden: list[dict], k: int) -> dict:
    rows = []
    for item in golden:
        hits = pipeline.search(item["question"], k)
        answer = pipeline.answerer.answer(item["question"], hits)
        sources = [h.source for h in hits]
        expected = item["expected_source"]
        rank = sources.index(expected) + 1 if expected in sources else None
        row = {
            "id": item["id"],
            "question": item["question"],
            "expected_source": expected,
            "rank": rank,
            "top_score": hits[0].score if hits else None,
            "grounded": answer.grounded,
        }
        if expected is None:
            row["pass"] = not answer.grounded  # must abstain
        else:
            row["pass"] = rank is not None and answer.grounded
        rows.append(row)

    answerable = [r for r in rows if r["expected_source"]]
    out_of_scope = [r for r in rows if not r["expected_source"]]
    n = len(answerable) or 1
    summary = {
        "questions": len(rows),
        "k": k,
        "hit@1": round(sum(r["rank"] == 1 for r in answerable) / n, 3),
        f"hit@{k}": round(sum(r["rank"] is not None for r in answerable) / n, 3),
        "mrr": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / n, 3),
        "answered_with_source": round(sum(r["grounded"] for r in answerable) / n, 3),
        "abstained_when_out_of_scope": round(
            sum(not r["grounded"] for r in out_of_scope) / (len(out_of_scope) or 1), 3
        ),
        "pass_rate": round(sum(r["pass"] for r in rows) / len(rows), 3),
    }
    return {"summary": summary, "rows": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path, default=Path("evals/golden_set.jsonl"))
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("evals/results/latest.json"))
    parser.add_argument("--min-pass-rate", type=float, default=None, help="exit 1 if below (for CI)")
    args = parser.parse_args()

    settings = get_settings()
    pipeline = RagPipeline(settings)
    if pipeline.store.count() == 0:
        print("Index is empty. Run: uv run grounded-rag ingest data/raw/fastapi --reset", file=sys.stderr)
        return 2

    report = evaluate(pipeline, load_golden(args.golden), args.k or settings.top_k)
    report["config"] = {
        "embedder": settings.embedder,
        "embedding_model": settings.embedding_model if settings.embedder == "fastembed" else None,
        "llm_provider": settings.llm_provider,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "min_score": settings.effective_min_score,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for row in report["rows"]:
        mark = "PASS" if row["pass"] else "FAIL"
        print(f"{mark}  {row['id']}  rank={row['rank']}  score={row['top_score']}  {row['question']}")
    print()
    for key, value in report["summary"].items():
        print(f"{key:>28}: {value}")

    if args.min_pass_rate is not None and report["summary"]["pass_rate"] < args.min_pass_rate:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
