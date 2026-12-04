"""Run the golden set against the current index.

Usage:
  uv run python evals/run_evals.py                 # score with the configured threshold
  uv run python evals/run_evals.py --calibrate     # choose the threshold on `tune`, report on `test`

Options: --k 5, --out evals/results/latest.json, --min-pass-rate 0.9 (exit 1 below it, for CI).
What is checked per question is described in src/grounded_rag/evaluation.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from grounded_rag.config import get_settings
from grounded_rag.evaluation import SPLITS, at_threshold, calibrate, load_golden, score, summarize
from grounded_rag.pipeline import RagPipeline


def print_summaries(summaries: dict[str, dict[str, Any]]) -> None:
    keys = list(summaries["all"])
    print(f"{'':>28}  " + "  ".join(f"{name:>6}" for name in summaries))
    for key in keys:
        print(f"{key:>28}: " + "  ".join(f"{s[key]:>6}" for s in summaries.values()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path, default=Path("evals/golden_set.jsonl"))
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("evals/results/latest.json"))
    parser.add_argument("--min-pass-rate", type=float, default=None, help="exit 1 if below (for CI)")
    parser.add_argument(
        "--calibrate", action="store_true", help="choose the threshold on the tune split, report on test"
    )
    args = parser.parse_args()

    settings = get_settings()
    pipeline = RagPipeline(settings)
    if pipeline.store.count() == 0:
        print("Index is empty. Run: uv run grounded-rag ingest data/raw/fastapi --reset", file=sys.stderr)
        return 2

    k = args.k or settings.top_k
    threshold = settings.effective_min_score
    rows = score(pipeline, load_golden(args.golden), k)
    report: dict[str, Any] = {}
    if args.calibrate:
        cal = calibrate(rows)
        threshold = cal.threshold
        rows = at_threshold(rows, threshold)
        report["calibration"] = {
            "threshold": cal.threshold,
            "range": [round(cal.low, 4), round(cal.high, 4)],
            "tune_pass_rate": cal.tune_pass_rate,
            "previous_threshold": settings.effective_min_score,
        }

    summaries = {"all": summarize(rows, k)}
    for split in SPLITS:
        summaries[split] = summarize([r for r in rows if r["split"] == split], k)
    report["summary"] = summaries
    report["config"] = {
        "embedder": settings.embedder,
        "embedding_model": settings.embedding_model if settings.embedder == "fastembed" else None,
        "llm_provider": settings.llm_provider,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "min_score": threshold,
    }
    report["rows"] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for row in rows:
        mark = "PASS" if row["pass"] else "FAIL"
        score_text = f"{row['top_score']:.4f}" if row["top_score"] is not None else "-"
        where = f"{row['id']}  {row['split']:<4}  rank={row['rank']}  score={score_text}"
        print(f"{mark}  {where}  {row['question']}")
    print()
    if args.calibrate:
        c = report["calibration"]
        print(f"Calibrated threshold: {c['threshold']} (same tune result anywhere in {c['range']})")
        print(f"Configured threshold was {c['previous_threshold']}. Set RAG_MIN_SCORE or update config.py.\n")
    print_summaries(summaries)

    if args.min_pass_rate is not None and summaries["all"]["pass_rate"] < args.min_pass_rate:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
