"""Score the golden set and calibrate the "I don't know" threshold.

Every golden question has a `split`: `tune` questions may be used to choose settings
(like the threshold), `test` questions may only be used to report how those settings do.
Choosing the threshold on the same questions you report would make the numbers look
better than they are.

Checks per question:
- retrieval: is the expected source in the top-k? at which rank?
- abstention: for out-of-scope questions, does the app say "I don't know"?
- grounding (answerable questions): does the answer come with a source and is it marked grounded?
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from grounded_rag.pipeline import RagPipeline

Row = dict[str, Any]
SPLITS = ("tune", "test")


def load_golden(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _passes(row: Row) -> bool:
    if row["expected_source"] is None:
        return not row["grounded"]  # must abstain
    return row["rank"] is not None and row["grounded"]


def score(pipeline: RagPipeline, golden: list[Row], k: int) -> list[Row]:
    rows = []
    for item in golden:
        hits = pipeline.search(item["question"], k)
        answer = pipeline.answerer.answer(item["question"], hits)
        sources = [h.source for h in hits]
        expected = item["expected_source"]
        row = {
            "id": item["id"],
            "split": item.get("split", "test"),
            "question": item["question"],
            "expected_source": expected,
            "rank": sources.index(expected) + 1 if expected in sources else None,
            "top_score": hits[0].score if hits else None,
            "grounded": answer.grounded,
        }
        row["pass"] = _passes(row)
        rows.append(row)
    return rows


def summarize(rows: list[Row], k: int) -> dict[str, float | int]:
    answerable = [r for r in rows if r["expected_source"]]
    out_of_scope = [r for r in rows if not r["expected_source"]]
    n = len(answerable) or 1
    return {
        "questions": len(rows),
        "k": k,
        "hit@1": round(sum(r["rank"] == 1 for r in answerable) / n, 3),
        f"hit@{k}": round(sum(r["rank"] is not None for r in answerable) / n, 3),
        "mrr": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / n, 3),
        "answered_with_source": round(sum(r["grounded"] for r in answerable) / n, 3),
        "abstained_when_out_of_scope": round(
            sum(not r["grounded"] for r in out_of_scope) / (len(out_of_scope) or 1), 3
        ),
        "pass_rate": round(sum(r["pass"] for r in rows) / (len(rows) or 1), 3),
    }


def at_threshold(rows: list[Row], threshold: float) -> list[Row]:
    """Re-decide each row as if the "I don't know" threshold were `threshold`.

    Every answerer applies the same gate (no passage at or above the threshold means
    "I don't know"), and the top hit has the highest score, so the gate passes exactly
    when `top_score >= threshold`.
    """
    out = []
    for row in rows:
        new = dict(row, grounded=row["top_score"] is not None and row["top_score"] >= threshold)
        new["pass"] = _passes(new)
        out.append(new)
    return out


@dataclass(frozen=True)
class Calibration:
    threshold: float  # middle of the best range, so both sides keep the same safety margin
    low: float  # any value in (low, high] scores the same on the tune split
    high: float
    tune_pass_rate: float


def calibrate(rows: list[Row]) -> Calibration:
    """Pick the threshold that passes the most `tune` questions.

    Candidates are cut points between consecutive top scores. When several ranges tie,
    the widest one wins: a wider gap between "answer" and "refuse" scores is less likely
    to flip on new questions.
    """
    tune = [r for r in rows if r["split"] == "tune" and r["top_score"] is not None]
    if not tune:
        raise ValueError("No tune questions with scores to calibrate on")
    scores = sorted({r["top_score"] for r in tune})
    edges = [scores[0] - 0.05, *scores, scores[-1] + 0.05]
    best: Calibration | None = None
    for low, high in zip(edges, edges[1:], strict=False):
        threshold = round((low + high) / 2, 4)
        rate = round(sum(r["pass"] for r in at_threshold(tune, threshold)) / len(tune), 3)
        candidate = Calibration(threshold, low, high, rate)
        if (
            best is None
            or rate > best.tune_pass_rate
            or (rate == best.tune_pass_rate and high - low > best.high - best.low)
        ):
            best = candidate
    assert best is not None
    return best
