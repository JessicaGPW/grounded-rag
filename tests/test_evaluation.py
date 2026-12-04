import json

import pytest

from grounded_rag.evaluation import at_threshold, calibrate, load_golden, score, summarize


def row(id_, split, expected, top_score, rank=1):
    return {
        "id": id_,
        "split": split,
        "expected_source": expected,
        "rank": rank if expected else None,
        "top_score": top_score,
        "grounded": True,
        "pass": False,
    }


ROWS = [
    row("a1", "tune", "x.md", 0.80),
    row("a2", "tune", "y.md", 0.72),
    row("o1", "tune", None, 0.60),
    row("o2", "tune", None, 0.40),
    # test rows must not influence the threshold
    row("t1", "test", "x.md", 0.20),
    row("t2", "test", None, 0.95),
]


def test_calibrate_uses_only_tune_and_takes_the_middle_of_the_gap():
    cal = calibrate(ROWS)
    assert (cal.low, cal.high) == (0.60, 0.72)
    assert cal.threshold == 0.66
    assert cal.tune_pass_rate == 1.0


def test_calibrate_needs_tune_questions():
    with pytest.raises(ValueError):
        calibrate([r for r in ROWS if r["split"] == "test"])


def test_at_threshold_decides_answer_or_abstain_from_the_top_score():
    rows = {r["id"]: r for r in at_threshold(ROWS, 0.66)}
    assert rows["a2"]["grounded"] and rows["a2"]["pass"]
    assert not rows["o1"]["grounded"] and rows["o1"]["pass"]
    assert not rows["t1"]["pass"]  # right page, but scored below the threshold


def test_answerable_question_with_the_wrong_page_fails_even_when_answered():
    wrong = row("w", "tune", "x.md", 0.9, rank=None)
    assert not at_threshold([wrong], 0.5)[0]["pass"]


def test_summary_metrics():
    rows = at_threshold([row("a", "tune", "x.md", 0.9, rank=2), row("o", "tune", None, 0.1)], 0.5)
    summary = summarize(rows, k=5)
    assert summary["hit@1"] == 0.0 and summary["hit@5"] == 1.0 and summary["mrr"] == 0.5
    assert summary["abstained_when_out_of_scope"] == 1.0 and summary["pass_rate"] == 1.0


def test_score_runs_the_pipeline_end_to_end(pipeline, tmp_path):
    golden = tmp_path / "golden.jsonl"
    items = [
        {
            "id": "q1",
            "question": "How do I add custom headers to an HTTPException?",
            "expected_source": "errors.md",
        },
        {
            "id": "q2",
            "question": "What is the capital of Australia?",
            "expected_source": None,
            "split": "tune",
        },
    ]
    golden.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    rows = score(pipeline, load_golden(golden), k=3)
    assert [r["split"] for r in rows] == ["test", "tune"]  # missing split counts as test
    assert all(r["pass"] for r in rows)
