import json

import pytest

from pgr.evaluation import evaluate


def path(answer, confidence, probability, tokens=10):
    return {
        "answer": answer,
        "tokens": tokens,
        "confidence": confidence,
        "path_probability": probability,
    }


def row(*paths, gold="A", pgr="A", tokens=3):
    return {"gold": gold, "pgr": pgr, "pgr_tokens": tokens, "paths": list(paths)}


def test_comparison_uses_independent_verification_weights():
    rows = [
        row(path("B", 0.1, 0.9), path("B", 0.2, 0.9), path("A", 0.8, 0.1)),
        row(path("B", 0.4, 0.2, tokens=4), tokens=0),
    ]
    result = evaluate(iter(rows))
    assert result["questions"] == 2
    assert result["paths"] == 4
    assert result["gold_absent"] == result["pgr_correct_without_vote"] == 1
    assert result["majority"]["accuracy"] == 0
    assert result["cw_sc"]["accuracy"] == 0.5
    assert result["majority"]["total_tokens"] == result["cw_sc"]["total_tokens"] == 34
    assert result["pgr"] == {
        "correct": 2,
        "accuracy": 1.0,
        "abstentions": 0,
        "total_tokens": 3,
        "tokens_per_question": 1.5,
    }
    json.dumps(result, allow_nan=False)


def test_ece_weights_paths_and_combines_residuals_only_within_a_bin():
    result = evaluate(
        [
            row(path("A", 0.5, 1), path("B", 0.5, 0), path("A", 0.1, 0.9)),
            row(path("B", 1, 0.1)),
        ]
    )
    # At 0.5 the two opposite outcomes exactly cancel. The 1.0 score is in bin 9.
    assert result["calibration"]["confidence_ece"] == pytest.approx((0.9 + 1) / 4)
    assert result["calibration"]["path_probability_ece"] == pytest.approx(0.2 / 4)


def test_ties_use_first_emitted_answer():
    result = evaluate([row(path("B", 0.5, 0.5), path("A", 0.5, 0.5), gold="B")])
    assert result["majority"]["correct"] == result["cw_sc"]["correct"] == 1


def test_abstentions_count_as_errors_and_preserve_cost():
    result = evaluate(
        [
            row(path(None, 0.6, 0.2), pgr=None),
            row(path("A", 0, 0.8), path(None, 1, 1)),
        ]
    )
    assert result["majority"]["abstentions"] == 1
    assert result["cw_sc"]["abstentions"] == 2
    assert result["majority"]["accuracy"] == result["pgr"]["accuracy"] == 0.5
    assert result["cw_sc"]["total_tokens"] == 30
    assert result["calibration"]["confidence_ece"] == pytest.approx(2.6 / 3)


@pytest.mark.parametrize(
    "bad,match",
    [
        ([], "at least one question"),
        ([row()], "nonempty list"),
        ([row(path("A", 0, 0), gold=None)], "row 1 gold"),
        ([row(path("A", 0, 0), pgr=" ")], "row 1 pgr"),
        ([row(path("A", 0, 0), tokens=-1)], "pgr_tokens"),
        ([row(path("A", 0, 0, tokens=True))], "tokens"),
        ([row(path("A", True, 0))], "confidence"),
        ([row(path("A", float("nan"), 0))], "confidence"),
        ([row(path("A", 0, 1.01))], "path_probability"),
        ([row(path("A", 0, 0)), row({})], r"row 2, paths\[0\] missing answer"),
    ],
)
def test_invalid_logs_report_context(bad, match):
    with pytest.raises(ValueError, match=match):
        evaluate(bad)
