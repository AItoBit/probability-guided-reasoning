"""Compare recorded PGR results with two votes over the same full paths."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum
from typing import Any


@dataclass
class _Totals:
    correct: int = 0
    abstentions: int = 0
    tokens: int = 0

    def add(self, answer: str | None, gold: str, tokens: int) -> None:
        self.correct += answer == gold
        self.abstentions += answer is None
        self.tokens += tokens

    def summary(self, questions: int) -> dict[str, int | float]:
        return {
            "correct": self.correct,
            "abstentions": self.abstentions,
            "accuracy": self.correct / questions,
            "total_tokens": self.tokens,
            "tokens_per_question": self.tokens / questions,
        }


def _answer(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string or null")
    return value


def _winner(scores: Mapping[str, float]) -> str | None:
    """Keep the first observed answer on ties and abstain if no weight remains."""
    supported = (answer for answer, weight in scores.items() if weight > 0)
    return max(supported, key=scores.__getitem__, default=None)


def _tokens(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def _probability(value: Any, field: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{field} must be a probability in [0, 1]")
    return float(value)


def evaluate(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Score one JSON-compatible record per question, using exact string equality.

    Both baselines see every complete path. Path confidence is a separate
    self-verification readout and only it determines the CW-SC vote weight.
    Abstentions count as errors. See docs/evaluation.md for the input schema.
    """
    majority, cw_sc, pgr = _Totals(), _Totals(), _Totals()
    bins = 10
    gaps = {key: [0.0] * bins for key in ("confidence", "path_probability")}
    questions = path_count = gold_absent = recovered = 0

    for questions, row in enumerate(rows, start=1):
        prefix = f"row {questions}"
        if not isinstance(row, Mapping):
            raise ValueError(f"{prefix} must be an object")
        try:
            gold = row["gold"]
            if not isinstance(gold, str) or not gold.strip():
                raise ValueError("gold must be a nonempty string")
            prediction = _answer(row["pgr"], "pgr")
            cost = _tokens(row["pgr_tokens"], "pgr_tokens")
            paths = row["paths"]
            if not isinstance(paths, list) or not paths:
                raise ValueError("paths must be a nonempty list")
            votes: dict[str, list[float]] = {}
            tokens = 0
            for index, path in enumerate(paths):
                prefix = f"row {questions}, paths[{index}]"
                if not isinstance(path, Mapping):
                    raise ValueError("expected a path object")
                answer = _answer(path["answer"], "answer")
                tokens += _tokens(path["tokens"], "tokens")
                for key, residuals in gaps.items():
                    score = _probability(path[key], key)
                    bucket = min(int(score * bins), bins - 1)
                    residuals[bucket] += score - (answer == gold)
                if answer is not None:
                    votes.setdefault(answer, []).append(path["confidence"])
        except KeyError as error:
            raise ValueError(f"{prefix} missing {error.args[0]}") from error
        except ValueError as error:
            raise ValueError(f"{prefix} {error}") from error

        counts = {answer: len(weights) for answer, weights in votes.items()}
        scores = {answer: fsum(weights) for answer, weights in votes.items()}
        majority.add(_winner(counts), gold, tokens)
        cw_sc.add(_winner(scores), gold, tokens)
        pgr.add(prediction, gold, cost)
        path_count += len(paths)
        if gold not in votes:
            gold_absent += 1
            recovered += prediction == gold

    if not questions:
        raise ValueError("evaluation requires at least one question")
    # |B| * |mean(score) - mean(correct)| = |sum(score - correct)| in each bin.
    return {
        "questions": questions,
        "paths": path_count,
        "majority": majority.summary(questions),
        "cw_sc": cw_sc.summary(questions),
        "pgr": pgr.summary(questions),
        "calibration": {
            f"{key}_ece": fsum(map(abs, residuals)) / path_count for key, residuals in gaps.items()
        },
        "gold_absent": gold_absent,
        "pgr_correct_without_vote": recovered,
    }
