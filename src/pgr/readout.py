"""Single-token probability readouts over an isolated copy of the prefix."""

from __future__ import annotations

import math
from dataclasses import dataclass
from string import ascii_uppercase

from .prompts import answer_query
from .types import Session

Query = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class Distribution:
    answers: dict[str, float]
    other: float

    @property
    def best(self) -> str | None:
        return max(self.answers, key=self.answers.get, default=None)

    def confident(self, threshold: float) -> bool:
        return max(self.answers.values(), default=0.0) >= threshold


def _softmax(values: list[float]) -> list[float]:
    peak = max(values)
    weights = [math.exp(value - peak) for value in values]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def _read(session: Session, query: Query, *, native: bool = False) -> list[float]:
    read = session.query_logits
    if native:
        read = getattr(session, "native_query_logits", read)
    values = read(*query)
    if len(values) != len(query[1]) or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected a finite next-token logit for each readout label")
    return values


def binary(session: Session, query: Query, *, native: bool = False) -> float:
    return _softmax(_read(session, query, native=native))[0]


def distribution(
    session: Session, candidates: dict[str, str], *, open_ended: bool, initial: bool
) -> Distribution:
    """Average log probabilities across cyclic orders, then renormalize.

    Within a rotation all log probabilities differ from the logits by a
    common offset. Softmax of the aligned mean logits cancels those offsets.
    """
    if not candidates:
        return Distribution({}, 1.0)
    keys = list(candidates)
    rounds = min(len(keys), 4 if initial else 2)
    scores = {key: 0.0 for key in keys}
    other = 0.0
    for i in range(rounds):
        order = keys[i:] + keys[:i]
        labels = ascii_uppercase[: len(order)] if open_ended else order
        options = {label: candidates[key] for label, key in zip(labels, order, strict=True)}
        logits = _read(session, answer_query(options))
        for key, value in zip(order, logits[:-1], strict=True):
            scores[key] += value / rounds
        other += logits[-1] / rounds
    probabilities = _softmax([*scores.values(), other])
    return Distribution(dict(zip(keys, probabilities[:-1], strict=True)), probabilities[-1])
