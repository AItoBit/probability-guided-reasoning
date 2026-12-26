"""Deterministic, model-free example with synthetic next-token logits."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .engine import Result, solve
from .prompts import path_query
from .types import Chunk, Config, Sampling


class _ExampleSession:
    # Each tuple contains P(answer) in letter order, P(path), and the terminal letter.
    rows = (
        ((0.37, 0.31, 0.28, 0.02, 0.02), None, None),
        ((0.45, 0.28, 0.25, 0.02), 0.10, None),
        ((0.51, 0.42, 0.05, 0.02), 0.80, "A"),
        ((0.04, 0.41, 0.53, 0.02), 0.90, "C"),
    )

    def __init__(self, index: int):
        self.probs, self.weight, self.answer = self.rows[index]
        self.position = 0
        self.generated_text = ""

    def generate(self, max_tokens: int, sampling: Sampling, *, stop: str | None = None) -> Chunk:
        length = min(4 - self.position, max_tokens)
        self.position += length
        if self.position == 4:
            self.generated_text = rf"\boxed{{{self.answer}}}"
        return Chunk(length, self.position == 4)

    def append(self, text: str) -> None:
        self.generated_text += text

    def query_logits(self, query: str, labels: Sequence[str]) -> list[float]:
        if query == path_query()[0]:
            return [math.log(self.weight), math.log(1 - self.weight)]
        return [math.log(self.probs[ord(key) - ord("A")]) for key in labels]


class _ExampleBackend:
    def __init__(self):
        self.sessions = iter(range(4))

    def start(self, prompt: str) -> _ExampleSession:
        return _ExampleSession(next(self.sessions))


def demo(budget: int | None = None) -> Result:
    """The two finished paths emit A and C, but their distributions favor B."""
    return solve(
        _ExampleBackend(),
        "What is 6 + 4?",
        {"A": "9", "B": "10", "C": "11", "D": "20"},
        Config(paths=2, budget=budget, checkpoints=(2,), max_path_tokens=4),
    )
