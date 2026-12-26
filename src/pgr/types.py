"""Backend contract and immutable controller settings."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not 0 < self.top_p <= 1 or type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_p must be in (0, 1] and top_k a nonnegative integer")


@dataclass(frozen=True)
class Chunk:
    """The number of newly sampled tokens and whether the model stopped."""

    tokens: int
    finished: bool


class Session(Protocol):
    @property
    def generated_text(self) -> str:
        """All text after the original prompt, including explicitly appended text."""
        ...

    def generate(self, max_tokens: int, sampling: Sampling, *, stop: str | None = None) -> Chunk:
        """Advance the session until a stop string, EOS or the token limit."""
        ...

    def append(self, text: str) -> None:
        """Prefill a forced continuation without sampling."""
        ...

    def query_logits(self, query: str, labels: Sequence[str]) -> list[float]:
        """Return one next-token logit per label without changing this session."""
        ...


class Backend(Protocol):
    def start(self, prompt: str) -> Session:
        """Prefill an independent trajectory."""
        ...


@dataclass(frozen=True)
class Config:
    paths: int = 1
    max_attempts: int | None = None
    budget: int | None = None
    max_path_tokens: int = 4096
    checkpoints: tuple[int, ...] = (256, 512, 768, 1024, 1536, 2048, 2560, 3072, 3584)
    succeed: float = 0.7
    fail: float = 0.2
    rho: float = 0.95
    quick_samples: int = 16
    quick_tokens: int = 32
    max_candidates: int = 8
    completion_tokens: int = 16
    sampling: Sampling = Sampling()

    def __post_init__(self) -> None:
        for name in ("paths", "max_path_tokens", "quick_samples", "quick_tokens", "max_candidates"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_candidates > 25:
            raise ValueError("At most 25 options fit alongside the extra readout label")
        if self.max_attempts is not None and (
            type(self.max_attempts) is not int or self.max_attempts < self.paths
        ):
            raise ValueError("max_attempts must be at least paths")
        for value in (0 if self.budget is None else self.budget, self.completion_tokens):
            if type(value) is not int or value < 0:
                raise ValueError("Token limits must be nonnegative integers")
        if not (0 < self.succeed <= 1 and 0 <= self.fail <= 1 and 0 < self.rho <= 1):
            raise ValueError("Expected succeed and rho in (0, 1], fail in [0, 1]")
        if (
            any(type(t) is not int or t <= 0 for t in self.checkpoints)
            or tuple(sorted(set(self.checkpoints))) != self.checkpoints
        ):
            raise ValueError("Checkpoints must be strictly increasing positive integers")
