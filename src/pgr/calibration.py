"""Fit the optional probability reader on labeled, completed reasoning paths."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase

import torch
from torch.nn.functional import cross_entropy

from .hf import HFBackend
from .lora import GatedLoRA
from .prompts import answer_query, path_query


@dataclass(frozen=True)
class Trace:
    """A frozen-model sample, with separate candidate and path supervision.

    The prompt is the exact prefill used for generation. The reasoning string
    includes the final answer. Gold is the matching candidate letter or None
    if the correct answer is missing. Correct grades the sampled path itself.
    """

    prompt: str
    reasoning: str
    candidates: dict[str, str]
    gold: str | None
    correct: bool

    def __post_init__(self):
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be nonempty")
        if not isinstance(self.reasoning, str) or type(self.correct) is not bool:
            raise ValueError("reasoning must be a string and correct must be a boolean")
        if not isinstance(self.candidates, dict) or any(
            not isinstance(key, str)
            or len(key) != 1
            or key not in ascii_uppercase
            or not isinstance(text, str)
            or not text.strip()
            for key, text in self.candidates.items()
        ):
            raise ValueError("candidates must map uppercase letters to nonempty strings")
        if len(self.candidates) > 25:
            raise ValueError("At most 25 candidates are supported")
        if self.gold is not None and (
            not isinstance(self.gold, str) or self.gold not in self.candidates
        ):
            raise ValueError("gold must be a candidate letter or null for a missing answer")


def _positions(length: int, rng: random.Random) -> list[int]:
    """Include both endpoints and up to two distinct interior token offsets."""
    if length <= 3:
        return list(range(length + 1))
    return [0, *sorted(rng.sample(range(1, length), 2)), length]


def _supervision(trace: Trace, rng: random.Random) -> list[tuple[str, tuple[str, ...], int]]:
    """Build the two targets once per path (equations 7 and 8)."""
    candidates = trace.candidates.copy()
    if trace.gold is not None and rng.random() < 0.1:
        del candidates[trace.gold]
    queries = []
    # With no candidates, P(None) = 1 and the answer loss is identically zero.
    if candidates:
        query, labels = answer_query(candidates)
        index = labels.index(trace.gold) if trace.gold in candidates else len(labels) - 1
        queries.append((query, labels, index))
    query, labels = path_query()
    queries.append((query, labels, 0 if trace.correct else 1))
    return queries


def _backward_path(
    backend: HFBackend, trace: Trace, rng: random.Random, batch_size: int
) -> torch.Tensor:
    """Accumulate equation 9 one query at a time, reusing the frozen prefix."""
    tokens = backend.tokenizer.encode(trace.reasoning, add_special_tokens=False)
    queries = _supervision(trace, rng)
    positions = _positions(len(tokens), rng)
    session = backend.start(trace.prompt)
    total = torch.zeros((), device=backend.device)
    previous = 0
    for pos in positions:
        session.append_ids(tokens[previous:pos])
        previous = pos
        for query, labels, target in queries:
            logits = session.query_tensor(query, labels)
            loss = cross_entropy(logits, torch.tensor(target, device=logits.device))
            # Each sampled path has equal weight regardless of its length.
            loss = loss / (batch_size * len(positions))
            loss.backward()
            total += loss.detach()
    return total


def train_reader(
    model,
    tokenizer,
    traces: Iterable[Trace],
    output: str | Path,
    *,
    steps: int = 600,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    rank: int = 32,
    alpha: float = 128,
    seed: int = 0,
) -> list[float]:
    """Save a safetensors reader and return the mean combined loss per step.

    Samples paths with replacement. Sequential gradient accumulation keeps
    only one query's activations in memory. The backbone stays frozen in
    evaluation mode after training and the temporary hooks are removed.
    """
    if any(type(n) is not int or n < 1 for n in (steps, batch_size)):
        raise ValueError("steps and batch_size must be positive integers")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    samples = list(traces)
    if not samples:
        raise ValueError("At least one training trace is required")
    rng = random.Random(seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        reader = GatedLoRA(model, rank=rank, alpha=alpha)
    try:
        backend = HFBackend(model, tokenizer, reader=reader)
        optimizer = torch.optim.AdamW(reader.parameters(), lr=learning_rate)
        losses = []
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            total = torch.zeros((), device=backend.device)
            for _ in range(batch_size):
                total += _backward_path(backend, rng.choice(samples), rng, batch_size)
            losses.append(total.item())
            if not math.isfinite(losses[-1]):
                raise FloatingPointError("Non-finite reader loss")
            optimizer.step()
        reader.save(output)
        return losses
    finally:
        reader.detach()
