"""Generate calibration traces and evaluation logs from labeled questions."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from string import ascii_uppercase
from typing import Any

from .answers import parse_answer, validate_choices
from .engine import complete_box, quick_answers, solve
from .prompts import FORCE, path_query, question_prompt, verification_query
from .readout import binary
from .types import Backend, Config, Sampling, Session


def _questions(
    rows: Iterable[Mapping[str, Any]],
) -> Iterator[tuple[str, dict[str, str] | None, str]]:
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {index} must be an object")
        for field in ("question", "gold"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"row {index} requires a nonempty {field} string")
        choices = row.get("choices")
        gold = row["gold"].strip()
        try:
            validate_choices(choices)
        except ValueError as error:
            raise ValueError(f"row {index} {error}") from error
        if choices is not None and gold not in choices:
            raise ValueError(f"row {index} gold must be a choice letter")
        yield row["question"].strip(), choices, gold


def _complete(
    session: Session, choices: dict[str, str] | None, config: Config
) -> tuple[str | None, int]:
    """Run an uncut path and charge any sampled fallback tokens."""
    tokens = session.generate(config.max_path_tokens, config.sampling).tokens
    answer = parse_answer(session.generated_text, choices)
    if answer is None and config.completion_tokens:
        session.append(FORCE)
        tokens += complete_box(session, config.completion_tokens, Sampling(temperature=0))
        answer = parse_answer(session.generated_text, choices)
    return answer, tokens


def _sample_trace(
    session: Session, choices: dict[str, str] | None, config: Config
) -> tuple[str, str | None]:
    answer, _ = _complete(session, choices, config)
    return session.generated_text, answer


def collect(
    backend: Backend, rows: Iterable[Mapping[str, Any]], config: Config
) -> Iterator[dict[str, Any]]:
    """Yield one training trace per sampled path without reading probabilities.

    Only one question is buffered at a time. Open questions use the most
    frequent answers across quick samples and full paths. Ground truth
    supplies labels only and is never inserted into the candidate pool.
    """
    for question, choices, gold in _questions(rows):
        prompt = question_prompt(question, choices, backend=backend)
        if choices is None:
            counts, _ = quick_answers(backend, question, config)
        samples = [
            _sample_trace(backend.start(prompt), choices, config) for _ in range(config.paths)
        ]
        if choices is None:
            counts.update(answer for _, answer in samples if answer is not None)
            candidates = {
                ascii_uppercase[i]: answer
                for i, (answer, _) in enumerate(counts.most_common(config.max_candidates))
            }
            label = next((key for key, text in candidates.items() if text == gold), None)
        else:
            candidates, label = choices, gold
        for reasoning, answer in samples:
            yield {
                "prompt": prompt,
                "reasoning": reasoning,
                "candidates": candidates.copy(),
                "gold": label,
                "correct": answer == gold,
            }


def _baseline(session: Session, choices: dict[str, str] | None, config: Config) -> dict[str, Any]:
    answer, tokens = _complete(session, choices, config)
    return {
        "answer": answer,
        "tokens": tokens,
        "confidence": binary(session, verification_query(), native=True),
        "path_probability": binary(session, path_query()),
    }


def benchmark(
    backend: Backend, rows: Iterable[Mapping[str, Any]], config: Config
) -> Iterator[dict[str, Any]]:
    """Record two votes' shared full paths and an independent PGR run per question."""
    for question, choices, gold in _questions(rows):
        prompt = question_prompt(question, choices, backend=backend)
        paths = [_baseline(backend.start(prompt), choices, config) for _ in range(config.paths)]
        result = solve(backend, question, choices, config)
        yield {
            "gold": gold,
            "pgr": result.answer,
            "pgr_tokens": result.tokens,
            "paths": paths,
        }
