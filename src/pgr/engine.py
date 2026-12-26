"""Probability-guided inference, independent of the model runtime."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .answers import box_content, filter_candidates, parse_answer, validate_choices
from .prompts import BOX, FORCE, path_query, question_prompt, quick_prompt
from .readout import Distribution, binary, distribution
from .types import Backend, Chunk, Config, Sampling, Session

_DEFAULT = Config()


@dataclass(frozen=True)
class Checkpoint:
    tokens: int
    distribution: Distribution
    path_probability: float
    action: str


@dataclass(frozen=True)
class Path:
    checkpoints: list[Checkpoint]
    final_answer: str | None

    @property
    def end(self) -> Checkpoint:
        return self.checkpoints[-1]


@dataclass(frozen=True)
class Result:
    answer: str | None
    reason: str
    tokens: int
    quick_tokens: int
    initial: Distribution
    retained: tuple[str, ...]
    scores: dict[str, float]
    paths: list[Path]


def _limit(available: int | None, requested: int) -> int:
    return requested if available is None else min(available, requested)


def _sample(session: Session, count: int, settings: Sampling, stop: str | None = None) -> Chunk:
    chunk = session.generate(count, settings, stop=stop)
    if not 0 <= chunk.tokens <= count or (not chunk.finished and chunk.tokens != count):
        raise ValueError("The backend returned an invalid generated token count")
    return chunk


def complete_box(session: Session, limit: int, sampling: Sampling) -> int:
    """Continue an already open box through nested braces or until EOS."""
    start = len(session.generated_text)
    previous = start
    used = 0
    while used < limit:
        part = _sample(session, limit - used, sampling, "}")
        used += part.tokens
        generated = session.generated_text
        # A tokenizer may join the closing and opening braces in one token.
        if not part.tokens or "}" not in generated[previous:]:
            break
        previous = len(generated)
        if box_content(BOX + generated[start:]) is not None:
            break
    return used


def quick_answers(backend: Backend, question: str, config: Config) -> tuple[Counter[str], int]:
    """Cluster short, direct samples by exact stripped answer text."""
    counts: Counter[str] = Counter()
    used = 0
    prompt = quick_prompt(question, backend=backend)
    for _ in range(config.quick_samples):
        remaining = None if config.budget is None else config.budget - used
        limit = _limit(remaining, config.quick_tokens)
        if limit == 0:
            break
        session = backend.start(prompt)
        used += complete_box(session, limit, Sampling(1.0, 1.0, 0))
        answer = parse_answer(BOX + session.generated_text, None)
        if answer:
            counts[answer] += 1
    return counts, used


def _control(probs: Distribution, weight: float, config: Config) -> str:
    """Equation 5. Answer success takes precedence over path failure."""
    if probs.confident(config.succeed):
        return "succeed"
    if weight < config.fail:
        return "fail"
    return "continue"


def _path(
    backend: Backend,
    prompt: str,
    choices: dict[str, str] | None,
    candidates: dict[str, str],
    config: Config,
    available: int | None,
) -> Path:
    session = backend.start(prompt)
    cap = _limit(available, config.max_path_tokens)
    schedule = [t for t in config.checkpoints if t < cap] + [cap]
    records: list[Checkpoint] = []
    used = 0
    for target in schedule:
        chunk = _sample(session, target - used, config.sampling)
        used += chunk.tokens
        finished = chunk.finished or used == config.max_path_tokens
        answer = None
        if finished:
            answer = parse_answer(session.generated_text, choices)
            left = None if available is None else available - used
            extra = _limit(left, config.completion_tokens)
            if answer is None and extra:
                session.append(FORCE)
                used += complete_box(session, extra, Sampling(temperature=0))
                answer = parse_answer(session.generated_text, choices)

        probs = distribution(session, candidates, open_ended=choices is None, initial=False)
        weight = binary(session, path_query())
        if finished:
            action = "finish"
        else:
            action = _control(probs, weight, config)
            if action == "continue" and used == cap:
                action = "budget"
        records.append(Checkpoint(used, probs, weight, action))
        if action != "continue":
            return Path(records, answer)
    raise RuntimeError("The final checkpoint did not terminate the path")


def fuse(paths: list[Path]) -> dict[str, float]:
    """Equation 6. Preserve support for newly discovered terminal answers."""
    contributions: dict[str, list[float]] = {}
    for path in paths:
        end = path.end
        if end.action == "fail":
            continue
        probs = end.distribution
        for key, value in probs.answers.items():
            contributions.setdefault(key, []).append(end.path_probability * value)
        answer = path.final_answer
        if answer is not None and answer not in probs.answers:
            contributions.setdefault(answer, []).append(end.path_probability * probs.other)
    return {key: math.fsum(values) for key, values in contributions.items()}


def solve(
    backend: Backend,
    question: str,
    choices: dict[str, str] | None = None,
    config: Config = _DEFAULT,
) -> Result:
    """Return a choice letter or an open answer, plus an auditable decision trace."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonempty string")
    validate_choices(choices)
    counts: Counter[str] = Counter()
    quick_tokens = 0
    if choices is None:
        counts, quick_tokens = quick_answers(backend, question, config)
        candidates = {key: key for key, _ in counts.most_common(config.max_candidates)}
    else:
        candidates = choices.copy()

    if candidates:
        initial = distribution(
            backend.start(question_prompt(question, choices, backend=backend)),
            candidates,
            open_ended=choices is None,
            initial=True,
        )
    else:
        initial = Distribution({}, 1.0)
    if initial.confident(config.succeed):
        return Result(
            initial.best, "initial", quick_tokens, quick_tokens, initial, tuple(candidates), {}, []
        )

    retained = filter_candidates(initial.answers, config.rho)
    candidates = {key: candidates[key] for key in retained}
    if choices is None:
        counts = Counter({key: counts[key] for key in retained})
    prompt = question_prompt(question, candidates if choices is not None else None, backend=backend)
    used = quick_tokens
    paths: list[Path] = []
    valid = 0
    reason = "attempt_limit"
    for _ in range(config.max_attempts or 4 * config.paths):
        remaining = None if config.budget is None else config.budget - used
        if remaining == 0:
            reason = "budget"
            break
        path = _path(backend, prompt, choices, candidates, config, remaining)
        paths.append(path)
        used += path.end.tokens
        if path.end.action == "fail":
            continue
        valid += 1
        if path.end.action == "budget":
            reason = "budget"
            break
        if valid == config.paths:
            reason = "paths"
            break
        if choices is None and path.final_answer is not None:
            counts[path.final_answer] += 1
            candidates = {key: key for key, _ in counts.most_common(config.max_candidates)}

    scores = fuse(paths)
    if max(scores.values(), default=0.0) > 0:
        winner = max(scores, key=scores.get)
    else:
        # A finite answer is still possible when every trajectory failed or
        # the caller supplied a zero generation budget for a closed question.
        winner = initial.best
    return Result(winner, reason, used, quick_tokens, initial, retained, scores, paths)
