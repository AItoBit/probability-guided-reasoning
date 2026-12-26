"""Answer extraction and candidate filtering for text QA."""

from __future__ import annotations

import math
from string import ascii_uppercase

from .prompts import BOX


def validate_choices(choices: dict[str, str] | None) -> None:
    if choices is None:
        return
    if not isinstance(choices, dict) or not 1 <= len(choices) <= 25:
        raise ValueError("Provide 1 to 25 choices, or omit choices for an open question")
    for letter, text in choices.items():
        if not isinstance(letter, str) or len(letter) != 1 or letter not in ascii_uppercase:
            raise ValueError("Choice labels must be single uppercase English letters")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Choice text must be a nonempty string")


def box_content(text: str) -> str | None:
    """Extract the last boxed expression, including balanced nested braces."""
    start = text.rfind(BOX)
    if start < 0:
        return None
    content = text[start + len(BOX) :]
    depth = 1
    escaped = False
    for i, char in enumerate(content):
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return content[:i].strip()
    return None


def parse_answer(text: str, choices: dict[str, str] | None) -> str | None:
    """Prefer a boxed choice label, then try a unique exact option text."""
    value = box_content(text)
    if not value or choices is None:
        return value or None
    label = value.strip("[]() ").upper()
    if label in choices:
        return label
    matches = [key for key, option in choices.items() if option.strip() == value]
    return matches[0] if len(matches) == 1 else None


def filter_candidates(probabilities: dict[str, float], rho: float) -> tuple[str, ...]:
    """Equation 4. Retain all options if their absolute mass cannot reach rho."""
    selected = []
    for answer in sorted(probabilities, key=probabilities.get, reverse=True):
        selected.append(answer)
        if math.fsum(probabilities[key] for key in selected) >= rho:
            break
    # Keep the original display order and the original tie-break order.
    return tuple(key for key in probabilities if key in selected)
