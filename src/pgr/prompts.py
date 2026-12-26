"""Plain text prompts. The probability queries are temporary branches."""

from __future__ import annotations

from string import ascii_uppercase

from .types import Backend

BOX = r"\boxed{"
FORCE = "\nI have to stop here. The final answer is " + BOX


def _render(backend: Backend | None, question: str, prefix: str) -> str:
    render = getattr(backend, "format_prompt", None)
    if render is not None:
        return render(question, prefix)
    return question + "\n" + prefix


def question_prompt(
    question: str, choices: dict[str, str] | None, *, backend: Backend | None = None
) -> str:
    prompt = f"Question: {question.strip()}\n"
    if choices is not None:
        prompt += "".join(f"[{key}] {value}\n" for key, value in choices.items())
    target = "option letter" if choices is not None else "answer"
    prompt += f"Reason step by step. Put the final {target} in \\boxed{{}}."
    return _render(backend, prompt, "Solution:")


def quick_prompt(question: str, *, backend: Backend | None = None) -> str:
    prompt = f"Question: {question.strip()}\nGive only the answer."
    return _render(backend, prompt, "The final answer is " + BOX)


def answer_query(candidates: dict[str, str]) -> tuple[str, tuple[str, ...]]:
    """Keep option letters stable when permuting or filtering multiple-choice options."""
    if len(candidates) > 25 or any(len(k) != 1 or k not in ascii_uppercase for k in candidates):
        raise ValueError("Expected up to 25 distinct capital letters")
    unused = [key for key in ascii_uppercase if key not in candidates]
    other = next((k for k in unused if k > max(candidates, default="")), unused[0])
    options = {**candidates, other: "None of the above"}
    lines = "\n".join(f"[{k}] {value}" for k, value in options.items())
    letters = ", ".join(f"[{k}]" for k in options)
    return (
        f"\nDecision. Candidate final answers:\n{lines}\n"
        "Which candidate is the correct final answer? "
        f"Choose exactly one of {letters}. Best answer: [",
        tuple(options),
    )


def path_query() -> tuple[str, tuple[str, ...]]:
    return (
        "\nDecision. If I keep reasoning from here, will my final answer be correct?\n"
        "[A] Yes\n[B] No\nChoose exactly one of [A], [B]. Best answer: [",
        ("A", "B"),
    )


def verification_query() -> tuple[str, tuple[str, ...]]:
    return ("\nIs the answer correct?\n[A] Yes\n[B] No\nBest answer: [", ("A", "B"))
