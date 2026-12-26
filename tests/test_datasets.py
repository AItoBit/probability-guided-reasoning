import json
import math
from types import SimpleNamespace

import pytest

from pgr import datasets
from pgr.evaluation import evaluate
from pgr.prompts import FORCE, path_query, question_prompt, verification_query
from pgr.types import Chunk, Config


class Script:
    def __init__(self, *chunks):
        self.chunks = iter(chunks)
        self.generated_text = ""
        self.calls = []
        self.reads = []

    def generate(self, max_tokens, sampling, *, stop=None):
        self.calls.append((max_tokens, sampling.temperature, stop))
        text, tokens = next(self.chunks)
        self.generated_text += text
        return Chunk(tokens, finished=True)

    def append(self, text):
        self.generated_text += text

    def query_logits(self, query, labels):
        self.reads.append((query, labels))
        if (query, labels) == verification_query():
            return [math.log(3), 0.0]
        assert (query, labels) == path_query()
        return [0.0, math.log(3)]


class Backend:
    def __init__(self, *sessions):
        self.sessions = iter(sessions)
        self.prompts = []

    def start(self, prompt):
        self.prompts.append(prompt)
        return next(self.sessions)


CHOICES = {"B": "5", "D": "4"}
QUESTION = {"question": "2 + 2?", "choices": CHOICES, "gold": "D"}


def test_collect_keeps_letters_and_labels_full_paths_without_readouts():
    first = Script((r"Sum: \boxed{B}", 5))
    second = Script(("Incomplete.", 8), ("D}", 2))
    backend = Backend(first, second)
    config = Config(paths=2, max_path_tokens=8, completion_tokens=3)
    rows = list(datasets.collect(backend, iter([QUESTION]), config))
    assert [row["correct"] for row in rows] == [False, True]
    assert rows[1] == {
        "prompt": question_prompt("2 + 2?", CHOICES),
        "reasoning": "Incomplete." + FORCE + "D}",
        "candidates": CHOICES,
        "gold": "D",
        "correct": True,
    }
    assert first.reads == second.reads == []
    assert second.calls == [(8, 0.7, None), (3, 0, "}")]
    assert backend.prompts == [rows[1]["prompt"]] * 2
    json.dumps(rows)


@pytest.mark.parametrize(
    "limit,candidates,label",
    [(1, {"A": "5"}, None), (2, {"A": "5", "B": "4"}, "B")],
)
def test_open_candidates_include_finished_paths_without_leaking_gold(limit, candidates, label):
    backend = Backend(
        Script(("5}", 2)),
        Script(("5}", 2)),
        Script((r"\boxed{4}", 4)),
        Script(("No result", 2)),
    )
    config = Config(paths=2, quick_samples=2, max_candidates=limit, completion_tokens=0)
    rows = [{"question": "2 + 2? ", "gold": " 4 "}]
    first, second = datasets.collect(backend, rows, config)
    assert first["candidates"] == second["candidates"] == candidates
    assert first["gold"] == second["gold"] == label
    assert first["correct"] and not second["correct"]


def test_forced_completion_handles_nested_braces():
    path = Script(("Incomplete.", 8), (r"\frac{1}", 4), ("{2}", 3), ("}", 1))
    backend = Backend(Script(("unknown", 1)), path)
    config = Config(quick_samples=1, max_path_tokens=8, completion_tokens=8)
    data = [{"question": "1 / 2?", "gold": r"\frac{1}{2}"}]
    (trace,) = datasets.collect(backend, data, config)
    assert trace["correct"]
    assert trace["candidates"] == {"A": r"\frac{1}{2}"}
    assert trace["gold"] == "A"


def test_benchmark_counts_full_paths_and_runs_pgr_separately(monkeypatch):
    first = Script(("Incomplete.", 8), ("B}", 2))
    second = Script((r"\boxed{D}", 6))
    backend = Backend(first, second)
    config = Config(paths=2, budget=3, max_path_tokens=8, completion_tokens=3)

    def solve(model, question, choices, settings):
        assert len(model.prompts) == 2
        assert (question, choices, settings) == ("2 + 2?", CHOICES, config)
        return SimpleNamespace(answer="D", tokens=3)

    monkeypatch.setattr(datasets, "solve", solve)
    (record,) = datasets.benchmark(backend, [QUESTION], config)
    assert first.reads == second.reads == [verification_query(), path_query()]
    assert record["paths"][0] == {
        "answer": "B",
        "tokens": 10,
        "confidence": pytest.approx(0.75),
        "path_probability": pytest.approx(0.25),
    }
    result = evaluate([record])
    assert result["pgr"]["correct"] == 1
    assert result["pgr"]["total_tokens"] == 3
    assert result["majority"]["total_tokens"] == result["cw_sc"]["total_tokens"] == 16


@pytest.mark.parametrize(
    "row",
    [
        None,
        {},
        {"question": "2 + 2?", "gold": 4},
        {**QUESTION, "gold": "A"},
        {**QUESTION, "choices": {}},
    ],
)
def test_invalid_questions_fail_before_sampling(row):
    with pytest.raises(ValueError, match="row 1"):
        list(datasets.collect(Backend(), [row], Config()))
