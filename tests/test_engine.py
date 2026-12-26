"""Control decisions, token accounting and open-answer recovery."""

import math

import pytest

from pgr import Chunk, Config, Distribution, solve
from pgr.answers import filter_candidates, parse_answer
from pgr.demo import demo
from pgr.engine import _control
from pgr.prompts import FORCE, answer_query, path_query
from pgr.readout import distribution


class Session:
    def __init__(self, probabilities=(), weight=0.8, outputs=()):
        self.probabilities = probabilities
        self.weight = weight
        self.outputs = iter(outputs)
        self.generated_text = ""
        self.queries = []
        self.calls = []

    def query_logits(self, query, labels):
        self.queries.append(query)
        if query == path_query()[0]:
            return [math.log(self.weight), math.log(1 - self.weight)]
        return [math.log(p) for p in self.probabilities]

    def generate(self, max_tokens, sampling, *, stop=None):
        self.calls.append((max_tokens, sampling.temperature, stop))
        text, tokens, done = next(self.outputs)
        self.generated_text += text
        return Chunk(tokens, done)

    def append(self, text):
        self.generated_text += text


class Backend:
    def __init__(self, *sessions):
        self.sessions = iter(sessions)
        self.prompts = []

    def start(self, prompt):
        self.prompts.append(prompt)
        return next(self.sessions)


def test_soft_fusion_recovers_absent_answer():
    result = demo()
    assert result.retained == ("A", "B", "C")
    assert result.tokens == 10
    assert [p.end.action for p in result.paths] == ["fail", "finish", "finish"]
    assert [p.final_answer for p in result.paths] == [None, "A", "C"]
    assert result.scores == pytest.approx({"A": 0.444, "B": 0.705, "C": 0.517})
    assert result.answer == "B"


@pytest.mark.parametrize("budget", range(12))
def test_demo_never_overspends(budget):
    result = demo(budget)
    assert result.tokens == min(budget, 10)
    assert result.tokens == sum(p.end.tokens for p in result.paths)
    if budget < 10:
        assert result.reason == "budget"
    if budget == 5:
        assert result.paths[-1].end.action == "budget"
        assert result.scores["B"] == pytest.approx(0.8 * 0.42)


def test_threshold_boundaries_and_precedence():
    assert _control(Distribution({"B": 0.70}, 0.30), 0.01, Config()) == "succeed"
    assert _control(Distribution({"B": 0.15}, 0.85), 0.20, Config()) == "continue"
    assert _control(Distribution({"B": 0.15}, 0.85), 0.19, Config()) == "fail"


def test_first_read_can_finish_without_starting_a_path():
    result = solve(Backend(Session([0.9, 0.1])), "Q", {"C": "one"})
    assert result.answer == "C" and result.reason == "initial"
    assert result.tokens == 0 and not result.paths


def test_discarded_paths_are_bounded_and_charged():
    failed = [Session([0.5, 0.5], 0.1, [("x", 3, False)]) for _ in range(2)]
    result = solve(
        Backend(Session([0.6, 0.4]), *failed),
        "Q",
        {"A": "a"},
        Config(max_attempts=2, checkpoints=(3,)),
    )
    assert result.reason == "attempt_limit" and result.tokens == 6
    assert result.answer == "A" and result.scores == {}


def test_early_success_stops_a_valid_path():
    session = Session([0.92, 0.08], 0.01, [("x", 2, False)])
    result = solve(Backend(Session([0.5, 0.5]), session), "Q", {"A": "a"}, Config(checkpoints=(2,)))
    assert result.paths[0].end.action == "succeed"
    assert result.tokens == 2 and result.answer == "A"
    assert result.paths[0].final_answer is None


def test_quick_answers_are_clustered_and_charge_the_budget():
    backend = Backend(
        Session(outputs=[(" 42 }", 2, True)]),
        Session(outputs=[("42}", 2, True)]),
        Session([0.8, 0.2]),
    )
    result = solve(backend, "Q", config=Config(budget=4))
    assert result.tokens == result.quick_tokens == 4
    assert result.retained == ("42",) and result.answer == "42"


def test_missing_candidate_recovered_and_read_on_next_path():
    quick = Session(outputs=[("21}", 2, True)])
    first = Session([0.1, 0.9], 0.9, [(r"\boxed{42}", 3, True)])
    second = Session([0.4, 0.4, 0.2], 0.8, [(r"\boxed{21}", 4, True)])
    backend = Backend(quick, Session([0.4, 0.6]), first, second)
    result = solve(backend, "Q", config=Config(quick_samples=1, paths=2))
    assert result.answer == "42" and result.retained == ("21",)
    assert result.scores["42"] == pytest.approx(0.9 * 0.9 + 0.8 * 0.4)
    assert "42" in second.queries[0] and "42" not in second.queries[-1]
    assert result.tokens == 9


def test_empty_open_set_can_abstain_or_recover():
    assert solve(Backend(), "Q", config=Config(budget=0)).answer is None
    backend = Backend(Session(outputs=[("", 1, True)]), Session(outputs=[(r"\boxed{x}", 2, True)]))
    result = solve(backend, "Q", config=Config(quick_samples=1))
    assert result.answer == "x"
    assert result.scores["x"] == pytest.approx(0.8)


def test_greedy_fallback_is_bounded_even_after_eos():
    path = Session([0.6, 0.4], 0.8, [("unfinished", 3, True), ("A}", 2, True)])
    result = solve(Backend(Session([0.5, 0.5]), path), "Q", {"A": "a"}, Config(budget=5))
    assert result.paths[0].final_answer == "A"
    assert FORCE in path.generated_text and result.tokens == 5
    assert path.calls[-1] == (2, 0, "}")


def test_open_readout_rotates_and_undoes_position_bias():
    session = Session([0.8, 0.1, 0.1])
    dist = distribution(session, {"x": "x", "y": "y"}, open_ended=True, initial=True)
    assert "[A] x" in session.queries[0] and "[A] y" in session.queries[1]
    expected = math.sqrt(0.08) / (2 * math.sqrt(0.08) + 0.1)
    assert dist.answers == pytest.approx({"x": expected, "y": expected})
    assert sum(dist.answers.values()) + dist.other == pytest.approx(1)


def test_absolute_mass_and_stable_letters():
    assert filter_candidates({"A": 0.1, "B": 0.4, "C": 0.2}, 0.8) == ("A", "B", "C")
    assert filter_candidates({"A": 0.1, "B": 0.4, "C": 0.2}, 0.4) == ("B",)
    assert answer_query({"B": "two", "D": "four"})[1] == ("B", "D", "E")
    assert parse_answer(r"\boxed{A} then \boxed{\frac{2}{3}}", None) == r"\frac{2}{3}"
    assert parse_answer(r"\boxed{A} then \boxed{B", None) is None
    assert parse_answer(r"\boxed{[c]}", {"C": "one"}) == "C"
    assert parse_answer(r"\boxed{Z}", {"C": "one"}) is None
    assert parse_answer(r"\boxed{10}", {"A": "9", "B": "10"}) == "B"
    assert parse_answer(r"\boxed{10}", {"A": "10", "B": "10"}) is None


def test_nested_quick_answer_with_merged_braces():
    backend = Backend(
        Session(outputs=[(r"\frac{1}{", 4, True), ("2}}.", 2, True)]),
        Session([0.9, 0.1]),
    )
    result = solve(backend, "Q", config=Config(quick_samples=1))
    assert result.answer == r"\frac{1}{2}" and result.tokens == 6


@pytest.mark.parametrize(
    "bad",
    [
        {"budget": -1},
        {"paths": 0},
        {"max_candidates": 26},
        {"rho": 0.0},
        {"succeed": 1.01},
        {"fail": -0.01},
        {"checkpoints": (1, 1)},
        {"checkpoints": (2, 1)},
        {"paths": 2, "max_attempts": 1},
        {"max_path_tokens": 0},
    ],
)
def test_bad_controls_rejected(bad):
    with pytest.raises(ValueError):
        Config(**bad)


def test_nonfinite_read_and_invalid_cost_rejected():
    with pytest.raises(ValueError, match="finite"):
        solve(Backend(Session([float("nan"), 0.1])), "Q", {"A": "one"})
    with pytest.raises(ValueError, match="token count"):
        solve(Backend(Session(outputs=[("x", 3, False)])), "Q", config=Config(budget=2))
