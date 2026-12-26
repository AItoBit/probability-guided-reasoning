"""Verify reader-only updates with a tiny local Qwen3 and no model downloads."""

import math
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from pgr.calibration import Trace, _positions, _supervision, train_reader
from pgr.hf import HFBackend
from pgr.lora import GatedLoRA
from pgr.prompts import answer_query


class CharacterTokenizer:
    def encode(self, text, *, add_special_tokens):
        return [ord(c) % 128 for c in text]


def test_positions_and_targets():
    rng = random.Random(42)
    positions = _positions(100, rng)
    assert positions == sorted(set(positions))
    assert positions[0] == 0 and positions[-1] == 100 and len(positions) == 4
    assert _positions(0, rng) == [0]
    assert _positions(2, rng) == [0, 1, 2]

    choices = {"A": "red", "B": "green", "C": "blue"}
    trace = Trace("Color?", "red", choices, "B", False)
    (query, labels, index), (_, _, path) = _supervision(trace, random.Random(0))
    assert "green" in query and labels[index] == "B" and path == 1
    # This seed's first draw is below the 10% missing-answer threshold.
    (query, labels, index), _ = _supervision(trace, random.Random(31))
    assert "green" not in query and index == len(labels) - 1
    assert choices["B"] == "green"
    missing = Trace("Color?", "pink", choices, None, True)
    (_, labels, index), (_, _, path) = _supervision(missing, rng)
    assert index == len(labels) - 1 and path == 0


def test_gate_is_scoped_and_exception_safe():
    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(2, 2, bias=False)
    reader = GatedLoRA(model, rank=1, alpha=2)
    x = torch.ones(1, 2)
    base = model.q_proj(x)
    with reader.enabled():
        torch.testing.assert_close(model.q_proj(x), base)
    with torch.no_grad():
        for weight in reader.parameters():
            weight.fill_(1)
    with pytest.raises(RuntimeError, match="interrupted"), reader.enabled():
        with reader.enabled():
            torch.testing.assert_close(model.q_proj(x), base + 4)
        torch.testing.assert_close(model.q_proj(x), base + 4)
        raise RuntimeError("interrupted")
    assert torch.equal(model.q_proj(x), base)
    reader.detach()


def test_training_roundtrip_and_prefix_isolation(tmp_path):
    config = transformers.Qwen3Config(
        vocab_size=128,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=512,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = transformers.Qwen3ForCausalLM(config).eval()
    tokens = CharacterTokenizer()
    trace = Trace("Sum?", "2+2=4", {"A": "4", "B": "5"}, "A", True)
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    query = answer_query(trace.candidates)
    base = HFBackend(model, tokens).start(trace.prompt)
    raw = base.query_logits(*query)
    output = tmp_path / "reader.safetensors"
    losses = train_reader(
        model,
        tokens,
        [trace],
        output,
        steps=2,
        batch_size=1,
        learning_rate=0.005,
        rank=2,
        alpha=4,
        seed=10,
    )
    assert len(losses) == 2 and all(math.isfinite(x) and x > 0 for x in losses)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())

    reader = GatedLoRA.load(model, output)
    assert len(reader.targets) == 7
    calibrated = HFBackend(model, tokens, reader=reader).start(trace.prompt)
    assert calibrated.query_logits(*query) != pytest.approx(raw)
    assert base.query_logits(*query) == pytest.approx(raw)
    calibrated.append(trace.reasoning)
    base.append(trace.reasoning)
    assert torch.equal(calibrated._next, base._next)
    reader.detach()
