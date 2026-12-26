"""Offline tests using a randomly initialized Qwen3 and character vocabulary."""

import json
import string

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from pgr.cli import main
from pgr.hf import HFBackend, label_ids
from pgr.lora import GatedLoRA
from pgr.types import Chunk, Sampling


@pytest.fixture(scope="module")
def components():
    vocab = {char: i for i, char in enumerate(["<unk>", *string.printable])}
    raw = tokenizers.Tokenizer(tokenizers.models.BPE(vocab, [], unk_token="<unk>"))
    raw.decoder = tokenizers.decoders.Fuse()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>")
    config = transformers.Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=256,
        eos_token_id=None,
        bos_token_id=None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = transformers.Qwen3ForCausalLM(config).eval()
    return model, tokenizer


def test_query_matches_full_forward_and_preserves_generation(components):
    model, tokenizer = components
    backend = HFBackend(model, tokenizer, seed=10)
    session = backend.start("Question")
    session.append("Answer")
    query = "Decision: ["
    labels = ["B", "A"]
    actual = session.query_logits(query, labels)
    with torch.no_grad():
        ids = torch.tensor([tokenizer.encode("QuestionAnswer" + query)])
        expected = model(ids).logits[0, -1, label_ids(tokenizer, labels)]
    torch.testing.assert_close(torch.tensor(actual), expected)
    assert session.generated_text == "Answer"

    sampling = Sampling(temperature=0.7, top_p=0.8, top_k=20)
    session.generate(2, sampling)
    session.query_logits("Second query", labels)
    session.generate(3, sampling)
    control = HFBackend(model, tokenizer, seed=10).start("Question")
    control.append("Answer")
    assert control.generate(5, sampling) == Chunk(tokens=5, finished=False)
    assert session.generated_ids == control.generated_ids


def test_stop_eos_and_recovery(components):
    backend = HFBackend(*components)
    path = backend.start("Question")
    greedy = Sampling(temperature=0, top_p=1, top_k=0)
    # Force deterministic next-token events independent of library initializers.
    stop_id = backend.tokenizer.encode("}")[0]
    path._next[stop_id] = 100.0
    assert path.generate(3, greedy, stop="}") == Chunk(tokens=1, finished=True)
    backend.eos.add(path._next.argmax().item())
    assert path.generate(3, greedy) == Chunk(tokens=1, finished=True)
    path.append("Forced")
    assert path.generated_text == "}Forced"
    assert path.generate(0, greedy) == Chunk(tokens=0, finished=False)


@pytest.mark.parametrize("labels", [[], ["A", "A"], ["AA"], ["\u2603"]])
def test_invalid_readout_tokens(components, labels):
    with pytest.raises(ValueError, match="Readout label"):
        label_ids(components[1], labels)


def test_load_local_checkpoint(components, tmp_path):
    model, tokenizer = components
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    loaded = HFBackend.from_pretrained(str(tmp_path), device="cpu")
    actual = loaded.start("Question").query_logits("[", ["A", "B"])
    expected = HFBackend(*components).start("Question").query_logits("[", ["A", "B"])
    assert actual == pytest.approx(expected)

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(42)
        reader = GatedLoRA(loaded.model, rank=2, alpha=4)
        for param in reader.parameters():
            param.normal_(std=0.1)
        path = tmp_path / "reader.safetensors"
        reader.save(path)
        reader.detach()
        calibrated = HFBackend.from_pretrained(str(tmp_path), device="cpu", adapter=path)

    session = calibrated.start("Question")
    assert session.query_logits("[", ["A", "B"]) != pytest.approx(expected)
    assert session.native_query_logits("[", ["A", "B"]) == pytest.approx(expected)
    control = loaded.start("Question")
    for branch in (control, session):
        branch.generate(3, Sampling(temperature=0))
    assert session.generated_ids == control.generated_ids
    torch.testing.assert_close(session._next, control._next)


def test_offline_cli_training_and_inference(components, tmp_path, capsys):
    """Train and evaluate a tiny saved model through the public commands."""
    model, tokenizer = components
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    model_flags = ["--model", str(tmp_path), "--device", "cpu"]
    sampling = [*model_flags, "--max-path-tokens", "3", "--completion-tokens", "1"]
    source = tmp_path / "input.jsonl"
    traces = tmp_path / "samples.jsonl"
    adapter = tmp_path / "reader.safetensors"
    log = tmp_path / "results.jsonl"
    item = {"question": "2+2?", "choices": {"A": "3", "B": "4"}, "gold": "B"}
    source.write_text(json.dumps(item), encoding="utf-8")

    def run(*argv):
        main(list(argv))
        return json.loads(capsys.readouterr().out)

    assert run("collect", str(source), *sampling, "--output", str(traces))["records"] == 1
    trained = run(
        "train",
        str(traces),
        *model_flags,
        "--output",
        str(adapter),
        "--steps",
        "1",
        "--batch-size",
        "1",
        "--rank",
        "2",
        "--alpha",
        "4",
    )
    assert trained["last_loss"] > 0
    run(
        "benchmark",
        str(source),
        *sampling,
        "--output",
        str(log),
        "--adapter",
        str(adapter),
        "--budget",
        "2",
        "--checkpoints",
        "1",
    )
    summary = run("evaluate", str(log))
    assert summary["questions"] == 1 and summary["pgr"]["total_tokens"] <= 2
    answer = run("solve", "2+2?", *sampling, "--choice", "3", "--choice", "4", "--budget", "0")
    assert answer["tokens"] == 0 and answer["answer"] in ("A", "B")
