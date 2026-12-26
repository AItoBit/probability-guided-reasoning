# Probability-Guided Reasoning

A Python implementation of the text reasoning algorithm in [Wang et al., *Probability-Guided Reasoning: A New Elastic Test-Time Reasoning Paradigm*](https://arxiv.org/abs/2612.29759v1).

At a checkpoint, the model estimates **which answer is correct** and **whether continuing the current path will work**. The controller can end a path early, discard it, or continue. At the end it combines the entire answer distribution from each valid path, weighted by that path's estimated chance of success.

This is an independent implementation. It includes a dependency-free controller, a local Transformers backend, optional gated LoRA calibration and an evaluation CLI. It targets text questions with multiple-choice or short open answers.

## Try it without a model

Use Python 3.10 or later in a virtual environment. From the repository root, run

```sh
python -m pip install -e .
python -m pgr demo
```

The example uses synthetic logits for the question **What is 6 + 4?** The initial read drops D (20). The first attempt stops after two tokens with a path probability of 0.10. The next two attempts finish after four tokens each.

| Path | Emitted | Weight | A (9) | B (10) | C (11) | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | A | 0.80 | 0.51 | 0.42 | 0.05 | 0.02 |
| 3 | C | 0.90 | 0.04 | 0.41 | 0.53 | 0.02 |
| **Weighted sum** | | | **0.444** | **0.705** | **0.517** | |

**B wins** even though neither path emitted B. Its score is `0.80 × 0.42 + 0.90 × 0.41 = 0.705`. The total cost is ten generated tokens, including the discarded attempt. Run `pgr demo --budget 5` to see the controller use an unfinished path.

## Run a language model

Install the model dependencies. A model identifier downloads weights on first use. A local checkpoint directory also works.

```sh
python -m pip install -e ".[model]"
pgr solve "Which planet is closest to the Sun?" --choice Mercury --choice Earth --choice Venus --model Qwen/Qwen3-1.7B --paths 2 --budget 512 --seed 7
pgr solve "How many minutes are in two hours? Answer in digits." --model Qwen/Qwen3-1.7B --quick-samples 4 --quick-tokens 12 --budget 512
```

The CLI assigns letters in argument order. Omit all `--choice` flags for open questions. The JSON result includes the predicted letter or answer text, the initial distribution, retained candidates, each checkpoint decision, weighted scores and generated token counts. A missing prediction is `null`.

The backend runs one decoder-only model on one device. It uses a chat template when available and requests non-thinking mode. Pass `--device cpu` to force CPU execution. CPU weights use float32, so allow about four bytes per parameter plus working memory. Check that the prompt, generation and longest query fit the model's context window.

### Python API

```python
from pgr import Config, solve
from pgr.hf import HFBackend

backend = HFBackend.from_pretrained("Qwen/Qwen3-1.7B", seed=7)
result = solve(
    backend,
    "Which planet is closest to the Sun?",
    {"A": "Mercury", "B": "Earth", "C": "Venus"},
    Config(paths=2, budget=512, checkpoints=(64, 128, 256)),
)
print(result.answer, result.tokens)
for path in result.paths:
    print(path.end.action, path.end.path_probability, path.final_answer)
```

## Control a run

| Option | Default | Meaning |
| --- | ---: | --- |
| `--paths` | 1 | Target number of valid paths |
| `--budget` | unset | Hard limit across quick answers, attempts and greedy completions |
| `--max-attempts` | 4 × paths | Retry limit, including failed paths |
| `--max-path-tokens` | 4096 | Per-path generation cap before optional answer completion |
| `--completion-tokens` | 16 | Extra greedy tokens if the final answer could not be parsed |
| `--succeed` | 0.70 | Stop if an explicit candidate reaches this probability |
| `--fail` | 0.20 | Discard an unfinished path below this path probability |
| `--rho` | 0.95 | Cumulative probability target for initial filtering |
| `--quick-samples` | 16 | Direct samples to seed the open answer set |
| `--max-candidates` | 8 | Open answer clusters retained at a time |

The budget counts generated tokens. Model prefills and temporary probability queries still require compute and memory. `--budget 0` allows a closed question to use the initial read alone. With no open candidates and no remaining budget, the controller abstains.

See [Algorithm and implementation choices](docs/method.md) for formulas, model requirements and fallback behavior. Run `pgr solve --help` for sampling controls.

## Calibrate a reader

This step is optional. The following small example exercises collection, training and reloading. Use separate training and held-out questions for any performance study.

```sh
pgr collect examples/questions.jsonl --model Qwen/Qwen3-1.7B --paths 2 --max-path-tokens 128 --output runs/traces.jsonl
pgr train runs/traces.jsonl --model Qwen/Qwen3-1.7B --steps 2 --batch-size 1 --rank 4 --alpha 16 --output runs/reader.safetensors
pgr solve "What is 3 + 5?" --choice 7 --choice 8 --model Qwen/Qwen3-1.7B --adapter runs/reader.safetensors --budget 256
```

Input records need a question and a string `gold`. For [multiple choice](examples/questions.jsonl), give the correct letter and a dictionary of options. For [open questions](examples/open.jsonl), give the reference string. Collection stores the prompt and sampled text locally. Keep private datasets, traces and weights out of commits. Each output command expects a new filename.

## Compare with voting

```sh
pgr benchmark examples/questions.jsonl --model Qwen/Qwen3-1.7B --paths 2 --max-path-tokens 128 --budget 256 --output runs/predictions.jsonl
pgr evaluate runs/predictions.jsonl
```

The two votes use the same complete paths. PGR samples independently. The [evaluation guide](docs/evaluation.md) includes an offline example and explains accuracy, abstentions, generated tokens and calibration error.

## Development

```sh
python -m pip install -e ".[dev,model]"
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Tests run offline. Model tests construct a tiny random Qwen3 locally and check cache isolation, adapter gating and a full training and inference round trip. Install only `.[dev]` for the controller and evaluation tests.

## Scope

The implementation follows Algorithm 1 and the text-model procedures in Sections 3–5 and Appendix C of the linked paper. It uses sequential Transformers inference and exact string grading. It does not include the authors' weights, packed vLLM execution, multimodal or agent benchmarks, or a reproduction of their published accuracy and efficiency results. Raw probabilities can be poorly calibrated. Validate the thresholds and reader on your own held-out data.
