"""Command-line entry points for the controller, data collection and training."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from string import ascii_uppercase

from .datasets import benchmark, collect
from .demo import demo
from .engine import solve
from .evaluation import evaluate
from .types import Config, Sampling


def _model_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="Local model directory or Hugging Face ID")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, mps or torch device")
    parser.add_argument("--seed", type=int, default=0)


def _sampling_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--paths", type=int, default=1)
    parser.add_argument("--max-path-tokens", type=int, default=4096)
    parser.add_argument("--completion-tokens", type=int, default=16)
    parser.add_argument("--quick-samples", type=int, default=16)
    parser.add_argument("--quick-tokens", type=int, default=32)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)


def _control_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--adapter", type=Path, help="Reader safetensors file")
    parser.add_argument("--budget", type=int, help="Total generated tokens for PGR per question")
    parser.add_argument(
        "--max-attempts", type=int, help="Includes discarded paths (default 4 times --paths)"
    )
    parser.add_argument("--succeed", type=float, default=0.7)
    parser.add_argument("--fail", type=float, default=0.2)
    parser.add_argument("--rho", type=float, default=0.95)
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="*",
        default=Config().checkpoints,
        help="Increasing token offsets, or pass this flag alone for end-only reads",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pgr", description="Probability-Guided Reasoning")
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="Run the synthetic example offline")
    example.add_argument("--budget", type=int)
    run = commands.add_parser("solve", help="Answer one question")
    run.add_argument("question")
    run.add_argument("--choice", action="append", help="Repeat in A, B, C order. Omit for open QA")
    score = commands.add_parser("evaluate", help="Score recorded predictions offline")
    score.add_argument("input", type=Path)
    sample = commands.add_parser("collect", help="Sample training paths from a labeled dataset")
    compare = commands.add_parser("benchmark", help="Record baseline paths and PGR predictions")
    train = commands.add_parser("train", help="Calibrate a gated reader on sampled paths")
    for cmd in (sample, compare, train):
        cmd.add_argument("input", type=Path, help="Input JSON Lines file")
        cmd.add_argument("--output", type=Path, required=True)
    for cmd in (run, sample, compare, train):
        _model_flags(cmd)
    for cmd in (run, sample, compare):
        _sampling_flags(cmd)
    for cmd in (run, compare):
        _control_flags(cmd)
    train.add_argument("--steps", type=int, default=600)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--rank", type=int, default=32)
    train.add_argument("--alpha", type=float, default=128)
    return parser


def _config(args: argparse.Namespace) -> Config:
    extra = {}
    if args.command != "collect":
        extra = dict(
            checkpoints=tuple(args.checkpoints),
            budget=args.budget,
            max_attempts=args.max_attempts,
            succeed=args.succeed,
            fail=args.fail,
            rho=args.rho,
        )
    return Config(
        paths=args.paths,
        max_path_tokens=args.max_path_tokens,
        completion_tokens=args.completion_tokens,
        quick_samples=args.quick_samples,
        quick_tokens=args.quick_tokens,
        max_candidates=args.max_candidates,
        sampling=Sampling(args.temperature, args.top_p, args.top_k),
        **extra,
    )


def _rows(path: Path):
    with path.open(encoding="utf-8-sig") as source:
        for index, line in enumerate(source, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}, line {index}: {exc.msg}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}, line {index}: expected an object")
                yield row


def _run(args: argparse.Namespace) -> dict:
    if args.command == "demo":
        return asdict(demo(args.budget))
    if args.command == "evaluate":
        return evaluate(_rows(args.input))

    if args.command != "solve":
        if not args.input.is_file():
            raise ValueError(f"Cannot read {args.input}")
        if args.output.exists():
            raise ValueError(f"{args.output} already exists. Choose a new output file.")
    if args.command != "train":
        config = _config(args)
    if args.command == "solve" and args.choice and len(args.choice) > 25:
        raise ValueError("Provide at most 25 choices")

    try:
        from .hf import HFBackend
    except ImportError as exc:
        raise RuntimeError(f"Model support requires pip install '.[model]' ({exc})") from exc
    backend = HFBackend.from_pretrained(
        args.model, device=args.device, seed=args.seed, adapter=getattr(args, "adapter", None)
    )
    if args.command == "solve":
        choices = dict(zip(ascii_uppercase, args.choice, strict=False)) if args.choice else None
        return asdict(solve(backend, args.question, choices, config))
    if args.command == "train":
        from .calibration import Trace, train_reader

        traces = (Trace(**row) for row in _rows(args.input))
        losses = train_reader(
            backend.model,
            backend.tokenizer,
            traces,
            args.output,
            seed=args.seed,
            steps=args.steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            rank=args.rank,
            alpha=args.alpha,
        )
        return {"reader": str(args.output), "steps": len(losses), "last_loss": losses[-1]}

    generate = collect if args.command == "collect" else benchmark
    args.output.parent.mkdir(exist_ok=True, parents=True)
    records = generate(backend, _rows(args.input), config)
    first = next(records, None)
    if first is None:
        raise ValueError("No input questions")
    count = 1
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(first), file=out)
        for record in records:
            print(json.dumps(record), file=out)
            count += 1
    return {"output": str(args.output), "records": count}


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    try:
        result = _run(parser.parse_args(argv))
    except (ValueError, TypeError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
