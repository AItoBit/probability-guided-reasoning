"""Local decoder-only Transformers backend with isolated probability readouts."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from copy import deepcopy
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .types import Chunk, Sampling

if TYPE_CHECKING:
    from .lora import GatedLoRA


def label_ids(tokenizer, labels: Sequence[str]) -> list[int]:
    """Resolve the single-token choices used in the paper's bracket prompts."""
    ids = []
    for label in labels:
        tokens = tokenizer.encode(label, add_special_tokens=False)
        if len(tokens) != 1 or tokens[0] == getattr(tokenizer, "unk_token_id", None):
            raise ValueError(f"Readout label {label!r} must be a single known token")
        ids.append(tokens[0])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Readout labels must map to distinct tokens")
    return ids


def _sample(logits: torch.Tensor, sampling: Sampling, rng: torch.Generator) -> int:
    if sampling.temperature == 0:
        return logits.argmax().item()
    if sampling.top_k:
        scores, indices = logits.topk(min(sampling.top_k, logits.numel()))
    else:
        scores, indices = logits.sort(descending=True)
    probs = (scores.float() / sampling.temperature).softmax(dim=-1)
    if sampling.top_p < 1:
        # Retain the token that crosses the cumulative probability threshold.
        probs = probs.masked_fill(probs.cumsum(0) - probs >= sampling.top_p, 0)
    # A private CPU generator also works with MPS and never changes global RNG state.
    index = torch.multinomial(probs.cpu(), 1, generator=rng).item()
    return indices[index].item()


class HFBackend:
    """Share one frozen text model and sampling stream across independent paths."""

    def __init__(self, model, tokenizer, *, seed: int = 0, reader: GatedLoRA | None = None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.reader = reader
        self.rng = torch.Generator().manual_seed(seed)
        self.device = model.get_input_embeddings().weight.device
        self.eos = set()
        for config in (tokenizer, model.config, getattr(model, "generation_config", None)):
            ids = getattr(config, "eos_token_id", None)
            if ids is not None:
                self.eos.update([ids] if isinstance(ids, int) else ids)
        # Avoid materializing prompt_length x vocabulary logits on long prefills.
        self._kwargs = {}
        if "logits_to_keep" in signature(model.forward).parameters:
            self._kwargs["logits_to_keep"] = 1

    @classmethod
    def from_pretrained(
        cls, name: str, *, device: str = "auto", seed: int = 0, adapter: str | Path | None = None
    ) -> HFBackend:
        """Load a local directory or Hub model, optionally with a trained reader."""
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu" and torch.backends.mps.is_available():
                device = "mps"
        tokenizer = AutoTokenizer.from_pretrained(name)
        dtype = torch.float32 if str(device).startswith("cpu") else "auto"
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
        reader = None
        if adapter is not None:
            from .lora import GatedLoRA

            reader = GatedLoRA.load(model, adapter)
        return cls(model, tokenizer, seed=seed, reader=reader)

    def format_prompt(self, question: str, prefix: str) -> str:
        """Use non-thinking chat mode when a template is available."""
        if not getattr(self.tokenizer, "chat_template", None):
            return question + "\n" + prefix
        return (
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + prefix
        )

    def start(self, prompt: str) -> HFSession:
        """Prefill a raw prompt, retaining its KV cache for generation and readout."""
        return HFSession(self, prompt)


class HFSession:
    """One path. Only generation and explicit appends can change its prefix."""

    def __init__(self, backend: HFBackend, prompt: str):
        self.backend = backend
        self.generated_ids: list[int] = []
        bos = getattr(backend.tokenizer, "bos_token", None)
        ids = backend.tokenizer.encode(
            prompt, add_special_tokens=not (bos and prompt.startswith(bos))
        )
        with torch.no_grad():
            self._next, self._cache = self._forward(ids, None)

    def _forward(self, ids: Sequence[int], cache):
        if not len(ids):
            raise ValueError("The model needs at least one input token")
        inputs = torch.tensor([list(ids)], dtype=torch.long, device=self.backend.device)
        output = self.backend.model(
            input_ids=inputs, past_key_values=cache, use_cache=True, **self.backend._kwargs
        )
        if output.past_key_values is None:
            raise ValueError("This backend requires a causal language model with a KV cache")
        return output.logits[0, -1].clone(), output.past_key_values

    @property
    def generated_text(self) -> str:
        return self.backend.tokenizer.decode(self.generated_ids, skip_special_tokens=True)

    @torch.no_grad()
    def append_ids(self, ids: Sequence[int]) -> None:
        """Extend the prefix with known trace tokens, with the reader disabled."""
        if len(ids):
            self._next, self._cache = self._forward(ids, self._cache)
            self.generated_ids.extend(ids)

    def append(self, text: str) -> None:
        """Insert a forced completion prefix without sampling tokens."""
        self.append_ids(self.backend.tokenizer.encode(text, add_special_tokens=False))

    @torch.no_grad()
    def generate(self, max_tokens: int, sampling: Sampling, *, stop: str | None = None) -> Chunk:
        """Continue for up to max_tokens. EOS is charged but excluded from the prefix."""
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        start = len(self.generated_ids)
        for count in range(1, max_tokens + 1):
            token = _sample(self._next, sampling, self.backend.rng)
            if token in self.backend.eos:
                return Chunk(tokens=count, finished=True)
            self.append_ids([token])
            if stop and stop in self.backend.tokenizer.decode(
                self.generated_ids[start:], skip_special_tokens=True
            ):
                return Chunk(tokens=count, finished=True)
        return Chunk(tokens=max_tokens, finished=False)

    def query_tensor(
        self, query: str, labels: Sequence[str], *, native: bool = False
    ) -> torch.Tensor:
        """Score a temporary suffix, retaining reader gradients during calibration."""
        tokenizer = self.backend.tokenizer
        ids = tokenizer.encode(query, add_special_tokens=False)
        choices = label_ids(tokenizer, labels)
        # Transformers caches mutate during a forward pass. Fork before each query
        # so even exceptions or multiple outstanding backward passes are isolated.
        cache = deepcopy(self._cache)
        reader = None if native else self.backend.reader
        with reader.enabled() if reader is not None else nullcontext():
            logits, _ = self._forward(ids, cache)
        return logits[choices].float()

    @torch.no_grad()
    def query_logits(self, query: str, labels: Sequence[str]) -> list[float]:
        """Return unnormalized option logits without drawing or committing a token."""
        return self.query_tensor(query, labels).tolist()

    @torch.no_grad()
    def native_query_logits(self, query: str, labels: Sequence[str]) -> list[float]:
        """Keep baseline self-verification independent of the trained PGR reader."""
        return self.query_tensor(query, labels, native=True).tolist()
