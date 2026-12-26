"""Low-rank adapters that apply only during a temporary readout forward pass."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

_PROJECTIONS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "out_proj",
    "qkv_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "fc1",
    "fc2",
}


class GatedLoRA(nn.Module):
    """Attach independent, initially zero updates to a frozen causal LM.

    Construct the reader after placing the model on its inference device.
    Only the adapter weights belong to this module. The gate is local to the
    current execution context, and is off by default, including during prefill.
    """

    def __init__(self, model: nn.Module, rank: int = 32, alpha: float = 128):
        super().__init__()
        if type(rank) is not int or rank < 1:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        targets = {
            name: layer
            for name, layer in model.named_modules()
            if isinstance(layer, nn.Linear) and name.rsplit(".", 1)[-1] in _PROJECTIONS
        }
        if not targets:
            raise ValueError("No supported attention or MLP linear projections found")

        model.requires_grad_(False)
        self.rank, self.alpha = rank, alpha
        self.targets = list(targets)
        self._active = ContextVar("pgr_readout", default=False)
        self.adapters = nn.ModuleList()
        for layer in targets.values():
            # Keep optimizer state and small low-rank updates in full precision.
            params = {"bias": False, "device": layer.weight.device, "dtype": torch.float32}
            down = nn.Linear(layer.in_features, rank, **params)
            up = nn.Linear(rank, layer.out_features, **params)
            nn.init.zeros_(up.weight)
            self.adapters.append(nn.Sequential(down, up))

        self._hooks = [
            layer.register_forward_hook(partial(self._apply_update, adapter))
            for layer, adapter in zip(targets.values(), self.adapters, strict=True)
        ]

    def _apply_update(self, adapter, layer, inputs, output: Tensor) -> Tensor:
        if not self._active.get():
            return output
        delta = adapter(inputs[0].to(adapter[0].weight.dtype)) * (self.alpha / self.rank)
        return output + delta.to(output.dtype)

    @contextmanager
    def enabled(self) -> Iterator[None]:
        """Enable the reader for the query tokens only, even on nested calls."""
        if not self._hooks:
            raise RuntimeError("Reader has been detached")
        token = self._active.set(True)
        try:
            yield
        finally:
            self._active.reset(token)

    def detach(self) -> None:
        """Remove the hooks while keeping the backbone frozen."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def save(self, path: str | Path) -> None:
        """Write just the adapter parameters and target layout to a safetensors file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "rank": str(self.rank),
            "alpha": str(self.alpha),
            "targets": json.dumps(self.targets),
        }
        save_file(self.state_dict(), str(path), metadata=metadata)

    @classmethod
    def load(cls, model: nn.Module, path: str | Path) -> GatedLoRA:
        """Attach a saved reader to the same backbone architecture."""
        with safe_open(str(path), framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
            if not {"rank", "alpha", "targets"} <= metadata.keys():
                raise ValueError("File does not contain a PGR reader")
            keys = file.keys()
            state = {key: file.get_tensor(key) for key in keys}
        rank = int(metadata["rank"])
        if "adapters.0.0.weight" not in state or state["adapters.0.0.weight"].size(0) != rank:
            raise ValueError("Reader rank does not match the saved weights")
        reader = cls(model, rank=rank, alpha=float(metadata["alpha"]))
        try:
            if reader.targets != json.loads(metadata["targets"]):
                raise ValueError("Reader projections do not match the model")
            reader.load_state_dict(state, strict=True)
        except Exception:
            reader.detach()
            raise
        return reader.eval()
