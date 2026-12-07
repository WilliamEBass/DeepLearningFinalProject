from __future__ import annotations

import inspect
from pathlib import Path

import torch

from .bigram import BigramLM
from .gpt import GPT
from .lstm import CharLSTM

MODEL_REGISTRY = {
    "bigram": BigramLM,
    "gpt": GPT,
    "lstm": CharLSTM,
}


def build_model(cfg: dict, vocab_size: int) -> torch.nn.Module:
    """Return the model named by cfg['model']; constructors that take block_size get cfg['block_size']."""
    name = cfg["model"]
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Available: {sorted(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[name]
    kwargs = dict(cfg.get("model_args", {}))
    if "block_size" in inspect.signature(cls).parameters:
        if "block_size" in kwargs:
            raise ValueError("Set block_size at the top level of the config, not in model_args")
        kwargs["block_size"] = cfg["block_size"]
    return cls(vocab_size=vocab_size, **kwargs)


def count_parameters(model: torch.nn.Module) -> int:
    """Return the number of unique parameters (tied weights count once)."""
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(path: str | Path,
                    device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict]:
    """Return (model in eval mode, checkpoint dict) for a checkpoint saved by train.py."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"], vocab_size=len(ckpt["chars"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt
