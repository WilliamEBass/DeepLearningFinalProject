from __future__ import annotations

from pathlib import Path

import torch

from .bigram import BigramLM

MODEL_REGISTRY = {
    "bigram": BigramLM,
}


def build_model(cfg: dict, vocab_size: int) -> torch.nn.Module:
    """Return the model named by cfg['model'], built with vocab_size and cfg['model_args']."""
    name = cfg["model"]
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](vocab_size=vocab_size, **cfg.get("model_args", {}))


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
