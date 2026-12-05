from __future__ import annotations

import contextlib
import math
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def autocast_context(device: torch.device, dtype: str) -> contextlib.AbstractContextManager:
    """Return a CUDA autocast context for dtype, or a no-op on CPU or with dtype='float32'."""
    if device.type != "cuda" or dtype == "float32":
        return contextlib.nullcontext()
    if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        dtype = "float16"
    return torch.autocast(device_type="cuda", dtype=getattr(torch, dtype))


def lr_at(step: int, cfg: dict) -> float:
    """Return the learning rate at step: linear warmup, then cosine decay from lr to min_lr."""
    lr, min_lr = cfg["lr"], cfg["min_lr"]
    warmup, decay_iters = cfg["warmup_iters"], cfg["lr_decay_iters"]
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / (warmup + 1)
    if step >= decay_iters:
        return min_lr
    ratio = (step - warmup) / max(1, decay_iters - warmup)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (lr - min_lr)


def configure_optimizer(model: torch.nn.Module, cfg: dict, device: torch.device) -> torch.optim.AdamW:
    """Return AdamW with weight decay on parameters of dim >= 2 only."""
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]),
                             fused=(device.type == "cuda"))
