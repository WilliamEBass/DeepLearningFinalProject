from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, data: torch.Tensor, block_size: int, batch_size: int = 64,
             device: str | torch.device = "cpu", max_windows: int | None = None,
             autocast: contextlib.AbstractContextManager | None = None) -> dict:
    """Return token-weighted loss, bpc, ppl and token count over non-overlapping windows of data."""
    ctx = autocast if autocast is not None else contextlib.nullcontext()
    was_training = model.training
    model.eval()

    n_targets = len(data) - 1
    n_full = n_targets // block_size
    starts = torch.arange(n_full) * block_size
    tail = n_targets - n_full * block_size
    if max_windows is not None and max_windows < n_full:
        starts = starts[torch.linspace(0, n_full - 1, max_windows).round().long()]
        tail = 0

    offsets = torch.arange(block_size + 1)
    total_loss, total_tokens = 0.0, 0
    try:
        for i in range(0, len(starts), batch_size):
            s = starts[i:i + batch_size]
            chunk = data[(s[:, None] + offsets).to(data.device)].to(device)
            x, y = chunk[:, :-1], chunk[:, 1:]
            with ctx:
                logits, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                                   reduction="sum")
            total_loss += loss.item()
            total_tokens += y.numel()

        if tail > 0 and n_targets >= block_size:
            s = n_targets - block_size
            x = data[s:s + block_size].to(device)[None]
            y = data[s + 1:s + block_size + 1].to(device)[None]
            with ctx:
                logits, _ = model(x)
            per_tok = F.cross_entropy(logits.float()[0], y[0], reduction="none")
            total_loss += per_tok[-tail:].sum().item()
            total_tokens += tail
    finally:
        model.train(was_training)

    mean = total_loss / total_tokens
    return {"loss": mean, "bpc": mean / math.log(2), "ppl": math.exp(mean), "tokens": total_tokens}
