from __future__ import annotations

import torch
import torch.nn.functional as F


def filter_logits(logits: torch.Tensor, top_k: int | None = None, top_p: float | None = None) -> torch.Tensor:
    """Return logits (B, V) with everything outside the top-k and/or top-p nucleus set to -inf."""
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, order = torch.sort(logits, descending=True)
        probs = sorted_logits.softmax(dim=-1)
        # Drop a token once the more likely tokens before it already cover top_p of the mass
        drop = probs.cumsum(dim=-1) - probs >= top_p
        drop[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None,
             generator: torch.Generator | None = None) -> torch.Tensor:
    """Return idx (B, T) extended by max_new_tokens sampled tokens; temperature=0 is greedy."""
    was_training = model.training
    model.eval()
    ctx_len = getattr(model, "context_length", None)
    try:
        for _ in range(max_new_tokens):
            # Feed at most context_length tokens; only the scores at the last position are used
            idx_cond = idx if ctx_len is None else idx[:, -ctx_len:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :].float()
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = filter_logits(logits / temperature, top_k, top_p)
                next_id = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)
            idx = torch.cat([idx, next_id], dim=1)
    finally:
        model.train(was_training)
    return idx


def sample_text(model, tokenizer, prompt: str = "\n", max_new_tokens: int = 500,
                temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None,
                seed: int = 0, device: str | torch.device = "cpu") -> str:
    """Return prompt plus max_new_tokens generated characters, reproducible for a given seed."""
    gen = torch.Generator(device=device).manual_seed(seed)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = generate(model, idx, max_new_tokens, temperature, top_k, top_p, gen)
    return tokenizer.decode(out[0].tolist())
