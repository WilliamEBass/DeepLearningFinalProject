from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
    """Return idx (B, T) extended by max_new_tokens sampled tokens; temperature=0 is greedy."""
    was_training = model.training
    model.eval()
    ctx_len = getattr(model, "context_length", None)
    try:
        for _ in range(max_new_tokens):
            idx_cond = idx if ctx_len is None else idx[:, -ctx_len:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :].float()
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                next_id = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)
            idx = torch.cat([idx, next_id], dim=1)
    finally:
        model.train(was_training)
    return idx


def sample_text(model, tokenizer, prompt: str = "\n", max_new_tokens: int = 500,
                temperature: float = 1.0, top_k: int | None = None, seed: int = 0,
                device: str | torch.device = "cpu") -> str:
    """Return prompt plus max_new_tokens generated characters, reproducible for a given seed."""
    gen = torch.Generator(device=device).manual_seed(seed)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = generate(model, idx, max_new_tokens, temperature, top_k, gen)
    return tokenizer.decode(out[0].tolist())
