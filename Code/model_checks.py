from __future__ import annotations

import argparse
import copy
import math

import torch

from core.config import load_config
from core.data import load_split, load_tokenizer
from core.sampling import generate
from core.utils import autocast_context, resolve_device, set_seed
from models import build_model, count_parameters


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        raise SystemExit(1)


def main() -> None:
    p = argparse.ArgumentParser(description="Correctness checks for a model before a full training run.")
    p.add_argument("--config", required=True, help="path to a JSON config in configs/")
    p.add_argument("--overfit-steps", type=int, default=300, help="steps for the single-batch overfit test")
    args = p.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    tok = load_tokenizer(cfg["dataset"])
    V = tok.vocab_size
    model = build_model(cfg, V).to(device)
    ctx = getattr(model, "context_length", None)
    print(f"{cfg['model']}: {count_parameters(model):,} parameters, context length {ctx}, device {device}")

    train = load_split("train", cfg["dataset"])
    T = cfg["block_size"]
    x = train[:4 * (T + 1)].view(4, T + 1)[:, :-1].to(device)
    y = train[:4 * (T + 1)].view(4, T + 1)[:, 1:].to(device)

    model.eval()
    with torch.no_grad():
        logits, loss = model(x, y)
    check("output shape is (B, T, vocab)", logits.shape == (4, T, V), str(tuple(logits.shape)))
    check("initial loss is close to ln(vocab)", abs(loss.item() - math.log(V)) < 0.25,
          f"{loss.item():.3f} vs {math.log(V):.3f}")

    # Changing the character at position t must leave every earlier prediction unchanged
    t = T // 2
    x2 = x.clone()
    x2[:, t] = (x2[:, t] + 1) % V
    with torch.no_grad():
        logits2, _ = model(x2)
    check("causal: changing position t leaves positions < t unchanged",
          torch.allclose(logits[:, :t], logits2[:, :t], atol=1e-5))
    if ctx is not None and ctx > 1:
        check("causal: position t itself does change", not torch.allclose(logits[:, t], logits2[:, t]))
        try:
            model(torch.zeros(1, ctx + 1, dtype=torch.long, device=device))
            too_long_rejected = False
        except ValueError:
            too_long_rejected = True
        check("input longer than the context length is rejected", too_long_rejected)

    if hasattr(model, "attention_maps"):
        maps = model.attention_maps(x[:1])
        upper = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)
        row_sums = maps.sum(-1)
        check("attention maps have shape (layer, B, head, T, T)",
              maps.dim() == 5 and maps.shape[-2:] == (T, T), str(tuple(maps.shape)))
        check("attention rows sum to 1", torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4))
        check("no attention to future positions", maps[..., upper].abs().max().item() == 0.0)

    if device.type == "cuda":
        with torch.no_grad(), autocast_context(device, cfg["dtype"]):
            logits_mp, loss_mp = model(x, y)
        check(f"{cfg['dtype']} autocast forward is finite and close to float32",
              torch.isfinite(logits_mp).all().item() and abs(loss_mp.item() - loss.item()) < 0.05)

    gen = torch.Generator(device=device).manual_seed(0)
    out = generate(model, x[:1, :8], max_new_tokens=20, generator=gen)
    check("generation appends the requested number of tokens", out.shape == (1, 28))

    if ctx == 1:
        print("Skipping the overfit test: a bigram cannot memorise a sequence.")
        return
    if args.overfit_steps <= 0:
        return

    # A model with no dropout should memorise one small batch almost perfectly
    overfit_cfg = copy.deepcopy(cfg)
    if "dropout" in overfit_cfg["model_args"]:
        overfit_cfg["model_args"]["dropout"] = 0.0
    set_seed(cfg["seed"])
    small = build_model(overfit_cfg, V).to(device).train()
    opt = torch.optim.AdamW(small.parameters(), lr=1e-3)
    xs, ys = x[:2, :64], y[:2, :64]
    for _ in range(args.overfit_steps):
        _, l = small(xs, ys)
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
    check("memorises a single batch (loss < 0.05)", l.item() < 0.05,
          f"loss {l.item():.4f} after {args.overfit_steps} steps")


if __name__ == "__main__":
    main()
