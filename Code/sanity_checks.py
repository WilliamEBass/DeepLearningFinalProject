from __future__ import annotations

import math

import torch

from core.data import dataset_dir, get_batch, load_meta, load_split, load_tokenizer
from core.evaluation import evaluate

DATASET = "shakespeare_char"


class UniformModel(torch.nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.v = vocab_size

    def forward(self, idx, targets=None):
        return torch.zeros(*idx.shape, self.v), None


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        raise SystemExit(1)


def main() -> None:
    meta = load_meta(DATASET)
    tok = load_tokenizer(DATASET)
    text = (dataset_dir(DATASET) / "input.txt").read_bytes().decode("utf-8")

    check("vocab size", tok.vocab_size == meta["vocab_size"], f"{tok.vocab_size} chars")
    check("tokenizer round-trip on the full corpus", tok.decode(tok.encode(text)) == text)

    train, val = load_split("train", DATASET), load_split("val", DATASET)
    test = load_split("test", DATASET, allow_test=True)  # read only to verify the split, never scored
    sizes = (len(train), len(val), len(test))
    check("split sizes add up to the corpus", sum(sizes) == len(text),
          f"train/val/test = {sizes[0]:,} / {sizes[1]:,} / {sizes[2]:,}")
    check("splits are contiguous, in order, with no overlap or gaps",
          torch.equal(torch.cat([train, val, test]), torch.tensor(tok.encode(text))))

    try:
        load_split("test", DATASET)
        locked = False
    except PermissionError:
        locked = True
    check("test split is locked without allow_test=True", locked)

    gen = torch.Generator().manual_seed(0)
    x, y = get_batch(train, 256, 64, gen)
    check("batch shapes", x.shape == y.shape == (64, 256))
    check("targets are inputs shifted by one", torch.equal(x[:, 1:], y[:, :-1]))

    uni = evaluate(UniformModel(tok.vocab_size), val, block_size=256)
    check("evaluator scores every val target exactly once", uni["tokens"] == len(val) - 1,
          f"{uni['tokens']:,} targets")
    check("uniform model loss equals ln(vocab)", abs(uni["loss"] - math.log(tok.vocab_size)) < 1e-5,
          f"{uni['loss']:.5f} vs {math.log(tok.vocab_size):.5f}")
    sub = evaluate(UniformModel(tok.vocab_size), train, block_size=256, max_windows=512)
    check("train subset estimate uses a fixed 512 windows", sub["tokens"] == 512 * 256)

    V = tok.vocab_size
    counts = torch.zeros(V, V)
    counts.index_put_((train[:-1], train[1:]), torch.ones(len(train) - 1), accumulate=True)
    probs = (counts + 0.1) / (counts + 0.1).sum(1, keepdim=True)
    ref = -torch.log(probs[val[:-1], val[1:]]).mean().item()
    print(f"\nCount-based bigram reference on val: loss {ref:.4f} (bpc {ref / math.log(2):.3f}).")
    print("The trained bigram (configs/bigram.json) should finish within about 0.01 of this.")


if __name__ == "__main__":
    main()
