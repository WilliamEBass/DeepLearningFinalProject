from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.data import PROJECT_ROOT, load_split, load_tokenizer  # noqa: E402
from core.sampling import sample_text  # noqa: E402
from models import load_checkpoint  # noqa: E402


def match_lengths(sample: str, train_text: str) -> list[int]:
    """Return, for each position in sample, the longest substring starting there found in train_text."""
    lengths, cur = [], 0
    for i in range(len(sample)):
        # A match of length L at i means one of at least L - 1 at i + 1, so start from there
        cur = max(cur - 1, 0)
        while i + cur < len(sample) and sample[i:i + cur + 1] in train_text:
            cur += 1
        lengths.append(cur)
    return lengths


def main() -> None:
    p = argparse.ArgumentParser(description="How much generated text is copied from the train split?")
    p.add_argument("checkpoints", nargs="+", type=Path,
                   help="e.g. runs/gpt_overfit/best.pt runs/gpt_overfit/last.pt")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--copy-threshold", type=int, default=50, help="spans this long count as copied")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer()
    train_text = tok.decode(load_split("train").tolist())
    out_lines = [f"{'checkpoint':40s} {'step':>5s} {'longest':>8s} {'median':>7s} {'copied%':>8s}"]

    for ckpt in args.checkpoints:
        model, meta = load_checkpoint(ckpt, device)
        longest, medians, copied, total, worst = 0, [], 0, 0, ""
        for seed in range(args.samples):
            text = sample_text(model, tok, "\n", args.tokens, args.temperature, seed=seed, device=device)[1:]
            lengths = match_lengths(text, train_text)
            medians.append(statistics.median(lengths))
            # A character counts as copied if it sits inside any span of at least copy_threshold
            covered = [False] * len(text)
            for i, n in enumerate(lengths):
                if n >= args.copy_threshold:
                    covered[i:i + n] = [True] * n
            copied += sum(covered)
            total += len(text)
            i_max = max(range(len(lengths)), key=lengths.__getitem__)
            if lengths[i_max] > longest:
                longest, worst = lengths[i_max], text[i_max:i_max + lengths[i_max]]
        line = (f"{str(ckpt):40s} {meta['step']:>5d} {longest:>8d} {statistics.mean(medians):>7.1f} "
                f"{100 * copied / total:>7.1f}%")
        out_lines.append(line)
        print(line)
        print(f"    longest copied span: {worst[:120]!r}")

    out = PROJECT_ROOT / "results" / "memorization.txt"
    out.parent.mkdir(exist_ok=True)
    header = (f"{args.samples} samples x {args.tokens} chars, temperature {args.temperature}; "
              f"copied% = characters inside a train-text match of >= {args.copy_threshold} chars\n")
    out.write_text(header + "\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
