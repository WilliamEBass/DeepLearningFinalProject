from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
EXPECTED_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
OUT_DIR = Path(__file__).resolve().parent / "shakespeare_char"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Tiny Shakespeare and write train/val/test splits.")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    input_path = OUT_DIR / "input.txt"
    if not input_path.exists():
        print(f"Downloading Tiny Shakespeare from {URL}")
        urllib.request.urlretrieve(URL, input_path)

    raw = input_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_SHA256:
        print(f"WARNING: input.txt hash {sha[:12]}... does not match the reference file "
              "(often caused by Windows line endings). Delete it and rerun to download a clean copy.")
    text = raw.decode("utf-8")

    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.uint16)

    n = len(ids)
    train_end = int(n * (1.0 - args.val_frac - args.test_frac))
    val_end = int(n * (1.0 - args.test_frac))
    splits = {"train": ids[:train_end], "val": ids[train_end:val_end], "test": ids[val_end:]}
    for name, arr in splits.items():
        arr.tofile(OUT_DIR / f"{name}.bin")

    meta = {
        "dataset": "shakespeare_char",
        "source_url": URL,
        "sha256": sha,
        "num_chars": n,
        "vocab_size": len(chars),
        "chars": chars,
        "dtype": "uint16",
        "split_fracs": {"train": 1.0 - args.val_frac - args.test_frac,
                        "val": args.val_frac, "test": args.test_frac},
        "boundaries": {"train": [0, train_end], "val": [train_end, val_end], "test": [val_end, n]},
        "sizes": {name: int(len(arr)) for name, arr in splits.items()},
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Corpus: {n:,} characters, vocab size {len(chars)}")
    for name, arr in splits.items():
        print(f"  {name:5s} {len(arr):>9,} chars  ({len(arr) / n:.1%})")
    unseen = sorted(set(text[train_end:]) - set(text[:train_end]))
    if unseen:
        print(f"  Note: characters in val/test but not in train: {unseen!r}")
    print(f"Wrote splits and meta.json to {OUT_DIR}")


if __name__ == "__main__":
    main()
