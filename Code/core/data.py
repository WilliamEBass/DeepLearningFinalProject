from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
SPLITS = ("train", "val", "test")


class CharTokenizer:
    """Maps characters to integer ids and back using the vocabulary in meta.json."""

    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[c] for c in text]
        except KeyError as err:
            raise ValueError(f"Character {err.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.chars[int(i)] for i in ids)


def dataset_dir(dataset: str) -> Path:
    return DATA_ROOT / dataset


def load_meta(dataset: str = "shakespeare_char") -> dict:
    path = dataset_dir(dataset) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python data/prepare.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_tokenizer(dataset: str = "shakespeare_char") -> CharTokenizer:
    return CharTokenizer(load_meta(dataset)["chars"])


def load_split(split: str, dataset: str = "shakespeare_char", allow_test: bool = False) -> torch.Tensor:
    """Return one split as a 1-D int64 tensor; the test split requires allow_test=True."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError(
            "The test split is held out for the final evaluation. Only the Phase 5 "
            "evaluation script should load it (with allow_test=True)."
        )
    meta = load_meta(dataset)
    arr = np.fromfile(dataset_dir(dataset) / f"{split}.bin", dtype=np.dtype(meta["dtype"]))
    return torch.from_numpy(arr.astype(np.int64))


def get_batch(data: torch.Tensor, block_size: int, batch_size: int,
              generator: torch.Generator | None = None,
              device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x, y) of shape (batch_size, block_size) from random windows; y is x shifted by one."""
    starts = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size + 1)
    chunk = data[(starts[:, None] + offsets).to(data.device)]
    x, y = chunk[:, :-1], chunk[:, 1:]
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)
