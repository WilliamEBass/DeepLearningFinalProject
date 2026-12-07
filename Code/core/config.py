from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULTS: dict = {
    "run_name": None,
    "notes": "",
    "dataset": "shakespeare_char",
    "model": None,
    "model_args": {},
    "seed": 1337,
    "device": "auto",
    "dtype": "bfloat16",

    "block_size": 256,
    "batch_size": 64,

    "max_iters": 5000,
    "lr": 1e-3,
    "min_lr": 1e-4,
    "warmup_iters": 100,
    "lr_decay_iters": None,
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.99,
    "grad_clip": 1.0,

    "eval_interval": 250,
    "eval_train_windows": 512,
    "eval_val_windows": None,
    "eval_batch_size": 64,
    "patience": None,
    "save_last": False,
    "log_interval": 50,

    "sample_prompt": "\n",
    "sample_tokens": 500,
    "sample_temperature": 1.0,
    "sample_top_k": None,
    "sample_top_p": None,
    "sample_seed": 0,
}


def _set_dotted(cfg: dict, key: str, value) -> None:
    parts = key.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def _parse_value(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Return DEFAULTS merged with the JSON file at path, then with key=value overrides."""
    path = Path(path)
    cfg = copy.deepcopy(DEFAULTS)
    file_cfg = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(file_cfg) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"Unknown config keys in {path}: {sorted(unknown)}")
    for k, v in file_cfg.items():
        cfg[k] = copy.deepcopy(v) if k != "model_args" else {**cfg["model_args"], **v}

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        if key.split(".")[0] not in DEFAULTS:
            raise KeyError(f"Unknown config key in override: {key!r}")
        _set_dotted(cfg, key, _parse_value(raw))

    if cfg["model"] is None:
        raise ValueError("Config must set 'model'")
    if cfg["run_name"] is None:
        cfg["run_name"] = path.stem
    if cfg["lr_decay_iters"] is None:
        cfg["lr_decay_iters"] = cfg["max_iters"]
    return cfg
