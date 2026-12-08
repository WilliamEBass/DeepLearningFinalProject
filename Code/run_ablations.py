from __future__ import annotations

import argparse
import json
import subprocess
import sys

from analysis.plot_val import plot_runs
from core.data import PROJECT_ROOT

RUNS = PROJECT_ROOT / "runs"

# Every GPT ablation starts from gpt_2k (configs/gpt.json at 2000 steps) and changes one thing.
# batch_size is scaled with block_size so every run sees 16,384 characters per step.
GPT_BASE = ["--config", "configs/gpt.json", "--set", "max_iters=2000"]
GROUPS = {
    "depth": [
        ("gpt_L2", ["model_args.n_layer=2"], "2 layers instead of 6"),
        ("gpt_L4", ["model_args.n_layer=4"], "4 layers instead of 6"),
    ],
    "heads": [
        ("gpt_H1", ["model_args.n_head=1"], "1 head of 384 instead of 6 of 64"),
        ("gpt_H4", ["model_args.n_head=4"], "4 heads of 96 instead of 6 of 64"),
    ],
    "context": [
        ("gpt_ctx64", ["block_size=64", "batch_size=256"], "64-char context, same chars per step"),
        ("gpt_ctx128", ["block_size=128", "batch_size=128"], "128-char context, same chars per step"),
    ],
    "position": [
        ("gpt_pos_sin", ['model_args.pos_encoding="sinusoidal"'], "fixed sinusoidal positions"),
        ("gpt_pos_none", ['model_args.pos_encoding="none"'], "no position encoding"),
    ],
    "dropout": [
        ("gpt_drop0", ["model_args.dropout=0.0"], "no dropout: how much worse is overfitting?"),
        ("gpt_drop0.3", ["model_args.dropout=0.3"], "more dropout against overfitting"),
    ],
    "noise": [
        ("gpt_2k_seed2", ["seed=2"], "same as gpt_2k, different seed: how big is run-to-run noise?"),
    ],
    "final": [
        ("gpt_final", ["model_args.n_head=4", "model_args.dropout=0.3", "max_iters=3000"],
         "Phase 4 winners combined: 4 heads, dropout 0.3, 3000 steps (drop0.3 was still improving)"),
    ],
}
LSTM_RUNS = [
    ("lstm_1k", ["--config", "configs/lstm.json", "--set", "max_iters=1000"],
     "LSTM ends near its own best step, like gpt_2k did for the GPT"),
]
LSTM_FINAL = [
    ("lstm_final", ["--config", "configs/lstm.json", "--set", "max_iters=1500", "model_args.dropout=0.3"],
     "same tuning effort as gpt_final: dropout 0.3, schedule a bit past lstm_1k's best step"),
]
OVERFIT_RUNS = [
    ("gpt_overfit", ["--config", "configs/gpt.json", "--set", "save_last=true"],
     "5000 steps, keeps final weights for the memorization check"),
]
FIGURES = {
    "depth": (["gpt_2k", "gpt_L4", "gpt_L2"], ["6 layers", "4 layers", "2 layers"]),
    "heads": (["gpt_2k", "gpt_H4", "gpt_H1"], ["6 heads", "4 heads", "1 head"]),
    "context": (["gpt_2k", "gpt_ctx128", "gpt_ctx64"], ["256 chars", "128 chars", "64 chars"]),
    "position": (["gpt_2k", "gpt_pos_sin", "gpt_pos_none"], ["learned", "sinusoidal", "none"]),
    "dropout": (["gpt_drop0", "gpt_2k", "gpt_drop0.3"], ["dropout 0", "dropout 0.2", "dropout 0.3"]),
    "noise": (["gpt_2k", "gpt_2k_seed2"], ["seed 1337", "seed 2"]),
    "gpt_vs_lstm": (["gpt_2k", "lstm_1k"], ["GPT (2000 steps)", "LSTM (1000 steps)"]),
    "final": (["gpt_2k", "gpt_final", "lstm_1k", "lstm_final"],
              ["GPT 2k", "GPT final", "LSTM 1k", "LSTM final"]),
}


def planned_runs(groups: list[str]) -> list[tuple[str, list[str], str]]:
    runs = []
    for g in groups:
        if g == "lstm":
            runs += LSTM_RUNS
        elif g == "overfit":
            runs += OVERFIT_RUNS
        elif g == "final":
            runs += [(name, GPT_BASE + sets, notes) for name, sets, notes in GROUPS["final"]] + LSTM_FINAL
        elif g != "final":
            runs += [(name, GPT_BASE + sets, notes) for name, sets, notes in GROUPS[g]]
    return runs


def main() -> None:
    all_groups = [*GROUPS, "lstm", "overfit"]
    p = argparse.ArgumentParser(description="Run the Phase 4 ablations, skipping runs that already finished.")
    p.add_argument("--groups", nargs="*", default=all_groups, choices=all_groups)
    p.add_argument("--extra", nargs="*", default=[], metavar="KEY=VALUE",
                   help="extra overrides for every run, e.g. max_iters=20 for a quick test")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = p.parse_args()

    for name, train_args, notes in planned_runs(args.groups):
        if (RUNS / name / "summary.json").exists():
            print(f"skip {name}: already finished")
            continue
        cmd = [sys.executable, "train.py", *train_args, *args.extra, f"run_name={name}", f"notes={notes}"]
        if (RUNS / name).exists():
            cmd.append("--overwrite")
        print("\n>>", " ".join(cmd[1:]))
        if not args.dry_run:
            subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)

    if args.dry_run:
        return
    (PROJECT_ROOT / "figures").mkdir(exist_ok=True)
    for fig, (names, labels) in FIGURES.items():
        if all((RUNS / n / "summary.json").exists() for n in names):
            out = PROJECT_ROOT / "figures" / f"ablation_{fig}.png"
            plot_runs([RUNS / n for n in names], labels, out, title=fig.replace("_", " "))
            print(f"Saved {out}")
    best = {n: json.loads((RUNS / n / "summary.json").read_text(encoding="utf-8"))["best_val_loss"]
            for n in sorted(p.name for p in RUNS.iterdir()) if (RUNS / n / "summary.json").exists()}
    print("\nBest val loss per run:")
    for n, v in sorted(best.items(), key=lambda kv: kv[1]):
        print(f"  {n:16s} {v:.4f}")


if __name__ == "__main__":
    main()
