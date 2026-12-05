from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
INK, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2"


def read_log(run_dir: Path) -> tuple[list[int], list[float], list[float]]:
    with open(run_dir / "log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    return steps, [float(r["train_loss"]) for r in rows], [float(r["val_loss"]) for r in rows]


def plot_run(ax, run_dir: Path) -> None:
    steps, train, val = read_log(run_dir)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        best_step = json.loads(summary_path.read_text(encoding="utf-8"))["best_step"]
    else:
        best_step = steps[min(range(len(val)), key=val.__getitem__)]
    best_val = val[steps.index(best_step)]

    ax.plot(steps, train, color=TRAIN_COLOR, lw=1.5, label="train")
    ax.plot(steps, val, color=VAL_COLOR, lw=1.5, label="validation")
    ax.axvline(best_step, color=MUTED, lw=0.8, ls="--", zorder=0)
    ax.plot([best_step], [best_val], "o", ms=5, color=VAL_COLOR, mec="white", mew=1.2, zorder=3)
    near_right = best_step > steps[0] + 0.65 * (steps[-1] - steps[0])
    ax.annotate(f"best val {best_val:.3f}\n(step {best_step})", (best_step, best_val),
                xytext=(-6 if near_right else 6, 10), textcoords="offset points", fontsize=8,
                color=INK, ha="right" if near_right else "left")

    ax.set_title(run_dir.name, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("training step", fontsize=9, color=MUTED)
    ax.set_ylabel("cross-entropy loss (nats/char)", fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.margins(x=0.08)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot train vs. validation loss for one or more runs.")
    p.add_argument("runs", nargs="+", type=Path, help="run directories, e.g. runs/bigram")
    p.add_argument("--out", type=Path, default=None,
                   help="output image (default: <run>/loss_curve.png, or loss_curves.png for several)")
    args = p.parse_args()

    fig, axes = plt.subplots(1, len(args.runs), figsize=(4.2 * len(args.runs), 3.2), squeeze=False)
    for ax, run in zip(axes[0], args.runs):
        plot_run(ax, run)
    fig.tight_layout()

    out = args.out or (args.runs[0] / "loss_curve.png" if len(args.runs) == 1 else Path("loss_curves.png"))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
