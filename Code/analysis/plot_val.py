from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2"


def read_val(run_dir: Path) -> tuple[list[int], list[float]]:
    with open(run_dir / "log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [int(r["step"]) for r in rows], [float(r["val_loss"]) for r in rows]


def plot_runs(run_dirs: list[Path], labels: list[str], out: Path, title: str = "") -> None:
    """Overlay validation loss of up to four runs on one axis and save the figure to out."""
    if len(run_dirs) > len(COLORS):
        raise ValueError(f"At most {len(COLORS)} runs per figure")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    curves = [read_val(r) for r in run_dirs]
    all_vals = [v for _, val in curves for v in val]
    bottom, top = min(all_vals) - 0.1, min(max(all_vals) + 0.05, 2.2)
    ax.set_ylim(bottom, top)

    ends = []
    for (steps, val), label, color in zip(curves, labels, COLORS):
        best = min(range(len(val)), key=val.__getitem__)
        ax.plot(steps, val, color=color, lw=1.5, label=f"{label} (best {val[best]:.3f})")
        ax.plot([steps[best]], [val[best]], "o", ms=5, color=color, mec="white", mew=1.2, zorder=3)
        # Label each line at its last point still inside the plot
        last = max(i for i, v in enumerate(val) if v <= top)
        ends.append([steps[last], val[last], label])

    # Spread the end labels apart so they never overlap
    min_gap = 0.05 * (top - bottom)
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + min_gap)
    for x, y, label in ends:
        ax.annotate(label, (x, min(y, top)), xytext=(5, 0), textcoords="offset points", fontsize=8, color=INK,
                    va="center", annotation_clip=False)

    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("training step", fontsize=9, color=MUTED)
    ax.set_ylabel("validation loss (nats/char)", fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Overlay validation-loss curves of several runs.")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--title", default="")
    p.add_argument("--out", type=Path, default=Path("figures/val_compare.png"))
    args = p.parse_args()
    labels = args.labels or [r.name for r in args.runs]
    if len(labels) != len(args.runs):
        sys.exit("Give one label per run")
    plot_runs(args.runs, labels, args.out, args.title)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
