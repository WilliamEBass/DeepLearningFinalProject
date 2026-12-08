from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from core.data import PROJECT_ROOT, load_split, load_tokenizer  # noqa: E402
from core.evaluation import evaluate  # noqa: E402
from core.sampling import sample_text  # noqa: E402
from core.utils import autocast_context  # noqa: E402
from models import load_checkpoint  # noqa: E402

RUNS, RESULTS, FIGURES = PROJECT_ROOT / "runs", PROJECT_ROOT / "results", PROJECT_ROOT / "figures"
FAMILIES = ("bigram", "lstm", "gpt")
COLORS = {"gpt": "#257de0", "lstm": "#f47230", "bigram": "#00b894"}
INK, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#e7e7e7", "#c2c2c2"
PROMPTS = ["\n", "ROMEO:\n", "First Citizen:\n"]
SPEAKER = re.compile(r"^[A-Z][A-Za-z' ]{0,30}:$")


def select_final_runs() -> dict[str, str]:
    """Return {model family: run name} with the lowest validation loss. The test set plays no part."""
    best: dict[str, tuple[str, float]] = {}
    for path in RUNS.glob("*/summary.json"):
        s = json.loads(path.read_text(encoding="utf-8"))
        if s["model"] not in best or s["best_val_loss"] < best[s["model"]][1]:
            best[s["model"]] = (path.parent.name, s["best_val_loss"])
    return {m: best[m][0] for m in FAMILIES if m in best}


def windows(data: torch.Tensor, length: int) -> torch.Tensor:
    """Return the non-overlapping (n, length + 1) windows of data used by every analysis below."""
    n = (len(data) - 1) // length
    return data[(torch.arange(n)[:, None] * length + torch.arange(length + 1))]


@torch.no_grad()
def loss_by_position(model, data, block_size, device, autocast, batch_size=64) -> list[float]:
    # Average loss at each position t of the window: position t has t characters of context
    w = windows(data, block_size)
    total = torch.zeros(block_size)
    for i in range(0, len(w), batch_size):
        chunk = w[i:i + batch_size].to(device)
        with autocast:
            logits, _ = model(chunk[:, :-1])
        total += F.cross_entropy(logits.float().transpose(1, 2), chunk[:, 1:], reduction="none").sum(0).cpu()
    return (total / len(w)).tolist()


@torch.no_grad()
def context_truncation(model, data, ks, device, autocast, window=256, scored=32,
                       batch_size=64) -> list[float]:
    # Score the same last `scored` characters of each window, but give the model only k characters before them
    w = windows(data, window)
    out = []
    for k in ks:
        total = 0.0
        for i in range(0, len(w), batch_size):
            chunk = w[i:i + batch_size].to(device)
            x = chunk[:, window - scored - k:window]
            y = chunk[:, window - scored - k + 1:window + 1]
            with autocast:
                logits, _ = model(x)
            total += F.cross_entropy(logits.float()[:, -scored:].transpose(1, 2), y[:, -scored:],
                                     reduction="sum").item()
        out.append(total / (len(w) * scored))
    return out


@torch.no_grad()
def attention_distance(model, data, device, n_windows=16) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean attention distance per (layer, head) over test windows, and one window's maps."""
    w = windows(data, model.context_length)[:n_windows].to(device)
    T = w.shape[1] - 1
    dist = (torch.arange(T)[:, None] - torch.arange(T)[None, :]).clamp(min=0).float().to(device)
    total, first = 0.0, None
    for i in range(len(w)):
        maps = model.attention_maps(w[i:i + 1, :-1])[:, 0]
        if first is None:
            first = maps.cpu()
        # Weighted distance each query looks back, averaged over queries with at least 64 chars of history
        total = total + (maps * dist).sum(-1)[..., 64:].mean(-1)
    return (total / len(w)).cpu(), first


def structure_stats(text: str, train_speakers: set[str]) -> dict[str, float]:
    lines = text.split("\n")
    tags = [i for i, line in enumerate(lines) if SPEAKER.match(line.strip())]
    nonempty = [line for line in lines if line.strip()]
    n_tags = max(1, len(tags))
    return {
        "speaker_tags_per_1k_chars": 1000 * len(tags) / max(1, len(text)),
        "names_seen_in_train_%": 100 * sum(lines[i].strip() in train_speakers for i in tags) / n_tags,
        "tags_after_blank_line_%": 100 * sum(i == 0 or not lines[i - 1].strip() for i in tags) / n_tags,
        "mean_line_length": sum(map(len, nonempty)) / max(1, len(nonempty)),
    }


def line_plot(x, series: dict[str, list[float]], xlabel: str, ylabel: str, title: str, out,
              logx: bool = False, ticks: list[int] | None = None, markers: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for name, ys in series.items():
        color = COLORS[name.split()[0]]
        ax.plot(x[:len(ys)], ys, color=color, lw=1.5, marker="o" if markers else None, ms=4, label=name)
        ax.annotate(name, (x[len(ys) - 1], ys[-1]), xytext=(5, 0), textcoords="offset points", fontsize=8,
                    color=INK, va="center", annotation_clip=False)
    if logx:
        ax.set_xscale("log", base=2)
        ticks = ticks or x
        ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(series))
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 5: final test-set evaluation and long-range analysis.")
    p.add_argument("--runs", nargs="*", default=None,
                   help="run names to evaluate (default: the lowest-val-loss run of each model family)")
    p.add_argument("--note", default="", help="why test is being evaluated (logged)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    tok = load_tokenizer()
    test = load_split("test", allow_test=True)
    train_text = tok.decode(load_split("train").tolist())
    train_speakers = {line.strip() for line in train_text.split("\n") if SPEAKER.match(line.strip())}

    chosen = {}
    if args.runs:
        for name in args.runs:
            cfg = json.loads((RUNS / name / "config.json").read_text(encoding="utf-8"))
            chosen[cfg["model"]] = name
    else:
        chosen = select_final_runs()
    print("Final models (chosen by validation loss):", chosen)

    # Every time the test set is touched it is logged, so the report can say how often that happened
    with open(RESULTS / "test_eval_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M}  {' '.join(chosen.values())}  {args.note}\n")

    models, rows = {}, []
    for family, name in chosen.items():
        model, ckpt = load_checkpoint(RUNS / name / "best.pt", device)
        autocast = autocast_context(torch.device(device), ckpt["config"]["dtype"])
        summary = json.loads((RUNS / name / "summary.json").read_text(encoding="utf-8"))
        res = evaluate(model, test, ckpt["config"]["block_size"], device=device, autocast=autocast)
        models[family] = (model, autocast, ckpt["config"]["block_size"])
        rows.append({"model": family, "run": name, "params": summary["params"],
                     "best_step": summary["best_step"], "train_loss": round(summary["train_loss_at_best"], 4),
                     "val_loss": round(summary["best_val_loss"], 4), "test_loss": round(res["loss"], 4),
                     "test_bpc": round(res["bpc"], 4), "test_ppl": round(res["ppl"], 3)})

    with open(RESULTS / "final_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = [f"{'model':8s} {'run':14s} {'params':>10s} {'step':>5s} {'train':>7s} {'val':>7s} {'test':>7s} "
             f"{'bpc':>6s} {'ppl':>6s}"]
    table += [f"{r['model']:8s} {r['run']:14s} {r['params']:>10,} {r['best_step']:>5} "
              f"{r['train_loss']:>7.4f} {r['val_loss']:>7.4f} {r['test_loss']:>7.4f} "
              f"{r['test_bpc']:>6.3f} {r['test_ppl']:>6.2f}" for r in rows]
    (RESULTS / "final_table.txt").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n" + "\n".join(table))

    seq_models = {f: m for f, m in models.items() if f != "bigram"}

    print("\nLoss by position ...")
    by_pos = {f: loss_by_position(m, test, bs, device, ac) for f, (m, ac, bs) in seq_models.items()}
    with open(RESULTS / "loss_by_position.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["position", *by_pos])
        for t, vals in enumerate(zip(*by_pos.values()), start=1):
            writer.writerow([t, *(f"{v:.4f}" for v in vals)])
    T = max(len(v) for v in by_pos.values())
    line_plot(list(range(1, T + 1)), by_pos,
              "position in window (characters of context)", "test loss (nats/char)",
              "loss by position", FIGURES / "loss_by_position.png", logx=True,
              ticks=[1, 2, 4, 8, 16, 32, 64, 128, 256])

    print("Context truncation ...")
    ks = [1, 8, 16, 32, 64, 128, 224]
    trunc = {f: context_truncation(m, test, ks, device, ac)
             for f, (m, ac, bs) in seq_models.items() if bs >= 256}
    with open(RESULTS / "context_truncation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["k", *trunc])
        for k, vals in zip(ks, zip(*trunc.values())):
            writer.writerow([k, *(f"{v:.4f}" for v in vals)])
    line_plot(ks, trunc, "characters of context before the scored 32 (k)", "test loss on last 32 chars",
              "context truncation", FIGURES / "context_truncation.png", logx=True, markers=True)

    if "gpt" in models:
        print("Attention ...")
        gpt = models["gpt"][0]
        dist, maps = attention_distance(gpt, test, device)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1.1]})
        im = axes[0].imshow(dist, cmap="Blues")
        lo, hi = dist.min().item(), dist.max().item()
        for i in range(dist.shape[0]):
            for j in range(dist.shape[1]):
                v = dist[i, j].item()
                axes[0].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                             color="white" if v > lo + 0.6 * (hi - lo) else INK)
        axes[0].set_xlabel("head", fontsize=9, color=MUTED)
        axes[0].set_ylabel("layer", fontsize=9, color=MUTED)
        axes[0].set_title("mean attention distance (chars back)", fontsize=10, color=INK, loc="left")
        axes[0].set_xticks(range(dist.shape[1]), [str(h + 1) for h in range(dist.shape[1])])
        axes[0].set_yticks(range(dist.shape[0]), [str(layer + 1) for layer in range(dist.shape[0])])
        fig.colorbar(im, ax=axes[0], fraction=0.046)
        layer, head = divmod(int(dist.argmax()), dist.shape[1])
        example = maps[layer, head, :128, :128]
        axes[1].imshow(example, cmap="Blues", vmax=example.max() * 0.5)
        axes[1].set_title(f"layer {layer + 1}, head {head + 1}: first 128 test chars", fontsize=10, color=INK,
                          loc="left")
        axes[1].set_xlabel("attended position", fontsize=9, color=MUTED)
        axes[1].set_ylabel("query position", fontsize=9, color=MUTED)
        fig.tight_layout()
        fig.savefig(FIGURES / "attention.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        with open(RESULTS / "attention_distance.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["layer", *[f"head{h + 1}" for h in range(dist.shape[1])]])
            for i, row in enumerate(dist.tolist(), start=1):
                writer.writerow([i, *(f"{v:.1f}" for v in row)])

    print("Samples ...")
    blocks = []
    for prompt in PROMPTS:
        for family, (model, _, _) in models.items():
            text = sample_text(model, tok, prompt, 600, temperature=0.8, seed=0, device=device)
            blocks.append(f"===== {family} ({chosen[family]}) | prompt {prompt!r} | "
                          f"temperature 0.8, seed 0 =====\n{text}\n")
    (RESULTS / "sample_comparison.txt").write_text("\n".join(blocks), encoding="utf-8")

    stats = {"real test text": structure_stats(tok.decode(test[:6000].tolist()), train_speakers)}
    # The test plays have different characters from the train plays, so this check only applies to samples
    stats["real test text"]["names_seen_in_train_%"] = float("nan")
    for family, (model, _, _) in models.items():
        text = "".join(sample_text(model, tok, "\n", 2000, temperature=1.0, seed=s, device=device)
                       for s in range(3))
        stats[family] = structure_stats(text, train_speakers)
    keys = list(next(iter(stats.values())))
    lines = [f"{'source':16s} " + " ".join(f"{k:>28s}" for k in keys)]
    lines += [f"{src:16s} " + " ".join("n/a".rjust(28) if v[k] != v[k] else f"{v[k]:>28.1f}" for k in keys)
              for src, v in stats.items()]
    (RESULTS / "structure_stats.txt").write_text(
        "3 samples x 2000 chars per model, temperature 1.0 (real text: first 6000 test chars).\n"
        "names_seen_in_train_%: share of speaker tags using a name from the train plays; n/a for the real\n"
        "test text because its plays have different characters.\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nResults in {RESULTS}, figures in {FIGURES}")


if __name__ == "__main__":
    main()
