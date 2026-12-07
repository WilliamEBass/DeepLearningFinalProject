from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from datetime import datetime

import torch

from core.config import load_config
from core.data import PROJECT_ROOT, get_batch, load_split, load_tokenizer
from core.evaluation import evaluate
from core.sampling import sample_text
from core.utils import autocast_context, configure_optimizer, lr_at, resolve_device, set_seed
from models import build_model, count_parameters, load_checkpoint

RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_CSV = PROJECT_ROOT / "results" / "experiments.csv"
LOG_FIELDS = ["step", "lr", "train_loss", "val_loss", "val_bpc", "val_ppl", "gap", "tokens_seen", "elapsed_s"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a character-level language model.")
    p.add_argument("--config", required=True, help="path to a JSON config in configs/")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. --set lr=3e-4 model_args.n_layer=4")
    p.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.set)

    run_dir = RUNS_DIR / cfg["run_name"]
    if run_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{run_dir} already exists. Use --overwrite or set a different run_name.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    autocast = autocast_context(device, cfg["dtype"])
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Each split is a 1-D tensor of character ids kept on the device; batches are gathered from it
    tokenizer = load_tokenizer(cfg["dataset"])
    train_data = load_split("train", cfg["dataset"]).to(device)
    val_data = load_split("val", cfg["dataset"]).to(device)

    model = build_model(cfg, tokenizer.vocab_size).to(device)
    n_params = count_parameters(model)
    optimizer = configure_optimizer(model, cfg, device)
    batch_gen = torch.Generator().manual_seed(cfg["seed"])

    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Run '{cfg['run_name']}' | model={cfg['model']} | params={n_params:,} | device={device}")
    print(f"train={len(train_data):,} chars, val={len(val_data):,} chars, vocab={tokenizer.vocab_size}")

    eval_kwargs = dict(block_size=cfg["block_size"], batch_size=cfg["eval_batch_size"],
                       device=device, autocast=autocast)
    best_val, best_step, train_at_best, evals_since_best = math.inf, -1, math.nan, 0
    tokens_per_step = cfg["batch_size"] * cfg["block_size"]
    t0 = time.time()
    last_step = 0

    with open(run_dir / "log.csv", "w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
        writer.writeheader()

        # Every eval_interval steps: score the train subset and full val split, log, keep the best
        # checkpoint. Every step: one AdamW update on a fresh random batch.
        for step in range(cfg["max_iters"] + 1):
            last_step = step
            lr = lr_at(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if step % cfg["eval_interval"] == 0 or step == cfg["max_iters"]:
                tr = evaluate(model, train_data, max_windows=cfg["eval_train_windows"], **eval_kwargs)
                va = evaluate(model, val_data, max_windows=cfg["eval_val_windows"], **eval_kwargs)
                gap = va["loss"] - tr["loss"]
                writer.writerow({
                    "step": step, "lr": f"{lr:.3e}", "train_loss": f"{tr['loss']:.5f}",
                    "val_loss": f"{va['loss']:.5f}", "val_bpc": f"{va['bpc']:.5f}",
                    "val_ppl": f"{va['ppl']:.4f}", "gap": f"{gap:.5f}",
                    "tokens_seen": step * tokens_per_step, "elapsed_s": f"{time.time() - t0:.1f}",
                })
                log_file.flush()

                improved = va["loss"] < best_val
                if improved:
                    best_val, best_step, train_at_best, evals_since_best = va["loss"], step, tr["loss"], 0
                    torch.save({"model_state": model.state_dict(), "config": cfg, "chars": tokenizer.chars,
                                "step": step, "val_loss": va["loss"], "train_loss": tr["loss"]},
                               run_dir / "best.pt")
                else:
                    evals_since_best += 1
                print(f"step {step:>6} | lr {lr:.2e} | train {tr['loss']:.4f} | val {va['loss']:.4f} "
                      f"(bpc {va['bpc']:.3f}) | gap {gap:+.4f}{' *' if improved else ''} "
                      f"| {time.time() - t0:.0f}s")

                if cfg["patience"] is not None and evals_since_best >= cfg["patience"]:
                    print(f"Early stop: no val improvement in {cfg['patience']} evaluations.")
                    break

            if step == cfg["max_iters"]:
                break

            # x, y: (B, T) ids, y shifted one ahead -> logits (B, T, vocab) -> mean cross-entropy
            x, y = get_batch(train_data, cfg["block_size"], cfg["batch_size"], batch_gen, device)
            with autocast:
                _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()

            if cfg["log_interval"] and step % cfg["log_interval"] == 0 and step % cfg["eval_interval"] != 0:
                print(f"step {step:>6} | batch loss {loss.item():.4f}")

    wall = time.time() - t0
    if cfg["save_last"]:
        torch.save({"model_state": model.state_dict(), "config": cfg, "chars": tokenizer.chars,
                    "step": last_step}, run_dir / "last.pt")

    # The summary and samples describe the best checkpoint, not the final weights
    best_model, _ = load_checkpoint(run_dir / "best.pt", device)
    summary = {
        "run_name": cfg["run_name"], "model": cfg["model"], "params": n_params,
        "best_step": best_step, "last_step": last_step,
        "best_val_loss": best_val, "best_val_bpc": best_val / math.log(2),
        "best_val_ppl": math.exp(best_val),
        "train_loss_at_best": train_at_best, "gap_at_best": best_val - train_at_best,
        "wall_time_s": round(wall, 1), "device": str(device),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # One row per run in results/experiments.csv, so every run (good or bad) stays on record
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    new_file = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["date", "run_name", "model", "params", "best_step", "val_loss", "train_loss",
                        "gap", "overrides", "notes"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), cfg["run_name"], cfg["model"], n_params,
                    best_step, f"{best_val:.4f}", f"{train_at_best:.4f}", f"{best_val - train_at_best:.4f}",
                    " ".join(args.set), cfg["notes"]])

    text = sample_text(best_model, tokenizer, prompt=cfg["sample_prompt"],
                       max_new_tokens=cfg["sample_tokens"],
                       temperature=cfg["sample_temperature"], top_k=cfg["sample_top_k"],
                       top_p=cfg["sample_top_p"], seed=cfg["sample_seed"], device=device)
    header = (f"# {cfg['run_name']} | best step {best_step} | val loss {best_val:.4f}\n"
              f"# prompt={cfg['sample_prompt']!r} temperature={cfg['sample_temperature']} "
              f"top_k={cfg['sample_top_k']} top_p={cfg['sample_top_p']} seed={cfg['sample_seed']}\n\n")
    (run_dir / "samples.txt").write_text(header + text, encoding="utf-8")

    print(f"\nBest val loss {best_val:.4f} (bpc {best_val / math.log(2):.3f}) at step {best_step}. "
          f"Finished in {wall:.0f}s. Outputs in {run_dir}")
    print("-" * 60 + "\n" + text[:300] + "\n" + "-" * 60)


if __name__ == "__main__":
    main()
