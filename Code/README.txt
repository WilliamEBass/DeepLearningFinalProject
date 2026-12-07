CHARACTER-LEVEL GPT ON TINY SHAKESPEARE
CSCI 490-DPL Deep Learning, Final Project, Fall 2026 - William Bass

A decoder-only Transformer written from scratch, trained on Tiny Shakespeare
and compared with bigram and LSTM baselines.


STATUS
  Phase 1  data, split, evaluator, training loop, bigram    done
  Phase 2  GPT model, model checks, top-k/top-p sampling    done
  Phase 3  LSTM baseline
  Phase 4  ablations and overfitting studies (val only)
  Phase 5  test-set evaluation, long-range analysis, report


SETUP
  1) Install PyTorch with CUDA from https://pytorch.org/get-started/locally/
     (a plain "pip install torch" on Windows is CPU-only).
  2) pip install -r requirements.txt


RUN (from the Code folder)
  python data/prepare.py                             download, split
  python sanity_checks.py                            data + evaluator checks
  python model_checks.py --config configs/gpt.json   model checks
  python train.py --config configs/bigram.json       val loss ~2.50
  python train.py --config configs/gpt.json          the main model
  python analysis/plot_curves.py runs/bigram runs/gpt --out figures/curves.png

  Change any setting without a new file:
    python train.py --config configs/gpt.json \
        --set model_args.n_layer=4 run_name=gpt_L4

  Each run writes runs/<run_name>/: config.json, log.csv, best.pt,
  summary.json, samples.txt. Settings and defaults are in core/config.py.

  Every run also adds a row to results/experiments.csv. Say why you ran it:
    python train.py --config configs/gpt.json --set run_name=gpt_nodrop \
        model_args.dropout=0.0 notes="does dropout matter?"
  Write what changed and what you learned in CHANGELOG.txt.


DATA FLOW
  input.txt --prepare.py--> train/val/test.bin   uint16 ids, contiguous
                                                 80/10/10 blocks
  load_split    -> 1-D id tensor, moved to the GPU once
  get_batch     -> x, y of shape (64, 256); y is x shifted one character
  model(x, y)   -> logits (64, 256, 65) -> cross-entropy -> AdamW update
  every 250 steps: evaluate train subset + full val -> row in log.csv,
                   best.pt saved if val loss improved
  end of run:   summary.json and samples.txt come from best.pt


KEY RULES
  - load_split("test") fails without allow_test=True. Only the Phase 5
    evaluation uses it; every choice before that uses validation loss.
  - evaluate() scores every target in a split exactly once with dropout off,
    so train and val losses are comparable and their gap measures
    overfitting.
  - Batches come from a seeded generator: runs with the same seed see the
    same data in the same order, so ablation differences come from the
    setting that changed.
  - block_size is set once, at the top level of a config. Models whose
    constructor takes block_size receive it from there.


GPT (models/gpt.py)
  6 pre-LayerNorm blocks, 6 heads of size 64, d=384, GELU feed-forward
  384 -> 1536 -> 384, dropout 0.2, output layer tied to the token embedding.
  pos_encoding: learned (default), sinusoidal, or none.
  10,770,816 parameters (10.67M without the learned position table).
  attention_maps(idx) returns weights of shape (layer, batch, head, T, T).


STYLE
  - "ruff check ." must pass (pyproject.toml: 110-character lines, sorted
    imports, no unused code).
  - Comments only for tensor shapes, data flow, the order of a process, or
    where correct code would look like a bug. None that restate a line.
  - Public functions and classes in core/ and models/ get a one-line
    docstring and full type hints.
  - pathlib for paths, encoding="utf-8" for text files, newline="" for CSV.
  - No randomness without a seed; no hyperparameters outside configs/.


ADDING A MODEL
  Create models/<name>.py: take vocab_size (and block_size if needed),
  return (logits, loss) from forward(idx, targets=None), and set
  context_length. Register it in models/__init__.py and add
  configs/<name>.json.
