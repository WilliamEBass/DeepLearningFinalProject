CHARACTER-LEVEL GPT ON TINY SHAKESPEARE
CSCI 490-DPL Deep Learning, Final Project, Fall 2026 - William Bass

A decoder-only Transformer written from scratch, trained on Tiny Shakespeare
and compared with bigram and LSTM baselines.


STATUS
  Phase 1  data, split, evaluator, training loop, bigram    done
  Phase 2  GPT model, model checks, top-k/top-p sampling    done
  Phase 3  LSTM baseline (same params, data, context)       done
  Phase 4  ablations and overfitting studies (val only)     done
  Phase 5  test-set evaluation, long-range analysis         code ready
           report                                           not started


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
  python train.py --config configs/lstm.json         LSTM baseline
  python analysis/plot_curves.py runs/bigram runs/gpt runs/lstm \
      --out figures/curves.png

  Change any setting without a new file:
    python train.py --config configs/gpt.json \
        --set model_args.n_layer=4 run_name=gpt_L4

  Each run writes runs/<run_name>/: config.json, log.csv, best.pt,
  summary.json, samples.txt. Settings and defaults are in core/config.py.

  Every run also adds a row to results/experiments.csv. Say why you ran it:
    python train.py --config configs/gpt.json --set run_name=gpt_nodrop \
        model_args.dropout=0.0 notes="does dropout matter?"
  Write what changed and what you learned in CHANGELOG.txt.


PHASE 4: ABLATIONS AND OVERFITTING
  python run_ablations.py --dry-run          list the runs without starting
  python run_ablations.py                    all of them (~1 hour on laptop)
  python run_ablations.py --groups depth heads     just some groups
  python analysis/memorization.py runs/gpt_overfit/best.pt \
      runs/gpt_overfit/last.pt runs/lstm/best.pt

  Every GPT ablation is gpt_2k (2000 steps) with one change: depth 2/4,
  heads 1/4, context 64/128, position sinusoidal/none, dropout 0/0.3, and a
  second seed to show run-to-run noise. Context runs scale batch_size so
  every run sees 16,384 characters per step. lstm_1k gives the LSTM a
  schedule that ends near its own best step. gpt_overfit trains 5000 steps
  and keeps last.pt so memorization can be compared before and after
  overfitting. Finished runs are skipped, so the script can be stopped
  and restarted. Figures go to figures/ablation_<group>.png.

  memorization.py generates samples and measures the longest stretch of
  each that appears word for word in the train text. Results go to
  results/memorization.txt.


PHASE 5: FINAL EVALUATION
  python run_ablations.py --groups final     gpt_final + lstm_final
  python evaluate.py --note "final evaluation"

  evaluate.py is the only script that reads the test split. It picks the
  lowest-validation-loss run of each model family (bigram, LSTM, GPT),
  scores each once on test, and appends a line to results/test_eval_log.txt
  every time it runs. It also writes:
    results/final_table.txt        train / val / test loss, bpc, perplexity
    figures/loss_by_position.png   loss at each position of the window
    figures/context_truncation.png loss on the last 32 chars given k before
    figures/attention.png          how far back each GPT head looks
    results/sample_comparison.txt  matched prompts, temperature, seed
    results/structure_stats.txt    speaker tags, line lengths vs real text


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


LSTM (models/lstm.py)
  2 LSTM layers of 880 units on a 384-wide character embedding, dropout 0.2.
  10,740,785 parameters, within 0.3% of the GPT. Same split, 256-character
  windows, batches, schedule and evaluation as the GPT. The hidden state
  starts at zero for every window, so it sees no more text than the GPT does.
  Runs in float32 (cuDNN LSTMs are unreliable under bf16).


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
