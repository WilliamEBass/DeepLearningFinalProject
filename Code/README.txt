CHARACTER-LEVEL GPT ON TINY SHAKESPEARE
CSCI 490-DPL Deep Learning, Final Project, Fall 2026
William Bass

A decoder-only Transformer written from scratch, trained on Tiny Shakespeare,
and compared against bigram and LSTM baselines.


CONTENTS

  1. Build phases
  2. Setup
  3. Running Phase 1
  4. Project layout
  5. What a training run writes
  6. Configuration reference
  7. Why the code behaves the way it does
  8. Style constraints
  9. Adding a model


1. BUILD PHASES
===============

  Phase 1  Data pipeline, 80/10/10 split, evaluator,            DONE
           training loop, bigram baseline
  Phase 2  GPT model (6 layers, 6 heads, d=384, ~10.7M params)
  Phase 3  LSTM baseline under the same conditions
  Phase 4  Ablations and overfitting studies (validation only)
  Phase 5  One-time test-set evaluation, long-range analysis,
           report


2. SETUP (Windows, RTX 4070)
===========================

  1) Install PyTorch with CUDA using the command from
     https://pytorch.org/get-started/locally/ (Windows, Pip, CUDA).
     A plain "pip install torch" on Windows installs a CPU-only build.
  2) pip install -r requirements.txt
  3) python -c "import torch; print(torch.cuda.is_available())"
     This should print True.


3. RUNNING PHASE 1
==================

Run every command from the Code folder.

  python data/prepare.py
  python sanity_checks.py
  python train.py --config configs/bigram.json
  python analysis/plot_curves.py runs/bigram

Expected results: ten PASS lines from sanity_checks.py. The bigram starts at
loss 4.174 (= ln 65) and reaches a best validation loss of about 2.496
(3.60 bits per character). That is within 0.01 of the count-based reference
that sanity_checks.py prints. The run takes seconds.

Variants are command-line overrides, not new files:

  python train.py --config configs/bigram.json --set run_name=bigram_s2 seed=2
  python train.py --config configs/bigram.json --set patience=5 --overwrite

--set takes key=value pairs. Values are parsed as JSON, so 3e-4, null and
true work; anything that is not valid JSON is kept as a plain string. Dotted
keys reach into model_args (model_args.n_layer=4). An unknown key is an
error, which catches typos before a run starts.

Lint check:  ruff check .


4. PROJECT LAYOUT
=================

  data/prepare.py          downloads the corpus and writes the splits to
                           data/shakespeare_char/
  core/data.py             CharTokenizer, load_split (test split locked),
                           get_batch
  core/evaluation.py       deterministic loss / BPC / perplexity
  core/sampling.py         generate() and sample_text(), shared by all models
  core/config.py           DEFAULTS and load_config (file + --set overrides)
  core/utils.py            seeding, device, autocast, LR schedule, AdamW
  models/__init__.py       model registry, parameter count, checkpoint loader
  models/bigram.py         bigram baseline
  configs/                 one JSON file per experiment
  train.py                 shared training loop
  analysis/plot_curves.py  train vs. validation curves, best step marked
  sanity_checks.py         pipeline and evaluator checks
  pyproject.toml           ruff settings for the rules in section 8
  runs/<run_name>/         outputs of each run (section 5)


5. WHAT A TRAINING RUN WRITES
=============================

Everything goes to runs/<run_name>/:

  config.json     the fully resolved config (defaults + file + overrides)
  log.csv         one row per evaluation: step, lr, train_loss, val_loss,
                  val_bpc, val_ppl, gap (val minus train), tokens_seen,
                  elapsed_s
  best.pt         checkpoint with the lowest validation loss
  summary.json    params, best_step, last_step, best val loss / bpc / ppl,
                  train loss and gap at the best step, wall time, device
  samples.txt     text generated from best.pt with a fixed seed
  loss_curve.png  written by analysis/plot_curves.py


6. CONFIGURATION REFERENCE
==========================

Defaults are in DEFAULTS in core/config.py. A config file may only use these
keys. Losses are in nats per character.

  key                 default        meaning
  ------------------  -------------  -------------------------------------
  run_name            config name    output folder under runs/
  dataset             shakespeare_char  folder under data/
  model               (required)     key in MODEL_REGISTRY
  model_args          {}             keyword arguments for the model
  seed                1337           seeds Python, NumPy, PyTorch and the
                                     batch sampler
  device              auto           cuda if available, else cpu
  dtype               bfloat16       CUDA autocast type: bfloat16, float16,
                                     or float32 (autocast off)
  block_size          256            window length for training and eval
  batch_size          64             windows per optimizer step
  max_iters           5000           optimizer steps
  lr                  1e-3           peak learning rate
  min_lr              1e-4           learning rate at the end of decay
  warmup_iters        100            steps of linear warmup
  lr_decay_iters      max_iters      step where decay reaches min_lr
  weight_decay        0.1            AdamW decay, matrices only
  beta1, beta2        0.9, 0.99      AdamW betas
  grad_clip           1.0            max gradient norm; 0 turns it off
  eval_interval       250            steps between evaluations
  eval_train_windows  512            windows in the train-loss estimate
  eval_val_windows    null           null scores the whole val split
  eval_batch_size     64             windows per evaluation batch
  patience            null           stop after this many evaluations
                                     without improvement; null = never
  log_interval        50             steps between batch-loss prints;
                                     0 turns them off
  sample_prompt       "\n"           prompt for samples.txt
  sample_tokens       500            characters to generate
  sample_temperature  1.0            0 means greedy
  sample_top_k        null           null samples from all 65 characters
  sample_seed         0              seed for samples.txt

configs/bigram.json changes max_iters to 3000, lr to 0.01, min_lr to 0.001,
warmup_iters to 0, weight_decay to 0, and both intervals to 100. A 65 x 65
table trains stably at a high learning rate without warmup. Weight decay is
off because it would pull the table toward a uniform prediction, which is a
penalty with nothing to regularize.


7. WHY THE CODE BEHAVES THE WAY IT DOES
=======================================

Data and splits
---------------

* The corpus is cut into three contiguous blocks: train is the first 80%,
  validation the next 10%, test the last 10%. Windows overlap heavily (any
  start position is valid), so a split by random windows would put the same
  text in train and test. The cost: validation and test come from the end of
  the corpus (different plays from most of train), so their loss is a little
  higher than a random split would give. Also, the numbers do not match
  published results that use a 90/10 split.

* The vocabulary is built from the whole corpus, not from train only. It only
  fixes the set of 65 symbols, carries no information about the text, and
  lets one tokenizer serve every split. prepare.py prints any character that
  appears only in val/test; there are none.

* Token ids are stored as uint16. The 65 ids would fit in uint8, but uint16
  leaves room for a subword vocabulary (WikiText-2) without changing the
  loader. load_split converts them to int64 because PyTorch embedding lookups
  and indexing need int64 tensors.

* prepare.py checks the corpus hash but only warns on a mismatch. The usual
  cause is a copy saved with Windows line endings. That copy still trains, but
  "\r" becomes a 66th symbol and the numbers stop being comparable.

* load_split("test") raises PermissionError unless allow_test=True. This makes
  "use the test set once, at the end" a rule the code enforces. Only the
  Phase 5 evaluation script will pass allow_test=True to score models.
  sanity_checks.py also reads the test split once, to verify the split
  boundaries, and never scores a model on it. That line has the codebase's
  only explanatory comment (see section 8).

* train.py moves the whole train split to the GPU once (about 7 MB as int64).
  A batch is then one GPU gather, so no DataLoader or worker processes are
  needed.

Batching
--------

* get_batch draws start positions s from 0 to len(data) - block_size - 1.
  The upper bound in torch.randint is exclusive, which is why the code reads
  len(data) - block_size. This is the largest s for which the target window
  data[s+1 : s+block_size+1] still fits.

* Start positions come from a dedicated CPU torch.Generator seeded with
  cfg["seed"]. The sequence of batches therefore does not depend on how many
  random numbers model initialization or dropout use. Two configs with the same
  seed see the same batches in the same order, on CPU or GPU, so a difference
  between ablation runs comes from the setting being tested, not from
  different data order.

Evaluation
----------

* evaluate() tiles the split with non-overlapping windows, then adds one window
  that ends at the last character. From that last window it scores only the
  leftover targets. Every target is scored exactly once: 111,538 targets for
  the 111,539-character validation split, and sanity_checks.py verifies that
  count. The loss is summed over tokens and divided by the token count, so it
  does not depend on eval_batch_size.

* Because the windows do not overlap, the first positions in each window have
  little context. That is the same for every model, and it is exactly what the
  loss-by-position analysis in Phase 5 measures.

* The train-loss estimate scores 512 evenly spaced windows (131,072 targets)
  instead of the full 892,315-character train split. That is cheaper, and the
  windows are the same at every evaluation, so the train curve has no
  resampling noise. Validation is always scored in full.

* evaluate() switches the model to eval mode (dropout off) and restores the
  previous mode afterwards, even after an error. The logged train loss is
  therefore measured the same way as validation loss, so the gap between them
  is a fair measure of overfitting. A training-mode batch loss would include
  dropout noise and read too high.

* Logits are cast to float32 before cross-entropy, in each model's forward
  and in the evaluator. Under bf16 autocast, a softmax over 65 classes computed
  in bf16 (about 3 significant digits) adds noise in the third decimal of the
  loss, where model differences show up.

Training loop
-------------

* The loop evaluates at step 0 (before any update), every eval_interval steps,
  and at the last step. Step 0 records the untrained baseline at the start of
  every curve. For the bigram that value is ln 65 = 4.174.

* Only the checkpoint with the lowest validation loss is saved (best.pt). Its
  step is the early-stopping point recorded in summary.json. The comparison is
  strict (<), so a tie keeps the earlier checkpoint.

* patience is off by default, so a run continues past its best step and the
  curve shows whether validation loss rises. That rise is the overfitting
  evidence the grader asked for. Set patience to save time in ablations.

* summary.json and samples.txt come from best.pt, not from the final weights,
  so they describe the model that would be reported.

* log.csv is flushed after every row. A run can be plotted while it trains,
  and the log survives a crash.

* A run will not overwrite runs/<run_name> without --overwrite. An ablation
  launched with a forgotten run_name cannot silently replace a finished
  result.

* The batch loss prints every log_interval steps, except on evaluation steps,
  where the evaluation line already prints.

* In the bigram run the best step is 1500 of 3000. After that, validation loss
  rises by about 0.001 while train loss keeps falling: the table starts
  fitting bigram frequencies specific to the train text. This is a very small
  version of the overfitting pattern expected from the GPT.

Optimization
------------

* Learning rate: linear warmup over warmup_iters, then cosine decay to min_lr
  at lr_decay_iters, then constant. During warmup the rate is
  lr * (step + 1) / (warmup_iters + 1), so step 0 already has a small
  non-zero rate.

* Weight decay applies only to tensors with two or more dimensions (weight
  matrices and embeddings). Biases and LayerNorm gains are excluded because
  pushing them toward zero does not regularize and can hurt training.

* Gradients are clipped to norm 1.0. This guards against the occasional loss
  spikes Transformers show early in training.

* AdamW uses the fused CUDA kernel on GPU. The maths is the same with fewer
  kernel launches.

* Mixed precision: bf16 autocast on CUDA. The RTX 4070 supports bf16 natively,
  and bf16 has the same exponent range as float32, so no gradient scaler is
  needed. On a GPU without bf16 the code falls back to fp16. Without a scaler,
  fp16 gradients can underflow, but this cannot happen on the 4070. On CPU,
  autocast is off.

* TF32 is enabled for float32 matrix multiplies on CUDA. It is faster on
  Ampere and Ada GPUs, and its effect on the loss is negligible.

Models and generation
---------------------

* The bigram is a 65 x 65 table of logits initialized to zero. Its first
  prediction is uniform, so the initial loss is exactly ln 65 = 4.174, which
  checks the loss computation. It can only learn P(next | current), so its
  best possible loss is the bigram entropy of the text. sanity_checks.py
  computes that from counts as 2.4953, and the trained model reaches 2.4959.
  Agreement to 0.001 shows that batching, loss, optimizer and evaluator are
  consistent.

* Every model sets context_length, and generate() crops the running text to it
  before each step. It is 1 for the bigram, because only the last character
  matters. It will be 256 for the GPT, whose position table has no entries
  beyond that. None means no cropping.

* generate() samples from softmax(logits / temperature) with
  torch.multinomial. A temperature below 1 sharpens the distribution, above 1
  flattens it, and 0 takes the argmax. top_k keeps the k largest logits and
  sets the rest to -inf.

* sample_text() uses its own generator seeded with sample_seed. A model with
  the same prompt, temperature, top_k and seed always produces the same text,
  and different models get the same random draws. The matched-prompt
  comparison in Phase 5 relies on this.

* count_parameters counts each tensor once. The GPT's tied input embedding and
  output layer will therefore count once, as in the proposal's 10.7M figure.

* load_checkpoint calls torch.load with weights_only=False because the
  checkpoint stores the config dict and vocabulary along with the weights.
  Only load checkpoints you made yourself.


8. STYLE CONSTRAINTS
====================

Every file follows these rules, and later phases must too. "ruff check ."
enforces the ones marked [ruff].

Formatting

  - Python 3.9 or newer. Every module starts with
    "from __future__ import annotations".
  - 4-space indentation. Maximum line length 110 characters. [ruff]
  - Imports in three blocks: standard library, third-party, project
    (core, models), each sorted alphabetically. No wildcard imports. [ruff]
  - Double quotes for strings. f-strings for all formatting.
  - Continuation lines align with the opening bracket.
  - No unused imports or variables, and no mutable default arguments. [ruff]

Comments and docstrings

  - No module docstrings, no section-divider comments, and no comments that
    restate what the code does.
  - Each public function and class in core/ and models/ has exactly one
    docstring line, saying what it returns or does. Scripts, private helpers
    (leading underscore) and obvious one-liners such as set_seed get none.
  - An inline comment is allowed only where correct code would otherwise look
    like a bug. There is currently one, on the test-split read in
    sanity_checks.py.
  - Linter directives are allowed only with a specific code, e.g.
    "# noqa: E402".
  - Explanations of why the code behaves as it does go in section 7 of this
    file, not in the code.

Naming

  - snake_case for functions and variables, PascalCase for classes,
    UPPER_CASE for module-level constants.
  - Config files and run names are lower_snake_case and name what changed
    from the base config, e.g. gpt_L4, gpt_nodrop, lstm_ctx128.

Types and interfaces

  - Type hints on every parameter and return value in core/ and models/.
    The exceptions are parameters that accept any model or tokenizer, any
    JSON value, and __init__ return types.
  - Every model returns (logits, loss) from forward(idx, targets=None), with
    loss None when targets is None. Logits are cast to float32 before
    cross-entropy, and every model sets context_length.
  - Functions that switch a model to eval mode restore its previous mode in a
    finally block.

Files and paths

  - All paths use pathlib and are built from PROJECT_ROOT or __file__. No
    os.chdir and no hard-coded absolute paths, so the folder can move (as it
    already did into Code/).
  - Every text read and write passes encoding="utf-8". Otherwise Windows
    falls back to cp1252.
  - CSV files are opened with newline="". Otherwise Windows writes a blank
    line between rows.

Behaviour

  - No randomness without an explicit seed or torch.Generator.
  - Only the Phase 5 evaluation script may score models on the test split.
  - Configuration lives in configs/*.json and --set. No hyperparameters are
    hard-coded in model or training code.
  - A new setting gets an entry in DEFAULTS whose default leaves existing
    configs unchanged, plus a row in section 6.
  - Errors raise with a message that says how to fix them (for example
    "Run `python data/prepare.py` first").
  - Scripts print progress to stdout and write files only under data/,
    runs/, or the path given with --out.


9. ADDING A MODEL
=================

  1) Create models/<name>.py with a class that takes vocab_size plus its own
     keyword arguments, follows the interface in section 8, and sets
     context_length.
  2) Add it to MODEL_REGISTRY in models/__init__.py.
  3) Add configs/<name>.json with "model": "<name>" and its model_args.

train.py, evaluate(), generate() and plot_curves.py then work with it
unchanged.
