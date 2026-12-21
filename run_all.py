"""
The full comparison: for every task, attention type, learning rate and seed, train a model and
evaluate it. Then, per task (via compare.py):
  - every run individually
  - every configuration (attention type + learning rate) summarised over seeds
  - the learning-rate sweep: the best learning rate for every attention type
  - best vs. best: every attention type at ITS best learning rate, summarised over seeds
Set the variables below and run:  python run_all.py

Running in parallel (several processes, on one or more GPUs)
------------------------------------------------------------
The models are small, so one run leaves a large GPU mostly idle. Instead, start NUM_SHARDS
processes; process SHARD trains every NUM_SHARDS-th run. SHARD is the only setting that comes
from outside (an environment variable), because it is the one thing that differs between the
processes. Example with NUM_SHARDS = 8 on two GPUs (4 processes per GPU):

    python tasks.py                                      # create the data once, before starting
    for i in 0 1 2 3 4 5 6 7; do
      OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=$((i % 2)) SHARD=$i python run_all.py &
    done
    wait
    python run_all.py                                    # without SHARD: only the comparison is left

Without SHARD, run_all.py trains every run that is not finished yet (all of them on the first
call) and then writes the comparison.
"""

import os

import torch

from compare import compare_learning_rates, compare_runs, compare_seeds
from corpus import Corpus
from model import TransformerLM
from trainer import Trainer

# ------------------------------------------------------------------ settings
CORPORA = ["recall", "copy", "parity", "modsum"]
DOCUMENT_SEPARATOR = "\n"                          # "\n": one document per line (tasks); "\n\n": blank line between documents (text)
ATTENTIONS = ["causal", "bidirectional"]
LRS = [1e-4, 3e-4, 1e-3]                           # every attention type is tried with every learning rate ...
SEEDS = [0, 1, 2]                                  # ... and every configuration is trained once per seed
LOSS_ON = "answers"                                # "all" = language modelling, "answers" = prefix completion
SELECT_METRIC = "acc_len16"                        # decides the best learning rate per attention type
                                                   # (text corpora: "valid_ppl", lower is better)
THRESHOLD = 0.9                                    # for "first step with accuracy >= THRESHOLD"
NUM_SHARDS = 8                                     # number of parallel processes (only used if SHARD is set)

# model hyperparameters (identical for all runs)
ATTEND_ACROSS_LINES = False                        # False = document masking (attention only within a document)
POSITION_ENCODING = "rope"                         # "rope" (Llama) or "alibi" (fixed distance penalty on scores)
TARGET_PARAMS = 1_000_000
N_LAYERS = 4
N_HEADS = 4

# training hyperparameters (identical for all runs, except the learning rate)
CONTEXT_LENGTH = 127
WINDOW_START = "line"                              # "line": windows start at a line (tasks); "any": anywhere (text)
EVAL_CONTEXT_LENGTHS = []                          # text only: perplexity also with longer windows, e.g. [255, 511]
BATCH_SIZE = 32
CHUNK_SIZE = {"causal": 32, "bidirectional": 32}  # windows per forward pass: memory only, the results are identical.
                                                   # Lower it (e.g. bidirectional: 4) if the GPU runs out of memory.
STEPS = 20000
EVAL_EVERY = 250                                   # finer resolution for "how fast is the threshold reached"

# speed only (same computation; recommended for long sweeps on GPUs)
FUSED_ATTENTION = False                            # PyTorch's fused attention kernel
COMPILE = False                                    # torch.compile the network
DTYPE = "float32"                                  # "bfloat16" = mixed precision on the GPU

SHARD = int(os.environ["SHARD"]) if "SHARD" in os.environ else None


POSITIONS = "" if POSITION_ENCODING == "rope" else f"_{POSITION_ENCODING}"   # rope runs keep their old names


def run_dir(corpus_name, attention, lr, seed):
    return f"runs/{corpus_name}_{attention}{POSITIONS}_{LOSS_ON}_lr{lr:g}_seed{seed}"


# ------------------------------------------------------------------ the list of all runs
all_runs = [(corpus_name, attention, lr, seed)
            for corpus_name in CORPORA for attention in ATTENTIONS for lr in LRS for seed in SEEDS]
if SHARD is None:
    my_runs = all_runs
else:
    my_runs = all_runs[SHARD::NUM_SHARDS]          # every NUM_SHARDS-th run, starting at SHARD
    for corpus_name in CORPORA:                    # parallel processes must not generate the same files at once
        if not os.path.exists(f"data/{corpus_name}/train.txt"):
            raise SystemExit(f"data/{corpus_name} is missing: run `python tasks.py` once before starting the shards")
    print(f"shard {SHARD} of {NUM_SHARDS}: {len(my_runs)} of {len(all_runs)} runs")

# ------------------------------------------------------------------ training
corpora = {}
for corpus_name, attention, lr, seed in my_runs:
    out_dir = run_dir(corpus_name, attention, lr, seed)
    if os.path.exists(os.path.join(out_dir, "final_results.tsv")):
        print(f"skipping {out_dir}: already finished")
        continue
    if corpus_name not in corpora:
        corpora[corpus_name] = Corpus(f"data/{corpus_name}", document_separator=DOCUMENT_SEPARATOR)
    corpus = corpora[corpus_name]

    torch.manual_seed(seed)  # same seed -> causal and bidirectional start from the same weights
    model = TransformerLM.with_target_params(corpus.vocab, TARGET_PARAMS, n_layers=N_LAYERS, n_heads=N_HEADS,
                                             attention=attention, attend_across_lines=ATTEND_ACROSS_LINES,
                                             fused_attention=FUSED_ATTENTION, position_encoding=POSITION_ENCODING)
    Trainer(model, corpus).train(
        out_dir,
        loss_on=LOSS_ON,
        context_length=CONTEXT_LENGTH,
        window_start=WINDOW_START,
        batch_size=BATCH_SIZE,
        mini_batch_chunk_size=CHUNK_SIZE[attention],
        steps=STEPS,
        lr=lr,
        eval_every=EVAL_EVERY,
        seed=seed,           # same seed -> same windows in the same order
        compile=COMPILE,
        dtype=DTYPE,
    )
    with open(os.path.join(out_dir, "final_results.tsv"), "w") as f:
        f.write("metric\tvalue\n")
        for length, lines in corpus.test_sets.items():
            f.write(f"acc_len{length}\t{model.evaluate_accuracy(lines):.4f}\n")
        if corpus.test_lines:  # text: perplexity at the training context length (valid_ppl) and at longer ones
            for length in [CONTEXT_LENGTH] + EVAL_CONTEXT_LENGTHS:
                name = "" if length == CONTEXT_LENGTH else f"_ctx{length}"
                # bidirectional: every window becomes ~length/2 packed rows, so long windows go one at a time
                batch = 8 if attention == "causal" or length == CONTEXT_LENGTH else 1
                for split, lines in [("valid", corpus.valid_lines), ("test", corpus.test_lines)]:
                    if lines:
                        ppl = model.evaluate_perplexity(lines, length, batch_size=batch)
                        f.write(f"{split}_ppl{name}\t{ppl:.4f}\n")

# ------------------------------------------------------------------ comparison (only in the single, non-sharded process)
if SHARD is not None:
    raise SystemExit(f"shard {SHARD} done. When all shards are finished, run `python run_all.py` for the comparison.")

for corpus_name in CORPORA:
    families = {attention: {lr: [run_dir(corpus_name, attention, lr, seed) for seed in SEEDS] for lr in LRS}
                for attention in ATTENTIONS}
    groups = {f"{attention}_lr{lr:g}": dirs for attention, by_lr in families.items() for lr, dirs in by_lr.items()}
    out_dir = f"results/{corpus_name}{POSITIONS}_{LOSS_ON}"
    compare_runs([d for dirs in groups.values() for d in dirs], out_dir, title=corpus_name)        # every run
    compare_seeds(groups, out_dir, title=corpus_name, threshold=THRESHOLD)                        # every configuration
    best = compare_learning_rates(families, out_dir, title=corpus_name, select_metric=SELECT_METRIC,
                                  threshold=THRESHOLD)                                            # lr sweep
    compare_seeds({f"{attention}_lr{lr:g} (best)": dirs for attention, (lr, dirs) in best.items()},
                  os.path.join(out_dir, "best_lr"), title=corpus_name, threshold=THRESHOLD)       # best vs. best
