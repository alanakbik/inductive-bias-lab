"""
The full comparison: for every task, attention type, learning rate and seed, train a model and
evaluate it. Then, per task (via compare.py):
  - every run individually
  - every configuration (attention type + learning rate) summarised over seeds
  - the learning-rate sweep: the best learning rate for every attention type
  - best vs. best: every attention type at ITS best learning rate, summarised over seeds
Set the variables below and run:  python run_all.py
"""

import os

import torch

from compare import compare_learning_rates, compare_runs, compare_seeds
from corpus import Corpus
from model import TransformerLM
from trainer import Trainer

# ------------------------------------------------------------------ settings
CORPORA = ["recall", "copy", "parity", "modsum"]
ATTENTIONS = ["causal", "bidirectional"]
LRS = [1e-4, 3e-4, 1e-3]                           # every attention type is tried with every learning rate ...
SEEDS = [0, 1, 2]                                  # ... and every configuration is trained once per seed
LOSS_ON = "answers"                                # "all" = language modelling, "answers" = prefix completion
SELECT_METRIC = "acc_len16"                        # decides the best learning rate per attention type
THRESHOLD = 0.9                                    # for "first step with accuracy >= THRESHOLD"

# model hyperparameters (identical for all runs)
ATTEND_ACROSS_LINES = False                        # False = document masking (attention only within a line)
TARGET_PARAMS = 1_000_000
N_LAYERS = 4
N_HEADS = 4

# training hyperparameters (identical for all runs, except the learning rate)
CONTEXT_LENGTH = 127
BATCH_SIZE = 32
CHUNK_SIZE = {"causal": 32, "bidirectional": 4}   # memory only, does not change the result
STEPS = 20000
EVAL_EVERY = 1000

# ------------------------------------------------------------------ runs
for corpus_name in CORPORA:
    corpus = Corpus(f"data/{corpus_name}")
    families = {}  # attention type -> {learning rate: run folders, one per seed}
    for attention in ATTENTIONS:
        families[attention] = {}
        for lr in LRS:
            families[attention][lr] = []
            for seed in SEEDS:
                out_dir = f"runs/{corpus_name}_{attention}_{LOSS_ON}_lr{lr:g}_seed{seed}"
                torch.manual_seed(seed)  # same seed -> causal and bidirectional start from the same weights
                model = TransformerLM.with_target_params(corpus.vocab, TARGET_PARAMS, n_layers=N_LAYERS,
                                                         n_heads=N_HEADS, attention=attention,
                                                         attend_across_lines=ATTEND_ACROSS_LINES)
                Trainer(model, corpus).train(
                    out_dir,
                    loss_on=LOSS_ON,
                    context_length=CONTEXT_LENGTH,
                    batch_size=BATCH_SIZE,
                    mini_batch_chunk_size=CHUNK_SIZE[attention],
                    steps=STEPS,
                    lr=lr,
                    eval_every=EVAL_EVERY,
                    seed=seed,           # same seed -> same windows in the same order
                )
                with open(os.path.join(out_dir, "final_results.tsv"), "w") as f:
                    f.write("metric\tvalue\n")
                    for length, lines in corpus.test_sets.items():
                        f.write(f"acc_len{length}\t{model.evaluate_accuracy(lines):.4f}\n")
                    if corpus.test_lines:
                        f.write(f"test_ppl\t{model.evaluate_perplexity(corpus.test_lines, CONTEXT_LENGTH):.4f}\n")
                families[attention][lr].append(out_dir)

    out_dir = f"results/{corpus_name}_{LOSS_ON}"
    groups = {f"{attention}_lr{lr:g}": run_dirs for attention, by_lr in families.items() for lr, run_dirs in by_lr.items()}
    compare_runs([d for run_dirs in groups.values() for d in run_dirs], out_dir, title=corpus_name)   # every run
    compare_seeds(groups, out_dir, title=corpus_name, threshold=THRESHOLD)                           # every configuration
    best = compare_learning_rates(families, out_dir, title=corpus_name, select_metric=SELECT_METRIC,
                                  threshold=THRESHOLD)                                               # lr sweep
    compare_seeds({f"{attention}_lr{lr:g} (best)": run_dirs for attention, (lr, run_dirs) in best.items()},
                  os.path.join(out_dir, "best_lr"), title=corpus_name, threshold=THRESHOLD)          # best vs. best
