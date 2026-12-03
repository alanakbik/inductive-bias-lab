"""
The full comparison: for every task and attention type, train a model and evaluate it,
then write a comparison table and plots per task (via compare.py).
Set the variables below and run:  python run_all.py
"""

import os

import torch

from compare import compare_runs
from corpus import Corpus
from model import TransformerLM
from trainer import Trainer

# ------------------------------------------------------------------ settings
TASKS = ["recall", "copy", "parity", "modsum"]
ATTENTIONS = ["causal", "bidirectional"]
SEED = 0

# model hyperparameters (identical for all runs)
TARGET_PARAMS = 1_000_000
N_LAYERS = 4
N_HEADS = 4

# training hyperparameters (identical for all runs)
CONTEXT_LENGTH = 127
BATCH_SIZE = 32
CHUNK_SIZE = {"causal": 32, "bidirectional": 4}   # memory only, does not change the result
STEPS = 5000
LR = 1e-3

# ------------------------------------------------------------------ runs
for task in TASKS:
    corpus = Corpus(f"data/{task}")
    run_dirs = []
    for attention in ATTENTIONS:
        out_dir = f"runs/{task}_{attention}"
        torch.manual_seed(SEED)
        model = TransformerLM.with_target_params(corpus.vocab, TARGET_PARAMS, n_layers=N_LAYERS,
                                                 n_heads=N_HEADS, attention=attention)
        Trainer(model, corpus).train(
            out_dir,
            context_length=CONTEXT_LENGTH,
            batch_size=BATCH_SIZE,
            mini_batch_chunk_size=CHUNK_SIZE[attention],
            steps=STEPS,
            lr=LR,
            seed=SEED,
        )
        with open(os.path.join(out_dir, "accuracy.tsv"), "w") as f:
            f.write("test_length\taccuracy\n")
            for length, lines in corpus.test_sets.items():
                f.write(f"{length}\t{model.evaluate(lines):.4f}\n")
        run_dirs.append(out_dir)

    compare_runs(run_dirs, out_dir=f"results/{task}", title=task)
