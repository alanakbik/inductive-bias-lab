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
CORPORA = ["recall", "copy", "parity", "modsum"]
ATTENTIONS = ["causal", "bidirectional"]
LOSS_ON = "answers"                                # "all" = language modelling, "answers" = prefix completion
SEED = 0

# model hyperparameters (identical for all runs)
ATTEND_ACROSS_LINES = False                        # False = document masking (attention only within a line)
TARGET_PARAMS = 1_000_000
N_LAYERS = 4
N_HEADS = 4

# training hyperparameters (identical for all runs)
CONTEXT_LENGTH = 127
BATCH_SIZE = 32
CHUNK_SIZE = {"causal": 32, "bidirectional": 4}   # memory only, does not change the result
STEPS = 20000
LR = 3e-4
EVAL_EVERY = 1000

# ------------------------------------------------------------------ runs
for corpus_name in CORPORA:
    corpus = Corpus(f"data/{corpus_name}")
    run_dirs = []
    for attention in ATTENTIONS:
        out_dir = f"runs/{corpus_name}_{attention}_{LOSS_ON}"
        torch.manual_seed(SEED)
        model = TransformerLM.with_target_params(corpus.vocab, TARGET_PARAMS, n_layers=N_LAYERS, n_heads=N_HEADS,
                                                 attention=attention, attend_across_lines=ATTEND_ACROSS_LINES)
        Trainer(model, corpus).train(
            out_dir,
            loss_on=LOSS_ON,
            context_length=CONTEXT_LENGTH,
            batch_size=BATCH_SIZE,
            mini_batch_chunk_size=CHUNK_SIZE[attention],
            steps=STEPS,
            lr=LR,
            eval_every=EVAL_EVERY,
            seed=SEED,
        )
        with open(os.path.join(out_dir, "final_results.tsv"), "w") as f:
            f.write("metric\tvalue\n")
            for length, lines in corpus.test_sets.items():
                f.write(f"acc_len{length}\t{model.evaluate_accuracy(lines):.4f}\n")
            if corpus.test_lines:
                f.write(f"test_ppl\t{model.evaluate_perplexity(corpus.test_lines, CONTEXT_LENGTH):.4f}\n")
        run_dirs.append(out_dir)

    compare_runs(run_dirs, out_dir=f"results/{corpus_name}_{LOSS_ON}", title=corpus_name)
