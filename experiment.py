"""
One experiment: train one model on one task, then evaluate it on all test lengths.
Set the variables below and run:  python experiment.py
"""

import os

import torch

from corpus import Corpus
from model import TransformerLM
from trainer import Trainer

# ------------------------------------------------------------------ settings
TASK = "recall"                       # a folder in data/ (generated automatically for tasks in tasks.py)
ATTENTION = "bidirectional"           # "causal" or "bidirectional"
OUT_DIR = f"runs/{TASK}_{ATTENTION}"
SEED = 0                              # model initialisation and data order

# model hyperparameters
DIM = 128
N_LAYERS = 4
N_HEADS = 4
TARGET_PARAMS = None                  # e.g. 1_000_000: choose DIM automatically for this parameter count

# training hyperparameters
CONTEXT_LENGTH = 127                  # odd -> no padding in bidirectional packing
BATCH_SIZE = 32                       # sequences per optimizer step
MINI_BATCH_CHUNK_SIZE = 4 if ATTENTION == "bidirectional" else 32   # sequences per forward pass (memory only)
STEPS = 3000
LR = 1e-3
WARMUP_STEPS = 200
MIN_LR_RATIO = 0.1
WEIGHT_DECAY = 0.1

SHOW_BATCH = False                    # print how one short sequence is processed, then stop

# ------------------------------------------------------------------ data
corpus = Corpus(f"data/{TASK}")

# ------------------------------------------------------------------ model
torch.manual_seed(SEED)               # same seed -> every model of the same size starts from the same weights
if TARGET_PARAMS is None:
    model = TransformerLM(corpus.vocab, dim=DIM, n_layers=N_LAYERS, n_heads=N_HEADS, attention=ATTENTION)
else:
    model = TransformerLM.with_target_params(corpus.vocab, TARGET_PARAMS, n_layers=N_LAYERS,
                                             n_heads=N_HEADS, attention=ATTENTION)

if SHOW_BATCH:
    model.show_batch(corpus.sample_sequences(batch_size=1, context_length=9)[0])
    raise SystemExit

# ------------------------------------------------------------------ training
trainer = Trainer(model, corpus)
trainer.train(
    OUT_DIR,
    context_length=CONTEXT_LENGTH,
    batch_size=BATCH_SIZE,
    mini_batch_chunk_size=MINI_BATCH_CHUNK_SIZE,
    steps=STEPS,
    lr=LR,
    warmup_steps=WARMUP_STEPS,
    min_lr_ratio=MIN_LR_RATIO,
    weight_decay=WEIGHT_DECAY,
    seed=SEED,
)

# ------------------------------------------------------------------ evaluation
with open(os.path.join(OUT_DIR, "accuracy.tsv"), "w") as f:
    f.write("test_length\taccuracy\n")
    for length, lines in corpus.test_sets.items():
        accuracy = model.evaluate(lines)
        f.write(f"{length}\t{accuracy:.4f}\n")
        print(f"test length {length:4d}: exact-match accuracy {accuracy:.3f}")
