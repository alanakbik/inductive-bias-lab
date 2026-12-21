"""
One experiment: train one model on one corpus, then evaluate it.
Set the variables below and run:  python experiment.py

Works for synthetic tasks (data/recall, data/parity, ...) and for plain text such as WikiText
(data/wikitext2 with train.txt, valid.txt, test.txt; see prepare_wikitext.py).
"""

import os

import torch

from corpus import Corpus
from model import TransformerLM
from trainer import Trainer

# ------------------------------------------------------------------ settings
CORPUS = "recall"                     # a folder in data/ (generated automatically for tasks in tasks.py)
DOCUMENT_SEPARATOR = "\n"             # "\n": one document per line (tasks); "\n\n": blank line between documents (text)
ATTENTION = "causal"                  # "causal" or "bidirectional"
LOSS_ON = "answers"                   # "all" = language modelling, "answers" = prefix completion (tasks only)
SEED = 0                              # model initialisation and data order

# model hyperparameters
ATTEND_ACROSS_LINES = False           # False = document masking: attention only within a document (= example)
POSITION_ENCODING = "rope"            # "rope" (Llama) or "alibi" (fixed distance penalty on attention scores)
DIM = 128
N_LAYERS = 4
N_HEADS = 4
TARGET_PARAMS = None                  # e.g. 1_000_000: choose DIM automatically for this parameter count

# training hyperparameters
CONTEXT_LENGTH = 127                  # odd -> no padding when the bidirectional LM packs all targets
WINDOW_START = "line"                 # "line": windows start at a line (tasks); "any": at any token (WikiText)
EVAL_CONTEXT_LENGTHS = []             # text only: also evaluate perplexity with longer windows, e.g. [255, 511]
                                      # (positions/distances the model never saw in training)
BATCH_SIZE = 32                       # windows per optimizer step
MINI_BATCH_CHUNK_SIZE = 32            # windows per forward pass: memory only, the results are identical.
                                      # Lower it (e.g. to 4 for bidirectional) if the GPU runs out of memory.
STEPS = 20000
LR = 3e-4
WARMUP_STEPS = 500
MIN_LR_RATIO = 0.1
WEIGHT_DECAY = 0.1
EVAL_EVERY = 1000                     # evaluate during training (accuracy on test sets, valid perplexity)

POSITIONS = "" if POSITION_ENCODING == "rope" else f"_{POSITION_ENCODING}"   # rope runs keep their old names
OUT_DIR = f"runs/{CORPUS}_{ATTENTION}{POSITIONS}_{LOSS_ON}_lr{LR:g}_seed{SEED}"

# speed only (same computation; for long runs on a GPU)
FUSED_ATTENTION = False               # PyTorch's fused attention kernel instead of the written-out version
COMPILE = False                       # torch.compile the network
DTYPE = "float32"                     # "bfloat16" = mixed precision on the GPU

SHOW_BATCH = False                    # print how one short window is processed, then stop

# ------------------------------------------------------------------ data
corpus = Corpus(f"data/{CORPUS}", document_separator=DOCUMENT_SEPARATOR)

# ------------------------------------------------------------------ model
torch.manual_seed(SEED)               # same seed -> every model of the same size starts from the same weights
if TARGET_PARAMS is None:
    model = TransformerLM(corpus.vocab, dim=DIM, n_layers=N_LAYERS, n_heads=N_HEADS, attention=ATTENTION,
                          attend_across_lines=ATTEND_ACROSS_LINES, fused_attention=FUSED_ATTENTION,
                          position_encoding=POSITION_ENCODING)
else:
    model = TransformerLM.with_target_params(corpus.vocab, TARGET_PARAMS, n_layers=N_LAYERS, n_heads=N_HEADS,
                                             attention=ATTENTION, attend_across_lines=ATTEND_ACROSS_LINES,
                                             fused_attention=FUSED_ATTENTION, position_encoding=POSITION_ENCODING)

if SHOW_BATCH:
    while True:  # a short window; for prefix completion one that contains at least one answer
        tokens, answer_flags = corpus.sample_sequences(batch_size=1, context_length=21)
        if LOSS_ON == "all" or answer_flags[0, 1:].any():
            break
    model.show_batch(tokens[0], target_mask=answer_flags[0, 1:] if LOSS_ON == "answers" else None)
    raise SystemExit

# ------------------------------------------------------------------ training
trainer = Trainer(model, corpus)
trainer.train(
    OUT_DIR,
    loss_on=LOSS_ON,
    context_length=CONTEXT_LENGTH,
    window_start=WINDOW_START,
    batch_size=BATCH_SIZE,
    mini_batch_chunk_size=MINI_BATCH_CHUNK_SIZE,
    steps=STEPS,
    lr=LR,
    warmup_steps=WARMUP_STEPS,
    min_lr_ratio=MIN_LR_RATIO,
    weight_decay=WEIGHT_DECAY,
    eval_every=EVAL_EVERY,
    seed=SEED,
    compile=COMPILE,
    dtype=DTYPE,
)

# ------------------------------------------------------------------ final evaluation
results = {}
for length, lines in corpus.test_sets.items():          # tasks: exact match on the full test sets
    results[f"acc_len{length}"] = model.evaluate_accuracy(lines)
if corpus.test_lines:                                   # text: perplexity on valid.txt and test.txt
    for length in [CONTEXT_LENGTH] + EVAL_CONTEXT_LENGTHS:
        name = "" if length == CONTEXT_LENGTH else f"_ctx{length}"     # valid_ppl, valid_ppl_ctx255, ...
        # bidirectional: every window becomes ~length/2 packed rows, so long windows go one at a time
        batch = 8 if ATTENTION == "causal" or length == CONTEXT_LENGTH else 1
        for split, lines in [("valid", corpus.valid_lines), ("test", corpus.test_lines)]:
            if lines:
                results[f"{split}_ppl{name}"] = model.evaluate_perplexity(lines, length, batch_size=batch)

with open(os.path.join(OUT_DIR, "final_results.tsv"), "w") as f:
    f.write("metric\tvalue\n")
    for name, value in results.items():
        f.write(f"{name}\t{value:.4f}\n")
        print(f"{name:20s} {value:.4f}")
