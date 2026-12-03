# Inductive biases of sequence models: a small, readable lab

Train small language models on synthetic tasks and compare how different architectures
learn them. Currently there are two modes of the same Llama-style transformer:

| mode | attention | predictions per forward pass |
|---|---|---|
| `causal` | each token sees only the tokens to its left | n (every position predicts the next token) |
| `bidirectional` | the input is a prefix and every token sees the whole prefix | 1 per prefix (the last prefix token predicts the next token) |

**The comparison is controlled.** Both modes are trained on the same sequences, in the same order,
with the same target tokens. They take the same number of optimizer steps with the same loss
normalisation and start from identical weights. The bidirectional LM turns each sequence into n prefixes,
packs them two per row (prefix k next to prefix n−k), and accumulates gradients over all of them
before each optimizer step.

## Files

| file | what it does |
|---|---|
| `tasks.py` | task generators; writes `data/<task>/train.txt` and `test_len*.txt` as plain text |
| `model.py` | Llama-style transformer (RMSNorm, RoPE, SwiGLU), attention written out explicitly |
| `train.py` | tokenizer, bidirectional packing, training loop (AdamW, warmup and cosine decay), logging |
| `evaluate.py` | greedy decoding, exact-match accuracy per test length, comparison plots |
| `check_packing.py` | sanity check: packed prefixes with causal masks reproduce the causal LM exactly |
| `check_against_hf.py` | optional: our model and HF `LlamaForCausalLM` give identical logits |
| `run_all.sh` | all tasks × both modes, then evaluation |

Requirements: `torch`, `matplotlib` (and `transformers` only for `check_against_hf.py`).

## Quick start

```bash
python tasks.py --task recall
python train.py --data data/recall/train.txt --mode causal        --out_dir runs/recall_causal
python train.py --data data/recall/train.txt --mode bidirectional --out_dir runs/recall_bidir
python evaluate.py --data_dir data/recall --runs runs/recall_causal runs/recall_bidir
```

Each run folder has `log.tsv` (the loss curve as text), `loss.png` and `model.pt`.
`results/<task>/` has `accuracy.tsv`, `accuracy.png` (accuracy against test length) and `loss.png`
(both runs' loss curves on one plot; they are comparable because the targets are identical).

## Looking inside

Print how one sequence becomes model inputs: tokens, positions, attention mask and,
for the bidirectional LM, the n prediction tasks and how they are packed into rows:

```bash
python train.py --data data/recall/train.txt --mode causal        --context_length 8 --show_batch
python train.py --data data/recall/train.txt --mode bidirectional --context_length 8 --show_batch
```

The training loop in `train.py` is a single block with no helper calls. You can put a
`print(...)` anywhere in it to see the tensors.

## Important flags (`train.py`)

| flag | meaning |
|---|---|
| `--context_length` | n, tokens per training sequence |
| `--batch_size` | sequences per optimizer step |
| `--micro_batch_size` | bidirectional only: packed rows per forward pass (memory knob, does not change the math) |
| `--dim`, `--n_layers`, `--n_heads` | model size |
| `--target_params` | choose the width automatically to hit this parameter count (overrides `--dim`) |
| `--steps`, `--lr`, `--warmup_steps`, `--min_lr_ratio`, `--weight_decay` | AdamW with linear warmup and cosine decay |

The exact parameter count is printed at startup, both with and without the embedding and output layers.

## Things worth knowing

- **Data format.** Each line is `<prompt> = <answer>`, for example `a 4 k 7 q 1 ? k = 7`. All lines are concatenated
  into one token stream with an `<eol>` token after each line, and training windows of n+1 tokens are cut out of it at random.
  This is ordinary LM pretraining, so the model learns from the data that the answer follows `=`.
- **The loss does not go to zero.** Most tokens (random keys, bits, letters) can't be predicted.
  Watch the accuracy on the answers, not the absolute loss.
- **Compute.** Per optimizer step, the bidirectional LM processes about n/2 times as many rows as the causal LM.
  That extra compute is the cost of its inductive bias.
- **Evaluation** re-processes the full sequence at every decoding step (no KV cache). For the
  bidirectional LM, the whole current sequence is one prefix with a full attention mask, exactly as in training.

## Extending

- **New task:** write `my_task(rng, length) -> (prompt, answer)` in `tasks.py` and add it to `TASKS`
  together with its training and test lengths.
- **New architecture** (RNN, Gated DeltaNet, ...): implement `forward(tokens, attn_mask, positions) -> logits`.
  A recurrent model can simply ignore `attn_mask` and `positions`, and it then works with the `causal` mode as it is.
