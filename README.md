# Inductive biases of sequence models: a small, readable lab

Train small language models on synthetic tasks and compare how different architectures
learn them. Currently there are two attention types for the same Llama-style transformer:

| attention | how the model sees a sequence | predictions per forward-pass row |
|---|---|---|
| `causal` | each token sees only the tokens to its left | n (every position predicts the next token) |
| `bidirectional` | the sequence is cut into prefixes, and every token sees its whole prefix | 1 per prefix (the last prefix token predicts the next token), packed two prefixes per row |

**The comparison is controlled.** All models are trained on the same sequences, in the same order,
with the same target tokens. They take the same number of optimizer steps with the same loss
normalisation, and models of the same size start from identical weights.

## Files

| file | contains |
|---|---|
| `tasks.py` | task generators (`TASKS`) and `write_task_data`; data is written as plain text files |
| `corpus.py` | `Corpus`: training lines, test sets and vocabulary of one task |
| `model.py` | `Transformer` (the Llama network) and `TransformerLM` (attention type, packing, loss, generation, evaluation, save/load) |
| `trainer.py` | `Trainer`: the training loop (AdamW, warmup and cosine decay, gradient accumulation, logging) |
| `experiment.py` | **one run**: settings at the top, then training and evaluation |
| `run_all.py` | all tasks × attention types, followed by a comparison per task |
| `compare.py` | accuracy table and plots for finished runs |
| `check_packing.py` | sanity checks: packing reproduces the causal LM, and the chunk size doesn't change gradients |
| `check_against_hf.py` | optional: our network and HF `LlamaForCausalLM` give identical logits |

Requirements: `pip install -r requirements.txt` (`torch`, `matplotlib`; `transformers` is only needed for `check_against_hf.py`).

## Quick start

All scripts are configured by variables at the top of the file. There are no command-line arguments.

```bash
python experiment.py     # TASK = "recall", ATTENTION = "bidirectional", ...
                         # then set ATTENTION = "causal" and run again
python compare.py        # table + plots in results/recall/
```

Missing task data is generated automatically. `python tasks.py` writes the data for all tasks explicitly.

Each run folder contains `log.tsv` (the loss curve as text), `loss.png`, `accuracy.tsv`, `model.pt`
and `training_parameters.json`.

## How the pieces fit together

```python
corpus = Corpus("data/recall")
model = TransformerLM(corpus.vocab, dim=128, n_layers=4, n_heads=4, attention="bidirectional")
Trainer(model, corpus).train("runs/recall_bidirectional", context_length=127, batch_size=32,
                             mini_batch_chunk_size=4, steps=3000, lr=1e-3)
accuracy = model.evaluate(corpus.test_sets[16])
```

**Model hyperparameters** go into the model (`dim`, `n_layers`, `n_heads`, `attention`).
**Training hyperparameters** go into `Trainer.train` (`context_length`, `batch_size`, `steps`, `lr`, ...).

One optimizer step:

```
Trainer:            sample B raw sequences of n+1 tokens (the same for every model)
                    split them into chunks of mini_batch_chunk_size sequences
  for each chunk:     loss_sum, _ = model(chunk)          <- the model decides how to process a sequence
                      (loss_sum / (B * n)).backward()     <- gradients add up across chunks
                    optimizer.step()

TransformerLM.forward(chunk):
  causal:           one row per sequence, lower-triangular mask, n predictions per row
  bidirectional:    n prefixes per sequence, packed into n//2 + 1 rows, block-diagonal mask,
                    ONE forward pass over all rows of the chunk
```

`mini_batch_chunk_size` only controls memory, so the gradient is the same for every chunk size
(`check_packing.py` tests this). The bidirectional LM turns every sequence into n//2 + 1 rows,
so it needs much smaller chunks than the causal LM.

Because all training compute goes through `forward()`, the model also works with DDP,
`accelerate` and `torch.compile` without changes.

## Looking inside

Set `SHOW_BATCH = True` in `experiment.py` to print how one short sequence is processed:
its tokens, positions and attention mask, and for the bidirectional LM, the n prediction tasks
and how they are packed into rows. You can also call `model.show_batch(sequence)` directly.

## Things worth knowing

- **Data format.** Each line is `<prompt> = <answer>`, for example `a 4 k 7 q 1 ? k = 7`. All lines are concatenated
  into one token stream with an `<eol>` token after each line, and training windows are cut out of it at random.
  This is ordinary LM pretraining, so the model learns from the data that the answer follows `=`.
- **Odd context length.** The n prefixes contain n(n+1)/2 tokens, so at least (n+1)/2 rows of n tokens are
  needed. For odd n the packing reaches exactly that (no padding). For even n it wastes half a row per sequence.
- **The loss does not go to zero.** Most tokens (random keys, bits, letters) can't be predicted.
  Watch the accuracy on the answers, not the absolute loss.
- **Compute.** Per optimizer step, the bidirectional LM processes about n/2 times as many rows as the causal LM.
- **Evaluation** uses greedy decoding without a KV cache and scores exact match. For the bidirectional LM, the
  whole current sequence is one prefix with a full attention mask, exactly as in training.

## Extending

- **New task:** write `my_task(rng, length) -> (prompt, answer)` in `tasks.py` and add it to `TASKS`
  together with its training and test lengths.
- **New architecture** (RNN, Gated DeltaNet, ...): write a class with the same interface as `TransformerLM`.
  The trainer only needs `forward(sequences) -> (loss_sum, num_targets)` and `save(path)`, and `evaluate(lines)`
  is used for the accuracy.
