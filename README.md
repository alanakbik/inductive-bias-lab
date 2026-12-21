# Inductive biases of sequence models: a small, readable lab

Train small language models on synthetic tasks (or on real text such as WikiText) and compare how
different architectures learn. Currently there are two attention types for the same Llama-style transformer:

| attention | how the model sees a sequence |
|---|---|
| `causal` | each token sees only the tokens to its left, and ONE forward pass predicts every position |
| `bidirectional` | one prefix per prediction: every token sees its whole prefix, and the last prefix token predicts the next token. Prefixes are packed up to two per row. |

**The comparison is controlled.** All models are trained on the same windows, in the same order,
with the same target tokens. They take the same number of optimizer steps with the same loss
normalisation, and models of the same size start from identical weights.

## Four settings worth understanding

| setting | where | options |
|---|---|---|
| `ATTENTION` | model | `"causal"` / `"bidirectional"` |
| `LOSS_ON` | training | `"all"`: **language modelling**, where every token is a target.<br>`"answers"`: **prefix completion**, where only the tokens after `=` are targets and the prompt is input but never predicted |
| `ATTEND_ACROSS_LINES` | model | `True`: tokens attend to all earlier documents in the window (plain LM over a token stream).<br>`False`: **document masking**, where tokens attend only within their own document and positions restart at every document. A document is a line, unless `DOCUMENT_SEPARATOR = "\n\n"` (below) |
| `POSITION_ENCODING` | model | `"rope"`: rotary embeddings, as in Llama.<br>`"alibi"`: no embedding; every head subtracts a fixed `slope * distance` from its attention scores |

On the synthetic tasks, `LOSS_ON = "answers"` and `ATTEND_ACROSS_LINES = False` are the settings that make the
tasks learnable (see "Things worth knowing"). On WikiText, `LOSS_ON = "all"` is the only sensible choice.

## Files

| file | contains |
|---|---|
| `tasks.py` | task generators (`TASKS`) and `write_task_data`; writes `train.txt`, `valid.txt` and `test_len*.txt` as plain text files |
| `corpus.py` | `Corpus`: training stream, answer flags, test sets, valid/test text and vocabulary |
| `model.py` | `Transformer` (the Llama network) and `TransformerLM` (attention type, document masking, packing, loss, generation, evaluation, save/load) |
| `trainer.py` | `Trainer`: the training loop (AdamW, warmup and cosine decay with PyTorch's `LinearLR` / `CosineAnnealingLR`, gradient accumulation, evaluation during training, logging) |
| `experiment.py` | **one run**: settings at the top, then training and final evaluation |
| `run_all.py` | all tasks × attention types × learning rates × seeds, followed by a comparison per task |
| `compare.py` | `compare_runs`: every run individually; `compare_seeds`: mean and range over seeds, and the step at which each run reaches an accuracy threshold; `compare_learning_rates`: the best learning rate per attention type |
| `prepare_wikitext.py` | downloads WikiText-2/103 into `data/wikitext2/` (needs `pip install datasets`) |
| `check_packing.py` | sanity checks: packing reproduces the causal LM (with and without document masking), and the chunk size doesn't change gradients |
| `check_against_hf.py` | optional: our network and HF `LlamaForCausalLM` give identical logits |

Requirements: `pip install -r requirements.txt` (`torch`, `matplotlib`).

## Quick start

All scripts are configured by variables at the top of the file. There are no command-line arguments.

```bash
python experiment.py      # CORPUS = "recall", ATTENTION = "causal", LOSS_ON = "answers", SEED = 0, ...
                          # then ATTENTION = "bidirectional", and the same again with SEED = 1, 2
python compare.py         # tables + plots in results/recall_answers/
```

Run folders are named `runs/<corpus>_<attention>_<loss_on>_lr<lr>_seed<seed>`. `compare.py` writes three kinds of output:
- **every run individually:** `results.txt`, `accuracy.png`, `loss.png`, `eval.png`
- **summarised over seeds:** `results_seeds.txt` (mean [min–max] of the final results, plus how fast each run reaches
  the accuracy threshold, see below) and `accuracy_seeds.png`, `loss_seeds.png`, `eval_seeds.png`
  (mean as a line, range over seeds as a shaded band)
- **how fast:** `speed.png`, steps and compute until each seed first reaches the accuracy threshold (one dot per seed,
  `x` = never reached)
- **the learning-rate sweep:** `learning_rates.txt` / `learning_rates.png` (final accuracy vs. learning rate, best learning
  rate per attention type), and in `best_lr/` the comparison of every attention type at **its own** best learning rate

Missing task data is generated automatically. For WikiText:

```bash
python prepare_wikitext.py   # writes data/wikitext2/{train,valid,test}.txt: one paragraph per line, a blank line between articles
```

and in `experiment.py` or `run_all.py`:

```python
CORPUS = "wikitext2"                 # run_all.py: CORPORA = ["wikitext2"]
DOCUMENT_SEPARATOR = "\n\n"           # a blank line separates documents: every article is one document
LOSS_ON = "all"                      # language modelling
WINDOW_START = "any"                 # articles are much longer than a window: start windows anywhere
ATTEND_ACROSS_LINES = False          # document masking: a token only sees its own article
EVAL_CONTEXT_LENGTHS = [255, 511]    # also measure perplexity with windows longer than in training
SELECT_METRIC = "valid_ppl"          # run_all.py: pick the learning rate by validation perplexity
TARGET_PARAMS = 10_000_000           # counts the embeddings: with ~33k words, most parameters are embeddings
```

**Documents and their boundaries.** All documents of a file become one token stream with an `<eol>` token between
two documents, like GPT-2's `<|endoftext|>`: the model learns where a document ends, and document masking uses it to keep
documents apart. With `DOCUMENT_SEPARATOR = "\n"` (the default, used by the tasks) every line is a document. With
`"\n\n"` documents are separated by a blank line, and a line break inside a document becomes the token `<nl>`, so the
model sees (and can generate) paragraph breaks:

```
<eol> = Robert Boulter = <nl> Robert Boulter is an English film , television and theatre actor . <nl> ... <eol> = Du Fu = <nl> ...
```

The WikiText files can also be read with `"\n"`: then every paragraph is a document.

`final_results.tsv` then has `valid_ppl` / `test_ppl` (at `CONTEXT_LENGTH`) and `valid_ppl_ctx255`, `test_ppl_ctx511`, ...
**Does perplexity get worse with longer windows?** Longer windows give most tokens more context, so a model that copes
with the new positions gets *better* perplexity; a model that is thrown off by distances it never saw gets worse.
Compare causal vs. bidirectional and `"rope"` vs. `"alibi"` (Press et al., 2022, did this experiment on WikiText-103).
**Compute:** with `LOSS_ON = "all"`, the bidirectional model turns every window into about `CONTEXT_LENGTH / 2` packed
rows, i.e. ~64x the forward tokens of the causal model at 127. Compare the two on the `forward_tokens` axis, and lower
`CHUNK_SIZE` for bidirectional (e.g. to 2-4) if the GPU runs out of memory.

Each run folder contains `log.tsv` and `loss.png` (training loss), `eval.tsv` and `eval.png` (evaluation during training:
task accuracy and/or validation perplexity), `final_results.tsv`, `model.pt` and `training_parameters.json`.

## Running the full sweep in parallel

The models are small, so a single run leaves a large GPU mostly idle. `run_all.py` can therefore be split over
several processes: with `NUM_SHARDS = 8` at the top of the file, process `SHARD=i` trains every 8th run, starting at
run `i`. Several processes can share one GPU:

```bash
python tasks.py                                      # create the data once, before starting
for i in 0 1 2 3 4 5 6 7; do                         # 8 processes, 4 per GPU
  OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=$((i % 2)) SHARD=$i python run_all.py &
done
wait
python run_all.py                                    # without SHARD: skips finished runs, writes the comparison
```

- `CUDA_VISIBLE_DEVICES` decides which GPU a process sees (it then appears as `cuda:0` inside the process).
  Add `CUDA_DEVICE_ORDER=PCI_BUS_ID` to use the same numbering as `nvidia-smi`.
- Each process also needs a CPU core. Increase the number of processes as long as GPU utilisation in `nvidia-smi` keeps rising.
- Finished runs (with a `final_results.tsv`) are skipped, so an interrupted sweep can simply be restarted.
- `CHUNK_SIZE` only affects memory, not the results. On large GPUs, the whole batch fits into one forward pass;
  lower it for the bidirectional model if memory runs out.

## Faster training (optional)

By default, everything is written for readability: plain PyTorch in float32 and attention written out step by step.
For long sweeps on GPUs, three settings in `experiment.py` / `run_all.py` make training faster **without changing what
is computed**:

| setting | what it does |
|---|---|
| `FUSED_ATTENTION = True` | PyTorch's fused attention kernel instead of the written-out attention (same results, checked in `check_packing.py`) |
| `COMPILE = True` | `torch.compile` of the network (the first steps are slow while it compiles) |
| `DTYPE = "bfloat16"` | mixed precision on the GPU (slightly different rounding than float32) |

For tiny models, the GPU mostly waits for Python. That is why these options, and fewer runs per GPU, matter more than
the model size. The training loop also avoids reading values from the GPU in every step.

## How the pieces fit together

```python
corpus = Corpus("data/recall")
model = TransformerLM(corpus.vocab, dim=128, n_layers=4, n_heads=4,
                      attention="bidirectional", attend_across_lines=False)
Trainer(model, corpus).train("runs/recall_bidirectional", loss_on="answers", context_length=127,
                             batch_size=32, mini_batch_chunk_size=4, steps=20000, lr=3e-4)
accuracy = model.evaluate_accuracy(corpus.test_sets[16])
perplexity = model.evaluate_perplexity(corpus.test_lines)        # for text corpora
```

**Model hyperparameters** go into the model (`dim`, `n_layers`, `n_heads`, `attention`, `attend_across_lines`,
`position_encoding`).
**Training hyperparameters** go into `Trainer.train` (`loss_on`, `context_length`, `batch_size`, `steps`, `lr`, ...).

One optimizer step:

```
Trainer:            sample B windows of n+1 tokens from the training stream (the same for every model);
                    each window starts at the beginning of a line
                    target_mask = all positions (loss_on="all") or the answer positions (loss_on="answers")
                    split the windows into chunks of mini_batch_chunk_size
  for each chunk:     loss_sum, _ = model(chunk, chunk_target_mask)    <- the model decides how to process a window
                      (loss_sum / number of targets in the whole mini-batch).backward()
                    optimizer.step()

TransformerLM.forward(chunk, target_mask):
  causal:           one row per window, lower-triangular mask, each target read off at its position
  bidirectional:    one prefix per target, packed up to two per row, block-diagonal mask,
                    ONE forward pass over all rows of the chunk
  document masking: additionally restricts attention to the current line and restarts positions per line
                    (for the bidirectional LM, a prefix then starts at the beginning of its line)
```

`mini_batch_chunk_size` only controls memory, so the gradient is the same for every chunk size
(`check_packing.py` tests this). The bidirectional LM needs much smaller chunks than the causal LM.

Because all training compute goes through `forward()`, the model also works with DDP, `accelerate` and
`torch.compile` without changes.

## Looking inside

Set `SHOW_BATCH = True` in `experiment.py` to print how one short window is processed with the current settings:
which predictions are targets, the attention mask, and for the bidirectional LM, the prefixes and how they are
packed into rows (tokens, segments, positions, prediction columns). You can also call
`model.show_batch(tokens, target_mask)` directly.

## Things worth knowing

- **Data format.** Each line is `<prompt> = <answer>`, for example `a 4 k 7 q 1 ? k = 7`. All lines are concatenated
  into one token stream with an `<eol>` token in front of every line, and training windows of n+1 tokens start at
  random line beginnings. A text corpus works the same way, with one paragraph per line.
- **Language modelling vs. prefix completion on the tasks.** With `LOSS_ON = "all"`, most targets are random keys,
  bits or letters that can't be predicted, so the useful signal from the answers is tiny. With `"answers"`, every
  gradient is about the task.
- **Document masking matters a lot for the tasks.** A window holds several examples, and in associative recall the
  same keys appear in neighbouring examples with different values. With `ATTEND_ACROSS_LINES = True`, a small causal
  model stayed at the "pick any value from this line" level for 12,000 steps. With document masking it solved the
  task after about 3,000 steps. Large LMs face the same issue: Llama 3 masks attention between documents packed into
  one sequence.
- **Shortcuts make plateaus comfortable.** On the plateau, recall models answer with the most frequent value of the
  line instead of looking up the key. With 10 possible values (`recall`) that shortcut is right surprisingly often
  (39% / 30% / 24% / 21% at 4 / 8 / 16 / 24 pairs), which is exactly where stuck models sit. `recall100` draws values
  from 100 numbers, so the shortcut is worth much less (26% / 16% / 11% / 9%).
- **The order within a pair matters for causal models.** In `recall` (`a 4 k 7 ? k =`) a causal model cannot store
  a value in its key token, because the value comes later; it has to build the two-step induction circuit. `recall_vk`
  puts each value before its key (`4 a 7 k ? k =`), so the key token can store the value and the query only has to find
  the identical key. With the same seed, `recall_vk` contains exactly the same examples as `recall`, only reordered.
- **Bidirectional models can find the question by position, and `recall_filler` takes that away.** In `recall`, the
  query key is always the last letter of the prompt. A small bidirectional model can exploit this: every value token
  pulls in "the letter farthest to my right" in the first layer and checks locally whether it is the one asked for.
  That needs no induction circuit, which is why it learns fast, but "farthest to my right" is a rule about distance,
  and it breaks on lines longer than in training (the 24-pair test). `recall_filler` adds 1 to 4 random letters after
  the query (`a 4 k 7 ? k x b =`), so the last letter is never the query. Both models now have to find the query by
  content (the letter right after `?`), which takes one layer more: compare `N_LAYERS = 2` with `N_LAYERS = 4`.
- **Recall is learned through a plateau and a sudden jump.** Watch `eval.png`: accuracy sits at a guessing level for
  a while and then jumps. A learning rate of 1e-3 was too high for this, and 3e-4 works.
- **When the jump happens varies a lot between seeds.** Before reading anything into "model A learns faster than
  model B", run several seeds (`SEEDS` in `run_all.py`) and look at `results_seeds.txt` and `eval_seeds.png`. The same
  seed gives both attention types identical starting weights and identical data, but the same start can still be
  lucky for one architecture and unlucky for the other.
- **Compare architectures at their own best learning rate.** The same number of parameters doesn't mean the same optimal
  hyperparameters: causal and bidirectional attention produce different gradient statistics, even on identical data and
  targets. A single fixed learning rate can favour one of them by accident. `run_all.py` therefore sweeps `LRS`, and
  `best_lr/` compares best against best.
- **Position encodings and longer test lines.** The test sets go up to 24 pairs, longer than any training line, so
  the model meets distances it never saw in training. With RoPE, the attention scores at those distances are
  whatever the learned weights happen to produce, and attention can drift to far-away tokens. ALiBi
  ([Press et al., 2022](https://arxiv.org/abs/2108.12409)) learns nothing about positions: head h subtracts
  `slope_h * |i - j|` from its scores, with slopes 1/4, 1/16, 1/64, 1/256 for 4 heads, so a farther token is always
  penalised more, also beyond the training lengths. Run folders with ALiBi get an `_alibi` suffix
  (`runs/recall_bidirectional_alibi_answers_...`); RoPE runs keep their names.
- **ALiBi is symmetric, which matters for bidirectional attention.** The penalty depends on |i - j| only, so it
  doesn't say whether a token is to the left or to the right. A causal model gets the direction from its mask anyway
  (it only sees tokens to the left). A bidirectional model with ALiBi has to work out direction itself, for example
  from its distance to the `<eol>` at the start of the line. That's possible, but harder than with RoPE, which
  encodes the sign of the distance.
- **The loss does not go to zero with `LOSS_ON = "all"`.** Watch the accuracy on the answers, not the absolute loss.
- **Memorisation: training loss near zero, test accuracy at chance.** A run sees millions of examples. With a small
  training set, every example is repeated many times, and a model can memorise the answers instead of learning the task.
  `eval.png` therefore shows `train_loss` (on lines from `train.txt`) next to `valid_loss` (on new examples from
  `valid.txt`), computed in exactly the same way. If `train_loss` drops towards zero while `valid_loss` stays high or
  rises, the model memorises. This is why `tasks.py` writes 1,000,000 training lines per task: each example is then
  seen only a few times.
- **Packing.** With `LOSS_ON = "all"` and without document masking, the prefixes have lengths 1 … n and pack into
  exactly n//2 + 1 rows, with no padding for odd n. With answers-only targets or document masking, the prefixes
  are fewer and shorter, and the packing pairs a long prefix with a short one whenever both fit.
- **Compute.** The bidirectional LM processes one prefix per target. For language modelling that's about n/2 times
  as many rows as the causal LM.
- **"How fast" has two meanings.** *Data*: how many optimizer steps until the accuracy threshold is reached. Every
  model gets the same targets per step, so this is the number of training examples needed, which is the core
  question for inductive biases. *Compute*: how many token positions the network processed in training forward
  passes until then (`forward_tokens` in `log.tsv` and `eval.tsv`, proportional to FLOPs and independent of the
  hardware). The bidirectional model can need fewer steps and still more compute. `results_seeds.txt` and
  `speed.png` show both. The resolution is `EVAL_EVERY` steps (250 in `run_all.py`).
- **Evaluation.** Task accuracy uses greedy decoding without a KV cache and scores exact match. Perplexity cuts the
  held-out text into consecutive windows and runs them through `forward()`, exactly as in training, so it works for
  both attention types.

## Extending

- **New task:** write `my_task(rng, length) -> (prompt, answer)` in `tasks.py` and add it to `TASKS`
  together with its training and test lengths.
- **New corpus:** a folder with `train.txt` and optionally `valid.txt` / `test.txt` (perplexity) and
  `test_len*.txt` (task accuracy), with one line per example or paragraph.
- **New architecture** (RNN, Gated DeltaNet, ...): write a class with the same interface as `TransformerLM`.
  The trainer needs `forward(sequences, target_mask) -> (loss_sum, num_targets)` and `save(path)`, and evaluation
  uses `evaluate_accuracy(lines)` and `evaluate_perplexity(lines)`.
