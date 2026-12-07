"""
The training routine. It works for any model whose forward(sequences, target_mask) returns
(summed loss, number of targets). It knows nothing about attention types.

    trainer = Trainer(model, corpus)
    trainer.train("runs/recall_causal", loss_on="answers", context_length=127, batch_size=32, ...)

loss_on decides what the model is trained on:
    "all"       language modelling: every token of the window is a target
    "answers"   prefix completion: only the tokens after "=" (the answer and its <eol>) are targets;
                the prompt is part of the input but never predicted

What every model gets, per optimizer step:
  - the same batch_size windows of context_length + 1 tokens (same seed -> same order)
  - the same targets (same loss_on)
  - the same loss normalisation: summed loss / number of targets in the whole mini-batch

Speed options (off by default; they change nothing about WHAT is computed, only how fast):
  compile=True         torch.compile the network (the first steps are slow while it compiles)
  dtype="bfloat16"     mixed precision on the GPU (slightly different rounding than float32)
  fused attention      a model setting: TransformerLM(..., fused_attention=True)
The batches stay on the CPU and the training loss is only read from the GPU when it is logged,
so the CPU does not have to wait for the GPU in every step.

mini_batch_chunk_size splits the mini-batch into chunks of windows that are processed one after
the other, with the gradients added up (gradient accumulation). It only controls memory: the
gradient is the same for every chunk size. The bidirectional LM turns every target into its own
prefix (packed up to two per row), so it needs much smaller chunks than the causal LM.

Every eval_every steps the model is evaluated on whatever the corpus has:
  - exact-match accuracy on every task test set (test_len*.txt)
  - train_loss and valid_loss: the loss (with the same loss_on as in training) on lines from
    train.txt and on the held-out lines of valid.txt, computed in exactly the same way.
    If train_loss goes towards zero while valid_loss stays high, the model MEMORISES the
    training examples instead of learning the task.
  - valid_ppl = exp(valid_loss), the usual number for language modelling (loss_on="all" only)

Training compute is logged as forward_tokens: the token positions the network processed in
training forward passes (see TransformerLM.forward_tokens). Steps measure how much DATA a model
needs (every model gets the same targets per step); forward_tokens measure how much COMPUTE it needs.

Output in out_dir: log.tsv + loss.png (training loss), eval.tsv + eval.png (evaluation during
training), model.pt, training_parameters.json
"""

import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")  # write image files, no window
import matplotlib.pyplot as plt
import torch


class Trainer:
    def __init__(self, model, corpus):
        self.model = model
        self.corpus = corpus

    def train(
        self,
        out_dir,
        loss_on="all",              # "all" (language modelling) or "answers" (prefix completion)
        context_length=127,         # n: tokens per training window (odd n -> no padding when packing all targets)
        window_start="line",        # "line": windows start at a line (tasks); "any": at any token (running text)
        batch_size=32,              # windows per optimizer step
        mini_batch_chunk_size=32,   # windows per forward pass (memory only, see above)
        steps=20000,                # optimizer steps
        lr=3e-4,                    # peak learning rate
        warmup_steps=500,           # linear warmup from 0 to lr
        min_lr_ratio=0.1,           # cosine decay from lr down to min_lr_ratio * lr
        weight_decay=0.1,
        grad_clip=1.0,
        log_every=100,              # write the training loss every log_every steps
        eval_every=1000,            # evaluate every eval_every steps (0 = only at the end)
        eval_examples=200,          # test lines per task test set used during training
        seed=0,                     # data order; the same seed gives every model the same windows
        device="cuda" if torch.cuda.is_available() else "cpu",
        compile=False,              # speed only: compile the network with torch.compile (slow first steps)
        dtype="float32",            # "bfloat16" = mixed precision (faster on GPUs, slightly different rounding)
    ):
        assert loss_on in ("all", "answers"), loss_on
        assert window_start in ("line", "any"), window_start
        assert dtype in ("float32", "bfloat16"), dtype
        assert warmup_steps >= 1, "warmup_steps must be at least 1"
        training_parameters = {k: v for k, v in locals().items() if k != "self"}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "training_parameters.json"), "w") as f:
            json.dump(training_parameters, f, indent=2)

        model = self.model.to(device)
        model.train()
        if compile:
            model.network.compile()  # compiles the network in place; parameters and saved files stay the same
        n = context_length
        data_rng = torch.Generator().manual_seed(seed)

        # AdamW; as usual, weight decay only on matrices (not on norm weights)
        decay = [p for p in model.parameters() if p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.dim() < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95),
        )

        # learning rate schedule: linear warmup from lr / warmup_steps up to lr,
        # then cosine decay from lr down to min_lr_ratio * lr at the last step
        warmup_schedule = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1 / warmup_steps, end_factor=1.0, total_iters=warmup_steps - 1)
        cosine_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, steps - warmup_steps), eta_min=min_lr_ratio * lr)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup_schedule, cosine_schedule],
                                                          milestones=[warmup_steps])

        print(self.corpus)
        print(model)
        print(f"loss on: {loss_on} | each optimizer step: {batch_size} windows of {n} predictions, "
              f"in {math.ceil(batch_size / mini_batch_chunk_size)} chunk(s) of <= {mini_batch_chunk_size} windows")

        log_file = open(os.path.join(out_dir, "log.tsv"), "w")
        log_file.write("step\ttargets_seen\tforward_tokens\tloss\tlr\tseconds\n")
        loss_history, eval_history = [], []   # (step, loss) and (step, forward_tokens, {metric: value})
        running_loss, running_steps, targets_seen = torch.zeros((), device=device), 0, 0
        forward_tokens = 0                    # training compute so far (see TransformerLM.forward_tokens)
        t0 = time.time()

        # ------------------------------------------------------------------ training loop
        for step in range(steps):
            current_lr = scheduler.get_last_lr()[0]  # the learning rate used in this step

            # the same windows and targets for every model (on the CPU; the model moves them to its device)
            seqs, answer_flags = self.corpus.sample_sequences(batch_size, n, data_rng,  # (B, n+1) each
                                                              start_anywhere=window_start == "any")
            if loss_on == "all":
                target_mask = torch.ones(batch_size, n, dtype=torch.bool)           # predict every token
            else:
                target_mask = answer_flags[:, 1:]                                   # predict only answers
            num_targets = int(target_mask.sum())
            optimizer.zero_grad()

            step_loss = torch.zeros((), device=device)   # stays on the GPU: reading it every step would make
            tokens_before = model.forward_tokens         # the CPU wait for the GPU (read at logging time)
            for chunk, chunk_mask in zip(seqs.split(mini_batch_chunk_size), target_mask.split(mini_batch_chunk_size)):
                if not chunk_mask.any():
                    continue                                    # nothing to learn in this chunk
                with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=dtype == "bfloat16"):
                    loss_sum, _ = model(chunk, chunk_mask)      # the model decides how to process a window
                loss = loss_sum / num_targets                   # normalise by the WHOLE mini-batch
                loss.backward()                                 # gradients add up across chunks
                step_loss += loss.detach()

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            forward_tokens += model.forward_tokens - tokens_before   # compute of this training step only
            scheduler.step()                          # move the learning rate on to the next step

            # ---------------------------------------------------------------- logging
            running_loss += step_loss
            running_steps += 1
            targets_seen += num_targets
            if (step + 1) % log_every == 0 or step + 1 == steps:
                avg_loss = running_loss.item() / running_steps
                running_loss, running_steps = torch.zeros((), device=device), 0
                seconds = time.time() - t0
                log_file.write(f"{step + 1}\t{targets_seen}\t{forward_tokens}\t{avg_loss:.5f}\t{current_lr:.6f}\t{seconds:.1f}\n")
                log_file.flush()
                loss_history.append((step + 1, avg_loss))
                save_loss_plot(os.path.join(out_dir, "loss.png"), loss_history, os.path.basename(os.path.normpath(out_dir)))
                print(f"step {step + 1:6d} | loss {avg_loss:.4f} | lr {current_lr:.2e} | {seconds:.0f}s")

            # ---------------------------------------------------------------- evaluation
            if (eval_every and (step + 1) % eval_every == 0) or step + 1 == steps:
                metrics = {}
                for length, lines in self.corpus.test_sets.items():
                    metrics[f"acc_len{length}"] = model.evaluate_accuracy(lines[:eval_examples])
                if self.corpus.valid_lines:
                    num_lines = len(self.corpus.valid_lines)  # the same number of training lines as valid lines
                    metrics["train_loss"] = model.evaluate_loss(self.corpus.train_lines[:num_lines], n, loss_on)
                    metrics["valid_loss"] = model.evaluate_loss(self.corpus.valid_lines, n, loss_on)
                    if loss_on == "all":
                        metrics["valid_ppl"] = math.exp(metrics["valid_loss"])
                if metrics:
                    eval_history.append((step + 1, forward_tokens, metrics))
                    save_eval(out_dir, eval_history)
                    print(f"  eval at step {step + 1}: " + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items()))

        log_file.close()
        model.save(os.path.join(out_dir, "model.pt"))
        print(f"saved model and logs to {out_dir}")


def save_loss_plot(path, loss_history, title):
    plt.figure(figsize=(6, 4))
    plt.plot([s for s, _ in loss_history], [l for _, l in loss_history])
    plt.yscale("log")
    plt.xlabel("optimizer step")
    plt.ylabel("training loss (per target token)")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def save_eval(out_dir, eval_history):
    """Write all evaluations so far to eval.tsv and plot them in eval.png
    (accuracies, losses and perplexities in separate panels)."""
    names = list(eval_history[0][2])
    with open(os.path.join(out_dir, "eval.tsv"), "w") as f:
        f.write("step\tforward_tokens\t" + "\t".join(names) + "\n")
        for step, tokens, metrics in eval_history:
            f.write(f"{step}\t{tokens}\t" + "\t".join(f"{metrics[k]:.4f}" for k in names) + "\n")

    panels = [[k for k in names if k.startswith("acc")], [k for k in names if k.endswith("loss")],
              [k for k in names if k.endswith("ppl")]]
    panels = [p for p in panels if p]
    ylabels = {"acc": "exact-match accuracy", "loss": "loss (per target token)", "ppl": "perplexity"}
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), squeeze=False)
    for ax, panel in zip(axes[0], panels):
        for name in panel:
            ax.plot([s for s, _, _ in eval_history], [m[name] for _, _, m in eval_history], marker="o", label=name)
        ax.set_xlabel("optimizer step")
        ax.set_ylabel(next(label for key, label in ylabels.items() if key in panel[0]))
        if panel[0].startswith("acc"):
            ax.set_ylim(-0.05, 1.05)
        else:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(os.path.basename(os.path.normpath(out_dir)))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "eval.png"))
    plt.close(fig)
