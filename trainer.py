"""
The training routine. It works for any model whose forward() takes raw token windows and
returns (summed loss, number of targets). It knows nothing about attention types.

    trainer = Trainer(model, corpus)
    trainer.train("runs/recall_causal", context_length=127, batch_size=32, steps=3000, ...)

What every model gets, per optimizer step:
  - the same batch_size sequences of context_length + 1 tokens (same seed -> same order)
  - the same batch_size * context_length target tokens
  - the same loss normalisation: summed loss / number of targets in the whole mini-batch

mini_batch_chunk_size splits the mini-batch into chunks of sequences that are processed one
after the other, with the gradients added up (gradient accumulation). It only controls memory:
the gradient is the same for every chunk size. The bidirectional LM packs every sequence into
context_length//2 + 1 rows, so it needs much smaller chunks than the causal LM.

Output in out_dir: log.tsv (loss curve as text), loss.png, model.pt, training_parameters.json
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
        context_length=127,         # n: tokens per training sequence (odd n -> no padding in bidirectional packing)
        batch_size=32,              # sequences per optimizer step
        mini_batch_chunk_size=32,   # sequences per forward pass (memory only, see above)
        steps=3000,                 # optimizer steps
        lr=1e-3,                    # peak learning rate
        warmup_steps=200,           # linear warmup from 0 to lr
        min_lr_ratio=0.1,           # cosine decay from lr down to min_lr_ratio * lr
        weight_decay=0.1,
        grad_clip=1.0,
        log_every=50,
        seed=0,                     # data order; the same seed gives every model the same sequences
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        training_parameters = {k: v for k, v in locals().items() if k != "self"}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "training_parameters.json"), "w") as f:
            json.dump(training_parameters, f, indent=2)

        model = self.model.to(device)
        model.train()
        n = context_length
        data_rng = torch.Generator().manual_seed(seed)

        # AdamW; as usual, weight decay only on matrices (not on norm weights)
        decay = [p for p in model.parameters() if p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.dim() < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95),
        )

        print(self.corpus)
        print(model)
        print(f"each optimizer step: {batch_size} sequences x {n} targets = {batch_size * n} target tokens, "
              f"in {math.ceil(batch_size / mini_batch_chunk_size)} chunk(s) of <= {mini_batch_chunk_size} sequences")

        log_file = open(os.path.join(out_dir, "log.tsv"), "w")
        log_file.write("step\ttarget_tokens_seen\tloss\tlr\tseconds\n")
        logged_steps, logged_losses, running_loss = [], [], 0.0
        t0 = time.time()

        # ------------------------------------------------------------------ training loop
        for step in range(steps):
            # learning rate: linear warmup, then cosine decay down to min_lr_ratio * lr
            if step < warmup_steps:
                current_lr = lr * (step + 1) / warmup_steps
            else:
                progress = (step - warmup_steps) / max(1, steps - warmup_steps)
                min_lr = min_lr_ratio * lr
                current_lr = min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            seqs = self.corpus.sample_sequences(batch_size, n, data_rng).to(device)   # (B, n+1)
            num_targets = batch_size * n                                              # same for every model
            optimizer.zero_grad()

            step_loss = 0.0
            for chunk in seqs.split(mini_batch_chunk_size):      # gradient accumulation over chunks
                loss_sum, _ = model(chunk)                        # the model decides how to process a sequence
                loss = loss_sum / num_targets                     # normalise by the WHOLE mini-batch
                loss.backward()                                   # gradients add up across chunks
                step_loss += loss.item()

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            # ---------------------------------------------------------------- logging
            running_loss += step_loss
            if (step + 1) % log_every == 0 or step + 1 == steps:
                avg_loss = running_loss / ((step % log_every) + 1)
                running_loss = 0.0
                seconds = time.time() - t0
                log_file.write(f"{step + 1}\t{(step + 1) * num_targets}\t{avg_loss:.5f}\t{current_lr:.6f}\t{seconds:.1f}\n")
                log_file.flush()
                logged_steps.append(step + 1)
                logged_losses.append(avg_loss)
                save_loss_plot(os.path.join(out_dir, "loss.png"), logged_steps, logged_losses,
                               os.path.basename(os.path.normpath(out_dir)))
                print(f"step {step + 1:6d} | loss {avg_loss:.4f} | lr {current_lr:.2e} | {seconds:.0f}s")

        log_file.close()
        model.save(os.path.join(out_dir, "model.pt"))
        print(f"saved model and logs to {out_dir}")


def save_loss_plot(path, steps, losses, title):
    plt.figure(figsize=(6, 4))
    plt.plot(steps, losses)
    plt.yscale("log")
    plt.xlabel("optimizer step")
    plt.ylabel("training loss (per target token)")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
