"""
Train a language model on a text file, either as a

  causal LM          every position predicts the next token, attention only looks left
                     -> a sequence of n tokens gives n predictions in ONE forward pass

  bidirectional LM   the sequence is cut after k tokens, the prefix is processed with full
                     (bidirectional) attention, and the LAST prefix token predicts token k
                     -> one prediction per prefix; to get the same n predictions we need
                        n prefixes, packed two per row = n//2 + 1 rows of forward pass

Both modes see exactly the same sequences, are trained on exactly the same target tokens,
and take the same number of optimizer steps with the same loss normalisation. The
bidirectional LM just needs gradient accumulation over many forward passes per step.

Usage
-----
    python train.py --data data/recall/train.txt --mode causal        --out_dir runs/recall_causal
    python train.py --data data/recall/train.txt --mode bidirectional --out_dir runs/recall_bidir

    # look at one sequence, its attention mask(s) and (bidirectional) packing, then exit:
    python train.py --data data/recall/train.txt --mode bidirectional --context_length 10 --show_batch

Output in out_dir:  log.tsv (loss curve as text), loss.png, model.pt
"""

import argparse
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")  # write image files, no window
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from model import Transformer, pick_dim_for_target_params

PAD = "<pad>"  # only used to fill up rows in the bidirectional packing
EOL = "<eol>"  # end of line: separates the examples in the token stream


def pack_bidirectional(seqs, pad_id):
    """
    Turn B sequences into the prediction tasks of a bidirectional LM, packed two per row.

    A sequence of n+1 tokens  x0 x1 ... xn  gives n prediction tasks:
        k=1:  [x0]                -> x1
        k=2:  [x0 x1]             -> x2
        ...
        k=n:  [x0 x1 ... x(n-1)]  -> xn
    (the causal LM gets exactly these n tasks from one forward pass over x0 ... x(n-1)).

    Prefix k has k tokens, so the prefixes k and n-k together fill exactly one row of n tokens:
        [prefix n]
        [prefix 1 | prefix n-1]
        [prefix 2 | prefix n-2]
        ...
        [prefix n/2 | padding]     (only if n is even)
    -> n//2 + 1 rows per sequence. The two prefixes in a row must not see each other, so the
    attention mask is block diagonal (built from segment_ids in the training loop).

    Returns, for all R = B * (n//2 + 1) rows:
        tokens       (R, n)  the packed prefixes, padded with pad_id
        segment_ids  (R, n)  1 = first prefix in the row, 2 = second prefix, 0 = padding
        positions    (R, n)  position inside its own prefix (restarts at 0 for each prefix)
    and, for all B * n predictions:
        pred_row, pred_col   where to read off the prediction (= last token of the prefix)
        pred_target          the token to predict
    """
    B, n = seqs.shape[0], seqs.shape[1] - 1

    # which prefix lengths share a row
    row_plan = [[n]] + [[k, n - k] for k in range(1, (n + 1) // 2)]
    if n % 2 == 0:
        row_plan.append([n // 2])

    R = B * len(row_plan)
    tokens = torch.full((R, n), pad_id, dtype=torch.long)
    segment_ids = torch.zeros((R, n), dtype=torch.long)
    positions = torch.zeros((R, n), dtype=torch.long)
    pred_row, pred_col, pred_target = [], [], []

    for i, prefix_lengths in enumerate(row_plan):
        rows = torch.arange(B) + i * B  # this row layout, for every sequence in the batch
        start = 0
        for segment, k in enumerate(prefix_lengths, start=1):
            tokens[rows, start:start + k] = seqs[:, :k]
            segment_ids[rows, start:start + k] = segment
            positions[rows, start:start + k] = torch.arange(k)
            pred_row.append(rows)
            pred_col.append(torch.full((B,), start + k - 1))  # last token of this prefix ...
            pred_target.append(seqs[:, k])                     # ... predicts the token after it
            start += k

    return tokens, segment_ids, positions, torch.cat(pred_row), torch.cat(pred_col), torch.cat(pred_target)


def mask_as_text(mask, token_strings):
    """Render a (T, T) boolean attention mask as a grid: row i = query token i, '1' = may attend."""
    width = max(len(t) for t in token_strings)
    lines = []
    for i, t in enumerate(token_strings):
        cells = " ".join("1" if m else "." for m in mask[i].tolist())
        lines.append(f"  {t:>{width}} | {cells}")
    return "\n".join(lines)


def show_batch(seqs, itos, mode, pad_id):
    """Print how ONE sequence is turned into model inputs, masks and targets."""
    seq = seqs[:1]  # first sequence of the batch, shape (1, n+1)
    n = seq.shape[1] - 1
    words = [itos[i] for i in seq[0].tolist()]
    print(f"\nsequence ({n + 1} tokens = context_length + 1):\n  {' '.join(words)}\n")

    if mode == "causal":
        print("causal LM: ONE forward pass over the first n tokens, n predictions")
        for k in range(1, n + 1):
            print(f"  position {k - 1:3d} ({words[k - 1]:>5}) predicts {words[k]}")
        attn_mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
        print("\nattention mask (row = query, column = key):")
        print(mask_as_text(attn_mask, words[:n]))
        return

    tokens, segment_ids, positions, pred_row, pred_col, pred_target = pack_bidirectional(seq, pad_id)
    print(f"bidirectional LM: n = {n} prediction tasks, one per prefix")
    for k in range(1, n + 1):
        print(f"  [{' '.join(words[:k])}] -> {words[k]}")

    print(f"\npacked into {len(tokens)} rows (= forward-pass rows) of {n} tokens:")
    for r in range(len(tokens)):
        row_words = [itos[t] for t in tokens[r].tolist()]
        targets = [itos[t] for t in pred_target[pred_row == r].tolist()]
        cols = pred_col[pred_row == r].tolist()
        print(f"  row {r}: tokens    {' '.join(row_words)}")
        print(f"         segments  {' '.join(map(str, segment_ids[r].tolist()))}")
        print(f"         positions {' '.join(map(str, positions[r].tolist()))}")
        print(f"         predict   {', '.join(f'col {c} -> {t}' for c, t in zip(cols, targets))}")

    r = 1 if len(tokens) > 1 else 0
    attn_mask = segment_ids[r][:, None] == segment_ids[r][None, :]
    print(f"\nattention mask of row {r} (block diagonal: each prefix sees all of itself, not the other):")
    print(mask_as_text(attn_mask, [itos[t] for t in tokens[r].tolist()]))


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="training text file, one example per line")
    parser.add_argument("--mode", choices=["causal", "bidirectional"], default="causal")
    parser.add_argument("--out_dir", default="runs/debug")
    # model size: either give --dim directly, or --target_params and the width is chosen for you
    parser.add_argument("--dim", type=int, default=128, help="model width")
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--target_params", type=int, default=None,
                        help="if set, overrides --dim with the width closest to this parameter count")
    # data / batch
    parser.add_argument("--context_length", type=int, default=128, help="tokens per training sequence (n)")
    parser.add_argument("--batch_size", type=int, default=32, help="sequences per optimizer step")
    parser.add_argument("--micro_batch_size", type=int, default=256,
                        help="bidirectional only: packed rows per forward pass (gradient accumulation)")
    # optimisation
    parser.add_argument("--steps", type=int, default=3000, help="number of optimizer steps")
    parser.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="final lr = min_lr_ratio * lr")
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    # misc
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--show_batch", action="store_true", help="print one example batch and exit")
    args = parser.parse_args()

    # ------------------------------------------------------------------ tokenizer + data
    # Tokens are whitespace-separated words. Every line becomes  <tokens of line> <eol>,
    # and all lines are concatenated into one long token stream, as in LM pretraining.
    with open(args.data) as f:
        lines = [line.split() for line in f if line.strip()]
    itos = [PAD, EOL] + sorted({tok for line in lines for tok in line})  # id -> token
    stoi = {tok: i for i, tok in enumerate(itos)}                         # token -> id
    stream = torch.tensor([stoi[tok] for line in lines for tok in line + [EOL]], dtype=torch.long)
    vocab_size, pad_id = len(itos), stoi[PAD]
    n = args.context_length
    print(f"data: {len(lines)} lines, {len(stream)} tokens, vocab size {vocab_size}")

    # same seed -> both modes draw exactly the same training sequences in the same order
    data_rng = torch.Generator().manual_seed(args.seed)

    def sample_sequences():
        """batch_size random windows of n+1 tokens from the stream: (B, n+1)."""
        starts = torch.randint(0, len(stream) - n - 1, (args.batch_size,), generator=data_rng)
        return torch.stack([stream[s:s + n + 1] for s in starts])

    if args.show_batch:
        show_batch(sample_sequences(), itos, args.mode, pad_id)
        raise SystemExit

    # ------------------------------------------------------------------ model + optimizer
    if args.target_params is not None:
        args.dim = pick_dim_for_target_params(args.target_params, vocab_size, args.n_layers, args.n_heads)
    torch.manual_seed(args.seed)  # same seed -> both modes start from identical weights
    model = Transformer(vocab_size, args.dim, args.n_layers, args.n_heads).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    n_embed = model.embed_tokens.weight.numel() + model.lm_head.weight.numel()
    print(f"model: dim={args.dim} layers={args.n_layers} heads={args.n_heads} | "
          f"{n_params:,} parameters ({n_params - n_embed:,} without embedding/output layer)")

    # AdamW; as usual, weight decay only on matrices (not on norm weights)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    rows_per_step = args.batch_size * (n // 2 + 1)
    print(f"each optimizer step: {args.batch_size} sequences x {n} targets = {args.batch_size * n} target tokens")
    if args.mode == "causal":
        print(f"  causal: 1 forward pass of {args.batch_size} rows")
    else:
        print(f"  bidirectional: {rows_per_step} packed rows in "
              f"{math.ceil(rows_per_step / args.micro_batch_size)} forward passes of <= {args.micro_batch_size} rows")

    os.makedirs(args.out_dir, exist_ok=True)
    log_file = open(os.path.join(args.out_dir, "log.tsv"), "w")
    log_file.write("step\ttarget_tokens_seen\tloss\tlr\tseconds\n")
    logged_steps, logged_losses, running_loss = [], [], 0.0
    t0 = time.time()

    # ------------------------------------------------------------------ training loop
    for step in range(args.steps):
        # learning rate: linear warmup, then cosine decay down to min_lr_ratio * lr
        if step < args.warmup_steps:
            lr = args.lr * (step + 1) / args.warmup_steps
        else:
            progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            min_lr = args.min_lr_ratio * args.lr
            lr = min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr

        seqs = sample_sequences()                    # (B, n+1), identical in both modes
        num_targets = seqs.shape[0] * n              # B * n target tokens, identical in both modes
        optimizer.zero_grad()

        if args.mode == "causal":
            inputs, targets = seqs[:, :-1], seqs[:, 1:]                        # (B, n) each
            positions = torch.arange(n).expand(len(inputs), n)                 # 0 1 2 ... n-1
            attn_mask = torch.tril(torch.ones(n, n, dtype=torch.bool))         # i may attend to j <= i
            attn_mask = attn_mask.expand(len(inputs), n, n)
            logits = model(inputs.to(args.device), attn_mask.to(args.device), positions.to(args.device))
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1).to(args.device),
                                   reduction="sum") / num_targets
            loss.backward()
            step_loss = loss.item()

        else:  # bidirectional
            tokens, segment_ids, positions, pred_row, pred_col, pred_target = pack_bidirectional(seqs, pad_id)
            step_loss = 0.0
            for r0 in range(0, len(tokens), args.micro_batch_size):           # gradient accumulation
                r1 = r0 + args.micro_batch_size
                seg = segment_ids[r0:r1]
                attn_mask = seg[:, :, None] == seg[:, None, :]                 # attend within own prefix
                logits = model(tokens[r0:r1].to(args.device), attn_mask.to(args.device),
                               positions[r0:r1].to(args.device))
                in_micro_batch = (pred_row >= r0) & (pred_row < r1)            # predictions in these rows
                pred_logits = logits[(pred_row[in_micro_batch] - r0).to(args.device),
                                     pred_col[in_micro_batch].to(args.device)]
                loss = F.cross_entropy(pred_logits, pred_target[in_micro_batch].to(args.device),
                                       reduction="sum") / num_targets          # same normalisation as causal
                loss.backward()                                                # gradients add up
                step_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        # ---------------------------------------------------------------- logging
        running_loss += step_loss
        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            avg_loss = running_loss / ((step % args.log_every) + 1)
            running_loss = 0.0
            seconds = time.time() - t0
            log_file.write(f"{step + 1}\t{(step + 1) * num_targets}\t{avg_loss:.5f}\t{lr:.6f}\t{seconds:.1f}\n")
            log_file.flush()
            logged_steps.append(step + 1)
            logged_losses.append(avg_loss)
            save_loss_plot(os.path.join(args.out_dir, "loss.png"), logged_steps, logged_losses,
                           f"{args.mode}  ({os.path.basename(args.data)})")
            print(f"step {step + 1:6d} | loss {avg_loss:.4f} | lr {lr:.2e} | {seconds:.0f}s")

    log_file.close()
    torch.save({"model": model.state_dict(), "itos": itos, "args": vars(args)},
               os.path.join(args.out_dir, "model.pt"))
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"saved model and logs to {args.out_dir}")
