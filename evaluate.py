"""
Evaluate trained models on the test files of a task.

For every test line  "<prompt> = <answer>"  the model gets the prompt (including "=")
and generates greedily, one token at a time, until it has produced the answer length
plus one token. The example counts as correct if it generated exactly the answer,
followed by <eol>.

Decoding works the same for both modes: run the model on the current sequence,
take the logits of the LAST position, append the argmax, repeat. The only
difference is the attention mask:
  causal         lower-triangular mask
  bidirectional  full mask -- the whole current sequence is one prefix, exactly like
                 one prefix during training
(No KV cache: the full sequence is re-processed at every step. Slower, but simple and
correct for both modes.)

Usage
-----
    python evaluate.py --data_dir data/recall --runs runs/recall_causal runs/recall_bidir \
                       --out_dir results/recall

Output in out_dir: accuracy.tsv, accuracy.png (accuracy vs test length), loss.png (loss curves)
"""

import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model import Transformer
from tasks import TASKS


@torch.no_grad()
def greedy_decode(model, prompts, mode, num_new_tokens):
    """prompts: (B, T) token ids (all prompts in the batch have the same length).
    Returns the (B, num_new_tokens) generated token ids."""
    x = prompts
    for _ in range(num_new_tokens):
        B, T = x.shape
        positions = torch.arange(T, device=x.device).expand(B, T)
        if mode == "causal":
            attn_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        else:
            attn_mask = torch.ones(T, T, dtype=torch.bool, device=x.device)
        logits = model(x, attn_mask.expand(B, T, T), positions)
        next_token = logits[:, -1].argmax(dim=-1)          # prediction of the last position
        x = torch.cat([x, next_token[:, None]], dim=1)
    return x[:, prompts.shape[1]:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="task folder with test_len*.txt files")
    parser.add_argument("--runs", nargs="+", required=True, help="one or more training output folders")
    parser.add_argument("--out_dir", default=None, help="where to write tables and plots (default: results/<task>)")
    parser.add_argument("--batch_size", type=int, default=250)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    task_name = os.path.basename(os.path.normpath(args.data_dir))
    out_dir = args.out_dir or os.path.join("results", task_name)
    os.makedirs(out_dir, exist_ok=True)

    # test files, sorted by length: test_len4.txt, test_len8.txt, ...
    test_files = glob.glob(os.path.join(args.data_dir, "test_len*.txt"))
    test_files = sorted(test_files, key=lambda p: int(re.search(r"test_len(\d+)", p).group(1)))
    test_lengths = [int(re.search(r"test_len(\d+)", p).group(1)) for p in test_files]

    results = {}  # run name -> list of accuracies, one per test length
    for run_dir in args.runs:
        checkpoint = torch.load(os.path.join(run_dir, "model.pt"), map_location=args.device)
        train_args, itos = checkpoint["args"], checkpoint["itos"]
        stoi = {tok: i for i, tok in enumerate(itos)}
        model = Transformer(len(itos), train_args["dim"], train_args["n_layers"], train_args["n_heads"])
        model.load_state_dict(checkpoint["model"])
        model.to(args.device).eval()
        mode = train_args["mode"]
        run_name = os.path.basename(os.path.normpath(run_dir))

        accuracies = []
        for path in test_files:
            # split every line at the delimiter into prompt (incl. "=") and answer
            examples = []
            with open(path) as f:
                for line in f:
                    tokens = line.split()
                    split = tokens.index("=") + 1
                    # <eol> first: in training, every example follows the <eol> of the previous line
                    prompt = ["<eol>"] + tokens[:split]
                    answer = tokens[split:] + ["<eol>"]
                    examples.append(([stoi[t] for t in prompt], [stoi[t] for t in answer]))

            # batch examples of equal prompt and answer length together
            groups = {}
            for prompt, answer in examples:
                groups.setdefault((len(prompt), len(answer)), []).append((prompt, answer))

            num_correct = 0
            for (_, answer_len), group in groups.items():
                for i in range(0, len(group), args.batch_size):
                    chunk = group[i:i + args.batch_size]
                    prompts = torch.tensor([p for p, _ in chunk], device=args.device)
                    answers = torch.tensor([a for _, a in chunk], device=args.device)
                    generated = greedy_decode(model, prompts, mode, answer_len)
                    num_correct += (generated == answers).all(dim=1).sum().item()

            accuracies.append(num_correct / len(examples))
        results[run_name] = accuracies

    # ------------------------------------------------------------------ table
    header = "run\t" + "\t".join(f"len{L}" for L in test_lengths)
    rows = [f"{name}\t" + "\t".join(f"{a:.3f}" for a in accs) for name, accs in results.items()]
    with open(os.path.join(out_dir, "accuracy.tsv"), "w") as f:
        f.write("\n".join([header] + rows) + "\n")
    width = max(len(name) for name in results) + 2
    print(f"\nexact-match accuracy on task '{task_name}'")
    print("run".ljust(width) + "".join(f"len{L}".rjust(8) for L in test_lengths))
    for name, accs in results.items():
        print(name.ljust(width) + "".join(f"{a:8.3f}" for a in accs))

    # ------------------------------------------------------------------ plots
    plt.figure(figsize=(6, 4))
    for name, accs in results.items():
        plt.plot(test_lengths, accs, marker="o", label=name)
    if task_name in TASKS:
        max_train_length = max(TASKS[task_name][1])
        plt.axvline(max_train_length, color="gray", linestyle="--", label="longest training length")
    plt.ylim(-0.05, 1.05)
    plt.xlabel("test length")
    plt.ylabel("exact-match accuracy")
    plt.title(task_name)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "accuracy.png"))
    plt.close()

    # loss curves on one plot -- comparable, because all modes are trained on the same targets
    plt.figure(figsize=(6, 4))
    for run_dir in args.runs:
        with open(os.path.join(run_dir, "log.tsv")) as f:
            rows = [line.split("\t") for line in f.read().strip().split("\n")[1:]]
        plt.plot([int(r[0]) for r in rows], [float(r[2]) for r in rows],
                 label=os.path.basename(os.path.normpath(run_dir)))
    plt.yscale("log")
    plt.xlabel("optimizer step")
    plt.ylabel("training loss (per target token)")
    plt.title(task_name)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss.png"))
    plt.close()
    print(f"\nwrote {out_dir}/accuracy.tsv, accuracy.png, loss.png")
