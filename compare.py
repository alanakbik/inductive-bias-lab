"""
Compare finished runs: one accuracy table and two plots (accuracy vs. test length, loss curves).
Reads accuracy.tsv and log.tsv from every run folder.
Set the variables below and run:  python compare.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tasks import TASKS


def read_tsv(path):
    with open(path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    return rows[1:]  # without header


def compare_runs(run_dirs, out_dir, title=""):
    os.makedirs(out_dir, exist_ok=True)
    names = [os.path.basename(os.path.normpath(d)) for d in run_dirs]
    accuracies = {name: {int(r[0]): float(r[1]) for r in read_tsv(os.path.join(d, "accuracy.tsv"))}
                  for name, d in zip(names, run_dirs)}
    lengths = sorted({L for accs in accuracies.values() for L in accs})

    # table
    width = max(len(name) for name in names) + 2
    header = "run".ljust(width) + "".join(f"len{L}".rjust(8) for L in lengths)
    rows = [name.ljust(width) + "".join(f"{accuracies[name].get(L, float('nan')):8.3f}" for L in lengths)
            for name in names]
    table = "\n".join([header] + rows)
    with open(os.path.join(out_dir, "accuracy.txt"), "w") as f:
        f.write(table + "\n")
    print(f"\nexact-match accuracy ({title})\n{table}")

    # accuracy vs test length
    plt.figure(figsize=(6, 4))
    for name in names:
        plt.plot(lengths, [accuracies[name].get(L) for L in lengths], marker="o", label=name)
    if title in TASKS:
        plt.axvline(max(TASKS[title][1]), color="gray", linestyle="--", label="longest training length")
    plt.ylim(-0.05, 1.05)
    plt.xlabel("test length")
    plt.ylabel("exact-match accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "accuracy.png"))
    plt.close()

    # loss curves on one plot -- comparable, because all models are trained on the same targets
    plt.figure(figsize=(6, 4))
    for name, d in zip(names, run_dirs):
        log = read_tsv(os.path.join(d, "log.tsv"))
        plt.plot([int(r[0]) for r in log], [float(r[2]) for r in log], label=name)
    plt.yscale("log")
    plt.xlabel("optimizer step")
    plt.ylabel("training loss (per target token)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss.png"))
    plt.close()
    print(f"wrote {out_dir}/accuracy.txt, accuracy.png, loss.png")


if __name__ == "__main__":
    # ------------------------------------------------------------ settings
    TASK = "recall"
    RUN_DIRS = [f"runs/{TASK}_causal", f"runs/{TASK}_bidirectional"]
    OUT_DIR = f"results/{TASK}"

    compare_runs(RUN_DIRS, OUT_DIR, title=TASK)
