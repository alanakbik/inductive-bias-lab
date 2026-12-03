"""
Compare finished runs: a table of final results, accuracy vs. test length, training loss
curves and evaluation curves during training.
Reads final_results.tsv, log.tsv and eval.tsv from every run folder.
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
    return rows[0], rows[1:]  # header, rows


def compare_runs(run_dirs, out_dir, title=""):
    os.makedirs(out_dir, exist_ok=True)
    names = [os.path.basename(os.path.normpath(d)) for d in run_dirs]
    results = {name: {r[0]: float(r[1]) for r in read_tsv(os.path.join(d, "final_results.tsv"))[1]}
               for name, d in zip(names, run_dirs)}
    metrics = list(dict.fromkeys(m for r in results.values() for m in r))  # keep order, no duplicates

    # table of final results
    width = max(len(name) for name in names) + 2
    header = "run".ljust(width) + "".join(m.rjust(11) for m in metrics)
    rows = [name.ljust(width) + "".join(f"{results[name].get(m, float('nan')):11.3f}" for m in metrics)
            for name in names]
    table = "\n".join([header] + rows)
    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        f.write(table + "\n")
    print(f"\nfinal results ({title})\n{table}")

    # accuracy vs test length (tasks only)
    acc_metrics = [m for m in metrics if m.startswith("acc_len")]
    if acc_metrics:
        lengths = [int(m.removeprefix("acc_len")) for m in acc_metrics]
        plt.figure(figsize=(6, 4))
        for name in names:
            plt.plot(lengths, [results[name].get(m) for m in acc_metrics], marker="o", label=name)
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

    # training loss curves -- comparable, because all models are trained on the same targets
    plt.figure(figsize=(6, 4))
    for name, d in zip(names, run_dirs):
        _, log = read_tsv(os.path.join(d, "log.tsv"))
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

    # evaluation during training: one panel per metric, one line per run
    histories = {}
    for name, d in zip(names, run_dirs):
        if os.path.exists(os.path.join(d, "eval.tsv")):
            header, rows = read_tsv(os.path.join(d, "eval.tsv"))
            histories[name] = {m: ([int(r[0]) for r in rows], [float(r[i]) for r in rows])
                               for i, m in enumerate(header) if i > 0}
    eval_metrics = list(dict.fromkeys(m for h in histories.values() for m in h))
    if eval_metrics:
        fig, axes = plt.subplots(1, len(eval_metrics), figsize=(4 * len(eval_metrics), 3.5), squeeze=False)
        for ax, metric in zip(axes[0], eval_metrics):
            for name, history in histories.items():
                if metric in history:
                    ax.plot(*history[metric], label=name)
            ax.set_title(metric)
            ax.set_xlabel("optimizer step")
            if metric.startswith("acc"):
                ax.set_ylim(-0.05, 1.05)
            else:
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "eval.png"))
        plt.close(fig)

    print(f"wrote {out_dir}/results.txt and plots")


if __name__ == "__main__":
    # ------------------------------------------------------------ settings
    CORPUS = "recall"
    LOSS_ON = "answers"
    RUN_DIRS = [f"runs/{CORPUS}_causal_{LOSS_ON}", f"runs/{CORPUS}_bidirectional_{LOSS_ON}"]
    OUT_DIR = f"results/{CORPUS}_{LOSS_ON}"

    compare_runs(RUN_DIRS, OUT_DIR, title=CORPUS)
