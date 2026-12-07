"""
Compare finished runs.

  compare_runs(run_dirs, ...)   every run individually: table of final results, accuracy vs.
                                test length, training loss curves, evaluation curves
  compare_seeds(groups, ...)    runs of the same configuration with different seeds, summarised:
                                mean and range (min-max) over seeds, and the step at which each
                                run first reaches an accuracy threshold
  compare_learning_rates(...)   the learning-rate sweep: for every model (e.g. attention type),
                                which learning rate works best -- so that each model is compared
                                at ITS best learning rate, not at one that happens to suit the other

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
        header, log = read_tsv(os.path.join(d, "log.tsv"))
        plt.plot([int(r[0]) for r in log], [float(r[header.index("loss")]) for r in log], label=name)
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
                               for i, m in enumerate(header) if m not in ("step", "forward_tokens")}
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


def load_run(run_dir):
    """One run: final results {metric: value}, training loss {step: loss}, evaluation curves
    {metric: {step: value}} and training compute at every evaluation {step: forward_tokens}."""
    final = {r[0]: float(r[1]) for r in read_tsv(os.path.join(run_dir, "final_results.tsv"))[1]}
    header, rows = read_tsv(os.path.join(run_dir, "log.tsv"))
    loss = {int(r[0]): float(r[header.index("loss")]) for r in rows}
    evals, compute = {}, {}
    if os.path.exists(os.path.join(run_dir, "eval.tsv")):
        header, rows = read_tsv(os.path.join(run_dir, "eval.tsv"))
        for i, metric in enumerate(header):
            if metric == "forward_tokens":
                compute = {int(r[0]): int(r[i]) for r in rows}
            elif metric != "step":
                evals[metric] = {int(r[0]): float(r[i]) for r in rows}
    return final, loss, evals, compute


def plot_mean_and_range(ax, curves, label):
    """curves: one {x: y} dict per seed. Plots the mean over seeds as a line and the range
    (min to max) as a shaded band, at the x values that all seeds have."""
    xs = sorted(set.intersection(*(set(c) for c in curves)))
    values = [[c[x] for c in curves] for x in xs]
    mean = [sum(v) / len(v) for v in values]
    (line,) = ax.plot(xs, mean, label=f"{label} (mean of {len(curves)})")
    ax.fill_between(xs, [min(v) for v in values], [max(v) for v in values], color=line.get_color(), alpha=0.2)


def compare_seeds(groups, out_dir, title="", threshold=0.9):
    """
    groups: {configuration name: [run_dir for every seed]}.
    Writes results_seeds.txt with
      - the final results: mean and range over seeds
      - how fast every run reaches `threshold` accuracy: in optimizer steps (how much DATA it needs;
        every model gets the same targets per step) and in forward tokens (how much COMPUTE it needs)
    and the plots loss_seeds.png, eval_seeds.png, accuracy_seeds.png (mean line + min-max band)
    and speed.png (steps and compute to threshold, one dot per seed).
    """
    os.makedirs(out_dir, exist_ok=True)
    runs = {name: [load_run(d) for d in run_dirs] for name, run_dirs in groups.items()}
    lines = []

    # final results: mean [min - max] over seeds
    metrics = list(dict.fromkeys(m for group in runs.values() for final, _, _, _ in group for m in final))
    width = max(len(name) for name in groups) + 2
    lines.append(f"final results, mean [min - max] over seeds ({title})")
    lines.append("configuration".ljust(width) + "".join(m.rjust(28) for m in metrics))
    for name, group in runs.items():
        cells = []
        for m in metrics:
            values = [final[m] for final, _, _, _ in group if m in final]
            cells.append(f"{sum(values) / len(values):.3f} [{min(values):.3f}-{max(values):.3f}]".rjust(28))
        lines.append(name.ljust(width) + "".join(cells))

    # how fast: the first evaluation at which each run reaches the threshold,
    # as (optimizer step, training forward tokens) -- or None if it never does
    acc_metrics = list(dict.fromkeys(m for group in runs.values() for _, _, ev, _ in group for m in ev if m.startswith("acc")))
    speed = {}  # (configuration, metric) -> one entry per seed
    for name, group in runs.items():
        for m in acc_metrics:
            speed[name, m] = []
            for _, _, ev, compute in group:
                reached = [step for step, value in sorted(ev.get(m, {}).items()) if value >= threshold]
                speed[name, m].append((reached[0], compute.get(reached[0])) if reached else None)
    if acc_metrics:
        lines.append(f"\nDATA: first evaluation step with accuracy >= {threshold} (one entry per seed, '-' = never)")
        lines.append("configuration".ljust(width) + "".join(m.rjust(22) for m in acc_metrics))
        for name in runs:
            cells = [" ".join(str(s[0]) if s else "-" for s in speed[name, m]).rjust(22) for m in acc_metrics]
            lines.append(name.ljust(width) + "".join(cells))
        lines.append(f"\nCOMPUTE: million training forward tokens until accuracy >= {threshold} (one entry per seed, '-' = never)")
        lines.append("configuration".ljust(width) + "".join(m.rjust(22) for m in acc_metrics))
        for name in runs:
            cells = [" ".join(f"{s[1] / 1e6:.3g}" if s and s[1] is not None else "-" for s in speed[name, m]).rjust(22)
                     for m in acc_metrics]
            lines.append(name.ljust(width) + "".join(cells))

    with open(os.path.join(out_dir, "results_seeds.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # training loss: mean + range
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, group in runs.items():
        plot_mean_and_range(ax, [loss for _, loss, _, _ in group], name)
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss (per target token)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss_seeds.png"))
    plt.close(fig)

    # evaluation during training: one panel per metric, mean + range
    eval_metrics = list(dict.fromkeys(m for group in runs.values() for _, _, ev, _ in group for m in ev))
    if eval_metrics:
        fig, axes = plt.subplots(1, len(eval_metrics), figsize=(4 * len(eval_metrics), 3.5), squeeze=False)
        for ax, metric in zip(axes[0], eval_metrics):
            for name, group in runs.items():
                curves = [ev[metric] for _, _, ev, _ in group if metric in ev]
                if curves:
                    plot_mean_and_range(ax, curves, name)
            ax.set_title(metric)
            ax.set_xlabel("optimizer step")
            if metric.startswith("acc"):
                ax.set_ylim(-0.05, 1.05)
            else:
                ax.set_yscale("log")
            ax.grid(alpha=0.3)
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "eval_seeds.png"))
        plt.close(fig)

    # final accuracy vs test length: mean + range
    final_acc = [m for m in metrics if m.startswith("acc_len")]
    if final_acc:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, group in runs.items():
            curves = [{int(m.removeprefix("acc_len")): final[m] for m in final_acc if m in final}
                      for final, _, _, _ in group]
            plot_mean_and_range(ax, curves, name)
        if title in TASKS:
            ax.axvline(max(TASKS[title][1]), color="gray", linestyle="--", label="longest training length")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("test length")
        ax.set_ylabel("exact-match accuracy")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "accuracy_seeds.png"))
        plt.close(fig)

    # how fast: steps (top row) and compute (bottom row) to threshold, one dot per seed, x = never reached
    if acc_metrics:
        names = list(runs)
        fig, axes = plt.subplots(2, len(acc_metrics), figsize=(3.5 * len(acc_metrics), 7), squeeze=False)
        for col, m in enumerate(acc_metrics):
            for row, (index, unit, ylabel) in enumerate([(0, 1, "optimizer steps (data)"),
                                                         (1, 1e6, "million forward tokens (compute)")]):
                ax = axes[row][col]
                reached = [s[index] / unit for name in names for s in speed[name, m] if s and s[index] is not None]
                never = 1.15 * max(reached) if reached else 1.0  # where "never reached" is drawn
                for x, name in enumerate(names):
                    seeds = speed[name, m]
                    for i, s in enumerate(seeds):
                        offset = (i - (len(seeds) - 1) / 2) * 0.08  # side by side, so seeds don't hide each other
                        if s and s[index] is not None:
                            ax.plot(x + offset, s[index] / unit, "o", color=f"C{x}")
                        else:
                            ax.plot(x + offset, never, "x", color=f"C{x}", markersize=9)
                ax.set_xticks(range(len(names)))
                ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
                ax.set_xlim(-0.5, len(names) - 0.5)
                if reached:
                    ax.set_ylim(0, 1.25 * max(reached))
                    ax.axhline(never, color="gray", linestyle=":", linewidth=1)
                    ax.text(len(names) - 0.5, never, " never ", ha="right", va="bottom", fontsize=7, color="gray")
                else:  # nobody reached the threshold: no scale to show
                    ax.set_yticks([])
                    ax.text(0.5, 0.5, "never reached", transform=ax.transAxes, ha="center", va="center", color="gray")
                ax.grid(alpha=0.3)
                if row == 0:
                    ax.set_title(m)
                if col == 0:
                    ax.set_ylabel(ylabel)
        fig.suptitle(f"{title}: first evaluation with accuracy >= {threshold}   (o = one seed, x = never reached)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "speed.png"))
        plt.close(fig)

    print(f"wrote {out_dir}/results_seeds.txt and the *_seeds.png / speed.png plots")


def compare_learning_rates(families, out_dir, title="", select_metric="acc_len16", threshold=0.9):
    """
    families: {model (e.g. attention type): {learning rate: [run_dir for every seed]}}.
    For every model, picks the learning rate with the best mean final `select_metric` over seeds
    (higher is better for accuracies, lower for losses and perplexities). Writes learning_rates.txt and
    learning_rates.png (final select_metric vs. learning rate: mean + range over seeds).
    Returns {model: (best learning rate, its run_dirs)}.
    """
    os.makedirs(out_dir, exist_ok=True)
    higher_is_better = not (select_metric.endswith("ppl") or select_metric.endswith("loss"))
    best = {}
    width = max(len(str(model)) for model in families) + 2
    lines = [f"learning rates: final {select_metric}, mean [min - max] over seeds ({title})",
             "model".ljust(width) + "lr".rjust(10) + select_metric.rjust(30)
             + (f"   first step with {select_metric} >= {threshold}" if higher_is_better else "")]
    curves = {}  # model -> one {learning rate: final value} dict per seed
    for model, by_lr in families.items():
        means = {}
        curves[model] = [dict() for _ in next(iter(by_lr.values()))]
        for lr, run_dirs in by_lr.items():
            runs = [load_run(d) for d in run_dirs]
            values = [final[select_metric] for final, _, _, _ in runs]
            means[lr] = sum(values) / len(values)
            for seed_curve, value in zip(curves[model], values):
                seed_curve[lr] = value
            steps = []  # first step reaching the threshold (only for accuracies)
            for _, _, ev, _ in runs:
                reached = [s for s, v in sorted(ev.get(select_metric, {}).items()) if v >= threshold]
                steps.append(str(reached[0]) if reached else "-")
            lines.append(str(model).ljust(width) + f"{lr:10g}" +
                         f"{means[lr]:.3f} [{min(values):.3f}-{max(values):.3f}]".rjust(30)
                         + ("   " + " ".join(steps) if higher_is_better else ""))
        best_lr = (max if higher_is_better else min)(means, key=means.get)
        best[model] = (best_lr, by_lr[best_lr])
        lines.append(" " * width + f"-> best learning rate for {model}: {best_lr:g}")

    with open(os.path.join(out_dir, "learning_rates.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    fig, ax = plt.subplots(figsize=(6, 4))
    for model, seed_curves in curves.items():
        plot_mean_and_range(ax, seed_curves, str(model))
    ax.set_xscale("log")
    if not higher_is_better:
        ax.set_yscale("log")
    else:
        ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("learning rate")
    ax.set_ylabel(f"final {select_metric}")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "learning_rates.png"))
    plt.close(fig)
    return best


if __name__ == "__main__":
    # ------------------------------------------------------------ settings
    CORPUS = "recall"
    LOSS_ON = "answers"
    ATTENTIONS = ["causal", "bidirectional"]
    LRS = [1e-4, 3e-4, 1e-3]
    SEEDS = [0, 1, 2]
    SELECT_METRIC = "acc_len16"           # decides the best learning rate (use "test_ppl" for text corpora)
    THRESHOLD = 0.9                       # for "first step with accuracy >= THRESHOLD"
    OUT_DIR = f"results/{CORPUS}_{LOSS_ON}"

    # run folders as in experiment.py / run_all.py: one per attention type, learning rate and seed
    families = {attention: {lr: [f"runs/{CORPUS}_{attention}_{LOSS_ON}_lr{lr:g}_seed{seed}" for seed in SEEDS]
                            for lr in LRS}
                for attention in ATTENTIONS}
    groups = {f"{attention}_lr{lr:g}": run_dirs for attention, by_lr in families.items() for lr, run_dirs in by_lr.items()}

    compare_runs([d for run_dirs in groups.values() for d in run_dirs], OUT_DIR, title=CORPUS)  # every run
    compare_seeds(groups, OUT_DIR, title=CORPUS, threshold=THRESHOLD)                          # every configuration
    best = compare_learning_rates(families, OUT_DIR, title=CORPUS, select_metric=SELECT_METRIC, threshold=THRESHOLD)
    compare_seeds({f"{attention}_lr{lr:g} (best)": run_dirs for attention, (lr, run_dirs) in best.items()},
                  os.path.join(OUT_DIR, "best_lr"), title=CORPUS, threshold=THRESHOLD)      # best vs. best
