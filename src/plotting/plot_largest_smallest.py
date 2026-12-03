"""
Smallest vs largest magnitude pruning: one bar plot per CSV of Largest_Smallest_Comparison.

Each CSV (<dataset>_<algorithm>_<strategy>_<sparsity>.csv) gives, per fine-tuning epoch (FT_epoch),
the test accuracy and attack AUC of the run pruning the smallest weights (NNI default) and of the
run pruning the largest ones. Each plot has two panels sharing the FT_epoch axis:
  - top    : test accuracy (0 to 1)
  - bottom : attack AUC, from 0.5 (random guess); same AUC range on every plot so they compare
The dashed line is the final round of the no_pruning run the pruning starts from (read from
<outputs>/dataset=<DS>/scenario=ML/method=no_pruning/exp_seed=<seed>/results.json).
For agp / lottery_ticket, vertical lines mark where each new pruning step starts, labelled with the
sparsity the model is fine-tuned at during that step. It is read from the run's NNI log
(<run>/nni_pruning/<timestamp>/.tasks, state.current2origin_sparsity): the mean over the pruned
layers (output layer excluded) of each layer's sparsity relative to the original model. NNI tasks at
sparsity 0 are the dense model, so the k-th pruned task gives the sparsity of `iteration` k (AGP:
pruned then fine-tuned; lottery ticket: its masks are trained in the next round / final ticket).
If a CSV holds several seeds, the plot shows the smallest seed.

Plots are written to <csv_dir>/plots/<csv name>.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE, INK, INK_2, GRID, REF = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
COLORS = {"smallest": "#2a78d6", "largest": "#eb6834"}
LABELS = {"smallest": "Smallest pruned (NNI default)", "largest": "Largest pruned"}
BAR_WIDTH, BAR_GAP = 0.38, 0.03     # two bars per epoch, separated by a thin gap


def baseline(outputs: Path, dataset: str, seed: int):
    """Final-round accuracy and attack AUC of the no_pruning run."""
    path = outputs / f"dataset={dataset}/scenario=ML/method=no_pruning/exp_seed={seed}/results.json"
    perf = json.load(open(path))["perf_global"]
    last = perf[max(perf, key=int)]
    return last["accuracy"], last["attack_auc"]


def step_sparsities(outputs: Path, dataset: str, sparsity, strategy: str, algorithm: str, seed: int) -> dict:
    """{iteration: sparsity} of the smallest-pruning run, read from its NNI .tasks file ({} if not found)."""
    run = (outputs / f"dataset={dataset}/scenario=ML/sparsity={sparsity}"
           / f"method={strategy}_{algorithm}_no_defense/exp_seed={seed}")
    tasks_files = sorted(run.glob("nni_pruning/*/.tasks"))      # timestamped folders: keep the latest run
    if not tasks_files:
        print(f"  no NNI .tasks file in {run}: step sparsity not shown")
        return {}
    tasks = json.load(open(tasks_files[-1]))
    means = []
    for task_id in sorted(tasks, key=int):
        layers = tasks[task_id].get("state", {}).get("current2origin_sparsity") or []
        mean = sum(layer["total_sparsity"] for layer in layers) / len(layers) if layers else 0.0
        if mean > 0:                                            # skip the dense (unpruned) task
            means.append(mean)
    return {k: s for k, s in enumerate(means, start=1)}


def plot_csv(csv_path: Path, outputs: Path, plot_dir: Path, auc_lim: tuple) -> Path:
    df = pd.read_csv(csv_path)
    dataset, algorithm, strategy, sparsity = df.loc[0, ["dataset", "algorithm", "strategy", "sparsity"]]
    seed = int(df["exp_seed"].min())
    df = df[df["exp_seed"] == seed]
    epochs = sorted(df["FT_epoch"].unique())
    x = {e: i for i, e in enumerate(epochs)}

    fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.34 * len(epochs) + 2.5), 6.4), sharex=True,
                             facecolor=SURFACE)
    base_acc, base_auc = baseline(outputs, dataset, seed)
    sparsity_of = step_sparsities(outputs, dataset, sparsity, strategy, algorithm, seed) if strategy != "oneshot" else {}

    def step_label(k):
        return f"prune step {k}" + (f" · sparsity {100 * sparsity_of[k]:.1f} %" if k in sparsity_of else "")

    for ax, metric, ylabel, ylim, base in (
        (axes[0], "accuracy", "Test accuracy", (0, 1), base_acc),
        (axes[1], "attack_auc", "Attack AUC (0.5 = random guess)", auc_lim, base_auc),
    ):
        ax.set_facecolor(SURFACE)
        for k, criterion in enumerate(("smallest", "largest")):
            values = df[df["criterion"] == criterion].set_index("FT_epoch")[metric]
            offset = (k - 0.5) * (BAR_WIDTH + BAR_GAP)
            ax.bar([x[e] + offset for e in values.index], values.values - ylim[0], BAR_WIDTH, bottom=ylim[0],
                   color=COLORS[criterion], label=LABELS[criterion], zorder=3)
        ax.axhline(base, color=REF, lw=1.2, ls=(0, (4, 3)), zorder=4)
        ax.annotate(f"no pruning\n{base:.3f}", xy=(1.005, base), xycoords=("axes fraction", "data"),
                    va="center", ha="left", color=INK_2, fontsize=8.5, annotation_clip=False)
        ax.set_xlim(-0.6, len(epochs) - 0.4)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0)

        # Iterative strategies: mark where each new pruning step starts
        if strategy != "oneshot":
            iteration = df.drop_duplicates("FT_epoch").set_index("FT_epoch")["iteration"]
            if ax is axes[0]:
                ax.text(-0.5, ylim[1], step_label(iteration[epochs[0]]), va="top", ha="left",
                        color=INK_2, fontsize=8)
            for prev, cur in zip(epochs, epochs[1:]):
                if iteration[cur] != iteration[prev]:
                    ax.axvline(x[cur] - 0.5, color=REF, lw=0.8, zorder=1)
                    if ax is axes[0]:
                        ax.text(x[cur] - 0.4, ylim[1], step_label(iteration[cur]), va="top", ha="left",
                                color=INK_2, fontsize=8)

    axes[1].set_xticks(range(len(epochs)), [str(e) for e in epochs], rotation=90 if len(epochs) > 20 else 0)
    axes[1].set_xlabel("Fine-tuning epoch (FT_epoch)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handlelength=1.2)
    fig.suptitle(f"{dataset}  ·  {algorithm}  ·  {strategy}  ·  sparsity {sparsity}  (seed {seed})",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    out = plot_dir / f"{csv_path.stem}.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def main(csv_dir: Path, outputs: Path):
    csvs = sorted(csv_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV in {csv_dir}")
    plot_dir = csv_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    auc_top = max(pd.read_csv(f)["attack_auc"].max() for f in csvs)
    auc_lim = (0.45, round(auc_top + 0.03, 2))    # same AUC range on every plot; starts below 0.5 so AUCs just under chance stay visible

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    for csv_path in csvs:
        print(plot_csv(csv_path, outputs, plot_dir, auc_lim))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bar plots of smallest vs largest magnitude pruning, one per CSV.")
    parser.add_argument("--csv_dir", type=Path, default=Path("Largest_Smallest_Comparison"),
                        help="Folder with the <dataset>_<algorithm>_<strategy>_<sparsity>.csv files")
    parser.add_argument("--outputs", type=Path, default=Path("outputs_g5k"),
                        help="Results root holding dataset=<DS>/scenario=ML/method=no_pruning (baseline line)")
    args = parser.parse_args()
    main(args.csv_dir, args.outputs)
