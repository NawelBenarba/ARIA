import argparse
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_bars import METRICS, STRATEGIES, ALGORITHMS, BASELINE, BASELINE_COLOR, _collect

# One color per strategy, fixed order (validated categorical slots 1-3)
STRATEGY_STYLES = {
    "oneshot"       : ("One-shot", "#2a78d6"),
    "agp"           : ("AGP", "#eb6834"),
    "lottery_ticket": ("Lottery ticket", "#1baf7a"),
}


def _plot_all_bars(ds_name: str, metric: str, values: dict, out_dir: str, last_n: int,
                   with_baseline: bool) -> None:
    """
    One grouped bar chart: x = pruning algorithm, one bar per strategy in each group,
    y = mean over seeds (± std) of the last-N-epochs average.
    """
    algos = [a for a in ALGORITHMS if any(values.get((s, a)) for s in STRATEGIES)]
    strategies = [s for s in STRATEGIES if any(values.get((s, a)) for a in algos)]
    if not algos:
        print(f"  [{ds_name}] no runs found for {metric} — skipping")
        return

    x = np.arange(len(algos))
    width = 0.8 / len(strategies)
    fig, ax = plt.subplots(figsize=(2.4 * len(algos) + 2, 5.5))

    for i, strategy in enumerate(strategies):
        label, color = STRATEGY_STYLES[strategy]
        means = [np.mean(values[(strategy, a)]) * 100.0 if values.get((strategy, a)) else np.nan for a in algos]
        stds  = [np.std(values[(strategy, a)]) * 100.0 if values.get((strategy, a)) else np.nan for a in algos]
        offsets = x + (i - (len(strategies) - 1) / 2) * width
        bars = ax.bar(offsets, means, width=width * 0.92, color=color, yerr=stds, capsize=3,
                      error_kw={"elinewidth": 1, "ecolor": "#555555"}, label=label, zorder=3)
        ax.bar_label(bars, labels=["" if np.isnan(m) else f"{m:.1f}" for m in means],
                     padding=2, fontsize=7, color="#333333")

    # Reference lines: the unpruned model, and for the attack AUC the random guess (50%)
    handles, _ = ax.get_legend_handles_labels()
    baseline = values.get((BASELINE, BASELINE))
    if with_baseline and baseline:
        base_mean = np.mean(baseline) * 100.0
        ax.axhline(base_mean, color=BASELINE_COLOR, linestyle="-", linewidth=1.5, zorder=2)
        handles.append(Line2D([], [], color=BASELINE_COLOR, linewidth=1.5, label=f"No pruning ({base_mean:.1f})"))
    if metric == "attack_auc":
        ax.axhline(50, color="#555555", linestyle="--", linewidth=1, zorder=2)
        handles.append(Line2D([], [], color="#555555", linestyle="--", linewidth=1, label="Random guess"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(handles),
              fontsize=9, frameon=False)

    ax.set_xticks(x)
    ax.set_xticklabels([ALGORITHMS[a] for a in algos], fontsize=10)
    ax.set_ylabel(f"{METRICS[metric]} (%) — mean of last {last_n} epochs", fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 10))
    ax.set_title(f"{ds_name} — {METRICS[metric]}", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.6, zorder=0)
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    plot_path = os.path.join(out_dir, f"{metric}.png")
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"  Saved plot: {plot_path}")


def plot_all_bar_summaries(results_dir: str, plots_dir: str, scenario: str = "ML", last_n: int = 10,
                           defense: str = "no_defense", with_baseline: bool = True, datasets: list = None) -> None:
    """
    For every dataset under *results_dir* that has a scenario=<scenario> folder, save one accuracy and one
    attack AUC grouped bar chart (all strategies and algorithms) to
    <plots_dir>/<dataset>/scenario=<scenario>/all_bar_plots/<metric>.png.
    """
    scenario_dirs = sorted(glob.glob(os.path.join(results_dir, "dataset=*", f"scenario={scenario}")))
    if not scenario_dirs:
        print(f"No dataset=*/scenario={scenario} folders found under '{results_dir}'")
        return

    for scenario_dir in scenario_dirs:
        ds_name = os.path.basename(os.path.dirname(scenario_dir)).replace("dataset=", "")
        if datasets and ds_name not in datasets:
            continue
        print(f"\nProcessing [{ds_name}] from {scenario_dir}")
        values = _collect(scenario_dir, last_n, defense)
        out_dir = os.path.join(plots_dir, ds_name, f"scenario={scenario}", "all_bar_plots")
        for metric in METRICS:
            _plot_all_bars(ds_name, metric, values[metric], out_dir, last_n, with_baseline)


if __name__ == "__main__":
    # Resolve default paths relative to this script's location
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _aria_root  = os.path.abspath(os.path.join(_script_dir, "..", ".."))

    _default_results = os.path.join(_aria_root, "results")
    _default_plots   = os.path.join(_aria_root, "plots")

    parser = argparse.ArgumentParser(
        description=(
            "Grouped bar charts of accuracy and attack AUC, all pruning strategies and algorithms on the "
            "same chart: one chart per dataset and metric. Each bar = mean over seeds (error bar = std over "
            "seeds) of the average over the last N epochs of each run."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
# All datasets in results/, ML scenario, average over the last 10 epochs:
  python plot_all_bars.py

# CIFAR_10 only, last 5 epochs:
  python plot_all_bars.py --datasets CIFAR_10 --last-n 5
""",
    )
    parser.add_argument("--results-dir", default=_default_results, metavar="DIR",
                        help=f"Root directory containing dataset=* folders (default: {_default_results})")
    parser.add_argument("--plots-dir", default=_default_plots, metavar="DIR",
                        help=f"Plots root; charts go to <DIR>/<dataset>/scenario=<SC>/all_bar_plots/ (default: {_default_plots})")
    parser.add_argument("--scenario", default="ML",
                        help="Scenario to plot, i.e. the scenario=<SC> folders (default: ML)")
    parser.add_argument("--last-n", type=int, default=10, metavar="N",
                        help="Number of last epochs/rounds to average for each run (default: 10)")
    parser.add_argument("--defense", default="no_defense",
                        help="Defense suffix of the method=* folders to keep; no suffix = no_defense (default: no_defense)")
    parser.add_argument("--datasets", nargs="+", default=None, metavar="NAME",
                        help="Only plot these datasets (e.g. CIFAR_10 AudioMNIST). Default: all")
    parser.add_argument("--no-baseline", dest="with_baseline", action="store_false",
                        help="Do not draw the no-pruning reference line")
    args = parser.parse_args()

    plot_all_bar_summaries(
        results_dir=args.results_dir, plots_dir=args.plots_dir, scenario=args.scenario, last_n=args.last_n,
        defense=args.defense, with_baseline=args.with_baseline, datasets=args.datasets,
    )
