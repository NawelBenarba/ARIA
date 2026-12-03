import argparse
import os
import json
import glob
import re
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

# Metrics to plot: results.json key → y axis label
METRICS = {"accuracy": "Accuracy", "attack_auc": "Attack AUC"}

STRATEGIES = ["oneshot", "agp", "lottery_ticket"]
# Fixed x axis order (and labels): an algorithm missing for a dataset (e.g. slim on tabular) is skipped
ALGORITHMS = {
    "l1_unstructured": "L1 unstructured",
    "l1_structured"  : "L1 structured",
    "l2_structured"  : "L2 structured",
    "slim"           : "Slim",
}
BASELINE = "no_pruning"

BAR_COLOR      = "#2a78d6"
BASELINE_COLOR = "#9a9893"

# Pruning runs are stored as <dataset dir>/scenario=<SC>/sparsity=<s>/method=<strategy>_<algorithm>[_<defense>]/exp_seed=<S>/results.json
# (e.g. scenario=ML/sparsity=0.5/method=agp_l1_structured/exp_seed=2); no defense suffix = no_defense.
# The baseline has no sparsity folder: scenario=<SC>/method=no_pruning/exp_seed=<S>.
# Runs from before the sparsity folders (scenario=<SC>/method=<...>/exp_seed=<S>) are still read: their
# sparsity comes from their config.yaml.
METHOD_RE = re.compile(rf"^({'|'.join(STRATEGIES)})_({'|'.join(ALGORITHMS)})(?:_(.+))?$")
SPARSITY_RE = re.compile(r"^\s*sparsity:\s*([0-9.eE+-]+)\s*$", re.MULTILINE)


def _last_n_mean(results_path: str, metric: str, last_n: int):
    """Mean of *metric* over the last *last_n* rounds/epochs where it was recorded (None if never)."""
    with open(results_path, "r") as f:
        perf_global = json.load(f).get("perf_global", {})
    rounds = sorted(int(r) for r in perf_global)
    vals = [perf_global[str(r)][metric] for r in rounds if perf_global[str(r)].get(metric) is not None]
    if not vals:
        return None
    return float(np.mean(vals[-last_n:]))


def _run_key(method: str, defense: str):
    """(strategy, algorithm) of a method=<...> folder value, or None if it is not plotted."""
    if method == BASELINE:
        return BASELINE, BASELINE
    match = METHOD_RE.match(method)
    return (match.group(1), match.group(2)) if match and (match.group(3) or "no_defense") == defense else None


def _run_sparsity(run_dir: str):
    """Sparsity of a pruning run: from its sparsity=<s> folder, else from its config.yaml (None if not found)."""
    parent = os.path.basename(os.path.dirname(os.path.dirname(run_dir)))  # <...>/[sparsity=<s>/]method=<...>/exp_seed=<S>
    if parent.startswith("sparsity="):
        return float(parent.split("=", 1)[1])
    config_path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            match = SPARSITY_RE.search(f.read())
        if match:
            return float(match.group(1))
    return None


def _collect(scenario_dir: str, last_n: int, defense: str, sparsity: float = 0.5) -> dict:
    """
    Per-seed last-N means for one dataset and scenario, keeping only the pruning runs at *sparsity*.

    Returns:
        {metric: {(strategy, algorithm): [value per seed]}}, the baseline stored under (BASELINE, BASELINE).
    """
    values = {m: defaultdict(list) for m in METRICS}
    results_paths = (glob.glob(os.path.join(scenario_dir, "method=*", "exp_seed=*", "results.json"))
                     + glob.glob(os.path.join(scenario_dir, "sparsity=*", "method=*", "exp_seed=*", "results.json")))
    for results_path in sorted(results_paths):
        run_dir = os.path.dirname(results_path)
        method = os.path.basename(os.path.dirname(run_dir)).replace("method=", "")
        key = _run_key(method, defense)
        if key is None:
            continue
        if key != (BASELINE, BASELINE):
            run_sparsity = _run_sparsity(run_dir)
            if run_sparsity is None or not np.isclose(run_sparsity, sparsity):
                continue
        for metric in METRICS:
            val = _last_n_mean(results_path, metric, last_n)
            if val is not None:
                values[metric][key].append(val)
    return values


def _plot_bars(ds_name: str, strategy: str, metric: str, values: dict, out_dir: str, last_n: int,
               with_baseline: bool) -> None:
    """One bar chart: x = pruning algorithm, y = mean over seeds (± std) of the last-N-epochs average."""
    labels, means, stds, colors = [], [], [], []
    if with_baseline and values.get((BASELINE, BASELINE)):
        seeds = values[(BASELINE, BASELINE)]
        labels.append("No pruning")
        means.append(np.mean(seeds) * 100.0)
        stds.append(np.std(seeds) * 100.0)
        colors.append(BASELINE_COLOR)
    for algo, algo_label in ALGORITHMS.items():
        seeds = values.get((strategy, algo))
        if not seeds:
            continue
        labels.append(algo_label)
        means.append(np.mean(seeds) * 100.0)
        stds.append(np.std(seeds) * 100.0)
        colors.append(BAR_COLOR)

    if len(labels) <= int(with_baseline):
        print(f"  [{ds_name}/{strategy}] no runs found for {metric} — skipping")
        return

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(1.6 * len(labels) + 2, 5))
    bars = ax.bar(x, means, width=0.6, color=colors, yerr=stds, capsize=4,
                  error_kw={"elinewidth": 1, "ecolor": "#555555"}, zorder=3)
    ax.bar_label(bars, labels=[f"{m:.1f}" for m in means], padding=3, fontsize=9, color="#333333")

    # Attack AUC: 50% = random guess
    if metric == "attack_auc":
        ax.axhline(50, color="#555555", linestyle="--", linewidth=1, zorder=2, label="Random guess")
        ax.legend(loc="upper right", fontsize=9, frameon=False)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_xlabel("Pruning algorithm", fontsize=11)
    ax.set_ylabel(f"{METRICS[metric]} (%) — mean of last {last_n} epochs", fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 10))
    ax.set_title(f"{ds_name} — {strategy.replace('_', ' ')}", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.6, zorder=0)
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    plot_path = os.path.join(out_dir, f"{strategy}_{metric}.png")
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"  Saved plot: {plot_path}")


def plot_bar_summaries(results_dir: str, plots_dir: str, scenario: str = "ML", last_n: int = 10,
                       defense: str = "no_defense", with_baseline: bool = True, datasets: list = None,
                       sparsity: float = 0.5) -> None:
    """
    For every dataset under *results_dir* that has a scenario=<scenario> folder, save one accuracy and one
    attack AUC bar chart per pruning strategy, from the pruning runs at *sparsity*, to
    <plots_dir>/<dataset>/scenario=<scenario>/sparsity=<sparsity>/bar_plots/<strategy>_<metric>.png.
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
        values = _collect(scenario_dir, last_n, defense, sparsity)
        out_dir = os.path.join(plots_dir, ds_name, f"scenario={scenario}", f"sparsity={sparsity:g}", "bar_plots")
        for strategy in STRATEGIES:
            for metric in METRICS:
                _plot_bars(ds_name, strategy, metric, values[metric], out_dir, last_n, with_baseline)


if __name__ == "__main__":
    # Resolve default paths relative to this script's location
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _aria_root  = os.path.abspath(os.path.join(_script_dir, "..", ".."))

    _default_results = os.path.join(_aria_root, "results")
    _default_plots   = os.path.join(_aria_root, "plots")

    parser = argparse.ArgumentParser(
        description=(
            "Bar charts of accuracy and attack AUC per pruning algorithm, one chart per dataset, "
            "strategy and metric. Each bar = mean over seeds (error bar = std over seeds) of the "
            "average over the last N epochs of each run."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
# All datasets in results/, ML scenario, average over the last 10 epochs:
  python plot_bars.py

# Last 5 epochs, CIFAR_10 and AudioMNIST only, without the no-pruning reference bar:
  python plot_bars.py --last-n 5 --datasets CIFAR_10 AudioMNIST --no-baseline
""",
    )
    parser.add_argument("--results-dir", default=_default_results, metavar="DIR",
                        help=f"Root directory containing dataset=* folders (default: {_default_results})")
    parser.add_argument("--plots-dir", default=_default_plots, metavar="DIR",
                        help=f"Plots root; charts go to <DIR>/<dataset>/scenario=<SC>/bar_plots/ (default: {_default_plots})")
    parser.add_argument("--scenario", default="ML",
                        help="Scenario to plot, i.e. the scenario=<SC> folders (default: ML)")
    parser.add_argument("--last-n", type=int, default=10, metavar="N",
                        help="Number of last epochs/rounds to average for each run (default: 10)")
    parser.add_argument("--defense", default="no_defense",
                        help="Defense suffix of the method=* folders to keep; no suffix = no_defense (default: no_defense)")
    parser.add_argument("--sparsity", type=float, default=0.5,
                        help="Sparsity of the pruning runs to plot, i.e. the sparsity=<s> folders (default: 0.5)")
    parser.add_argument("--datasets", nargs="+", default=None, metavar="NAME",
                        help="Only plot these datasets (e.g. CIFAR_10 AudioMNIST). Default: all")
    parser.add_argument("--no-baseline", dest="with_baseline", action="store_false",
                        help="Do not add the no-pruning reference bar")
    args = parser.parse_args()

    plot_bar_summaries(
        results_dir=args.results_dir, plots_dir=args.plots_dir, scenario=args.scenario, last_n=args.last_n,
        defense=args.defense, with_baseline=args.with_baseline, datasets=args.datasets, sparsity=args.sparsity,
    )
