import argparse
import os
import json
import glob
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator

# Image runs are long (45-90 rounds): their x axis gets a tick/grid line every 10 rounds
# (matplotlib would pick 20)
IMAGE_DATASETS = {"CelebA", "CIFAR_10", "FairFace"}


def _train_loss_by_round(data: dict) -> dict:
    """
    Mean training loss per round from results.json custom_fields: the keys starting with
    "train_loss" (AriaLog: train_loss/client_<id>, averaged over the FL clients; pruning
    fine-tuning also logs train_loss, with the same value). Empty for runs logged without it.
    """
    train_loss = {}
    for r, fields in data.get("custom_fields", {}).items():
        values = [v for k, v in fields.items() if k.startswith("train_loss") and v is not None]
        if values:
            train_loss[int(r)] = sum(values) / len(values)
    return train_loss


def _plot_single_run(results_path: str, plots_dir: str, max_epochs: int = None, attack_range: tuple = None,
                     attack_last: int = 10) -> None:
    """
    Plot all metrics from a single results.json file.

    Args:
        results_path: Absolute path to a results.json file.
        plots_dir   : Root directory where plots will be saved.
        max_epochs  : Maximum round/epoch number to plot (inclusive).
        attack_range: (start, end) rounds/epochs to plot for the attack metrics (attack_*), inclusive,
                      as numbered in results.json. The other metrics keep the full range.
                      Takes precedence over attack_last.
        attack_last : Plot the attack metrics only over the last N rounds/epochs where they were
                      recorded. 0 or None = all rounds.
    """
    run_dir = os.path.dirname(results_path)
    parts = os.path.normpath(run_dir).split(os.sep)
    ds_idx = next((i for i, p in enumerate(parts) if p.startswith("dataset=")), None)
    ds_part = parts[ds_idx].replace("dataset=", "") if ds_idx is not None else "unknown"
    # Run name = all the folders after dataset=<NAME>, so that every run gets its own plot folder
    # (e.g. scenario=ML/method=no_pruning_optuna/data_seed=1, or pruning_l1_..._no_defense/hydra_job=0,...)
    has_run_folder = ds_idx is not None and ds_idx + 1 < len(parts)
    run_parts = parts[ds_idx + 1:] if has_run_folder else [ds_part]
    run_name = os.path.join(*run_parts)

    # Plot title, old layout: <strategy>_<algorithm>_<defense>_seed<S> without the "pruning_" prefix
    # (e.g. pruning_iterative_l1_structured_no_defense_seed1 → iterative_l1_structured_no_defense_seed1).
    # key=value layout: the values joined, seeds keeping their key
    # (e.g. scenario=ML/method=no_pruning/data_seed=1 → ML_no_pruning_data_seed1)
    if "=" not in run_parts[0]:
        plot_title = re.sub(r"^pruning_", "", run_parts[0])
    else:
        title_parts = []
        for part in run_parts:
            key, _, value = part.partition("=")
            title_parts.append(f"{key}{value}" if key.endswith("seed") else value)
        plot_title = "_".join(title_parts)

    print(f"\nProcessing [{ds_part}/{run_name}] from {results_path}")

    with open(results_path, "r") as f:
        data = json.load(f)

    perf_global = data.get("perf_global", {})
    if not perf_global:
        print(f"  No 'perf_global' metrics found in {results_path}")
        return

    # Sort rounds numerically
    rounds = sorted([int(r) for r in perf_global.keys()])
    if max_epochs is not None:
        rounds = [r for r in rounds if r <= max_epochs]

    if not rounds:
        print(f"  No rounds available <= {max_epochs}")
        return

    # Gather all unique metrics recorded across rounds
    all_metrics: set = set()
    for r in rounds:
        r_data = perf_global.get(str(r), {})
        all_metrics.update(r_data.keys())

    # Create output plot directory for this run, nested under the dataset subfolder
    ds_plot_dir = os.path.join(plots_dir, ds_part, run_name)
    os.makedirs(ds_plot_dir, exist_ok=True)

    # Generate a separate plot per metric for this run
    for metric in sorted(all_metrics):
        metric_rounds = rounds
        if attack_range is not None and metric.startswith("attack_"):
            metric_rounds = [r for r in rounds if attack_range[0] <= r <= attack_range[1]]

        x_vals, y_vals = [], []
        for r in metric_rounds:
            val = perf_global.get(str(r), {}).get(metric)
            if val is not None:
                x_vals.append(r)
                y_vals.append(val)

        if attack_range is None and attack_last and metric.startswith("attack_"):
            x_vals, y_vals = x_vals[-attack_last:], y_vals[-attack_last:]

        if not y_vals:
            continue

        # Ratio metrics are stored in [0, 1]: plot them in % on a fixed 0-100 scale
        # (not min-max of the run), so runs and metrics are directly comparable.
        is_percentage = any(m in metric for m in ['accuracy', 'precision', 'recall', 'f1', 'asr', 'auc', 'tpr'])
        if is_percentage and max(y_vals) <= 1.0:
            y_vals = [v * 100.0 for v in y_vals]

        plt.figure(figsize=(8, 5))
        # The loss of perf_global is the test loss: plot the training loss next to it when it was logged
        train_loss = _train_loss_by_round(data) if metric == "loss" else {}
        train_rounds = [r for r in metric_rounds if r in train_loss]
        if train_rounds:
            plt.plot(x_vals, y_vals, marker='o', linestyle='-', linewidth=2, label="Test (global model)")
            plt.plot(train_rounds, [train_loss[r] for r in train_rounds], marker='o', linestyle='-',
                     linewidth=2, label="Train")
        else:
            plt.plot(x_vals, y_vals, marker='o', linestyle='-', linewidth=2)
        plt.title(plot_title, fontsize=13, fontweight='bold')
        plt.xlabel("Round / Epoch", fontsize=11)
        ylabel = metric.replace('_', ' ').title()
        plt.ylabel(f"{ylabel} (%)" if is_percentage else ylabel, fontsize=11)

        if is_percentage:
            plt.ylim(0, 100)
            plt.yticks(range(0, 101, 10))
        else:
            plt.gca().yaxis.set_major_locator(MaxNLocator(nbins=8))
            if metric == "loss":
                # 0-based axis, so that runs are comparable (min-max autoscaling magnifies small changes)
                plt.ylim(bottom=0)

        # Short windows (e.g. the attack metrics' last 10 epochs) keep matplotlib's automatic ticks
        if ds_part in IMAGE_DATASETS and x_vals[-1] - x_vals[0] > 20:
            plt.gca().xaxis.set_major_locator(MultipleLocator(10))
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()

        plot_path = os.path.join(ds_plot_dir, f"{metric}.png")
        plt.savefig(plot_path, dpi=200)
        plt.close()
        print(f"  Saved plot: {plot_path}")


def plot_experiment_results(outputs_dir: str = "outputs", plots_dir: str = "plots", max_epochs: int = None, attack_range: tuple = None,
                            attack_last: int = 10) -> None:
    """
    Scan *outputs_dir* for all results.json files and plot every run found.

    Args:
        outputs_dir : Root outputs directory to scan (e.g. ``aria/outputs``).
        plots_dir   : Root directory where plots will be saved.
        max_epochs  : Maximum round/epoch number to plot.
        attack_range: (start, end) rounds/epochs to plot for the attack metrics only.
        attack_last : Last N rounds/epochs to plot for the attack metrics only (0 or None = all).
    """
    os.makedirs(plots_dir, exist_ok=True)

    results_files = sorted(
        glob.glob(os.path.join(outputs_dir, "**", "results.json"), recursive=True),
        key=os.path.getmtime,
    )

    if not results_files:
        print(f"No results.json files found under '{outputs_dir}'")
        return

    for results_path in results_files:
        _plot_single_run(
            results_path, plots_dir, max_epochs=max_epochs, attack_range=attack_range, attack_last=attack_last,
        )


if __name__ == "__main__":
    # Resolve default paths relative to this script's location
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _aria_root  = os.path.abspath(os.path.join(_script_dir, "..", ".."))

    _default_outputs = os.path.join(_aria_root, "outputs_g5k")
    _default_plots   = os.path.join(_aria_root, "plots")

    parser = argparse.ArgumentParser(
        description="Plot ARIA experiment results from results.json files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
# Plot ALL experiments in the default outputs/ folder
# (attack metrics over each run's last 10 epochs, the other metrics over all epochs):
  python plot_results.py

# Plot the attack metrics over all epochs too:
  python plot_results.py --attack-last 0

# Plot the attack metrics over each run's last 5 epochs:
  python plot_results.py --attack-last 5

# Plot only up to epoch/round 150:
  python plot_results.py --max-epochs 150

# Plot the attack metrics (attack_*) only from round 45 to 50, the other metrics over all rounds:
  python plot_results.py --attack-range 45 50

# Plot a specific experiment folder:
  python plot_results.py --path outputs/dataset=Heart/pruning_l1_unstructured_v2_2026-09-22_14-29-07

# Use a custom outputs root and custom plots directory:
  python plot_results.py --outputs-dir /my/custom/outputs --plots-dir /my/plots
""",
    )
    parser.add_argument(
        "--path", "-p",
        dest="paths",
        action="append",
        metavar="EXPERIMENT_DIR",
        default=None,
        help=(
            "Path to a specific experiment directory (the folder that contains "
            "results.json, or any ancestor). Can be passed multiple times. "
            "If omitted, all experiments under --outputs-dir are plotted."
        ),
    )
    parser.add_argument(
        "--outputs-dir",
        default=_default_outputs,
        metavar="DIR",
        help=f"Root outputs directory to scan when --path is not given (default: {_default_outputs})",
    )
    parser.add_argument(
        "--plots-dir",
        default=_default_plots,
        metavar="DIR",
        help=f"Directory where plots will be saved (default: {_default_plots})",
    )
    parser.add_argument(
        "--max-epochs", "--max-rounds", "-m",
        dest="max_epochs",
        type=int,
        default=None,
        help="Maximum epoch or round number to include in the plots (e.g. --max-epochs 150)",
    )
    parser.add_argument(
        "--attack-range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        default=None,
        help=(
            "Plot the attack metrics (attack_*) only from round START to END, inclusive, numbered "
            "as in results.json (pruning runs continue the baseline's rounds). Other metrics are "
            "unaffected (e.g. --attack-range 45 50). Takes precedence over --attack-last"
        ),
    )
    parser.add_argument(
        "--attack-last",
        type=int,
        default=10,
        metavar="N",
        help=(
            "Plot the attack metrics (attack_*) only over the last N epochs/rounds of each run "
            "(after --max-epochs). Other metrics are unaffected. 0 = all epochs (default: 10)"
        ),
    )
    args = parser.parse_args()

    plots_dir = args.plots_dir
    os.makedirs(plots_dir, exist_ok=True)

    if args.paths:
        # Plot only the explicitly requested experiment directories
        for exp_path in args.paths:
            exp_path = os.path.abspath(exp_path)
            found = sorted(
                glob.glob(os.path.join(exp_path, "**", "results.json"), recursive=True)
                or glob.glob(os.path.join(exp_path, "results.json")),
                key=os.path.getmtime,
            )
            if not found:
                print(f"Warning: no results.json found under '{exp_path}' — skipping.")
            for rp in found:
                _plot_single_run(
                    rp, plots_dir, max_epochs=args.max_epochs,
                    attack_range=args.attack_range, attack_last=args.attack_last,
                )
    else:
        # Default: plot everything in the outputs directory
        plot_experiment_results(
            outputs_dir=args.outputs_dir, plots_dir=plots_dir,
            max_epochs=args.max_epochs, attack_range=args.attack_range, attack_last=args.attack_last,
        )

