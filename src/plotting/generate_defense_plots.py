#!/usr/bin/env python3
"""Accuracy vs. privacy scatter plots comparing PPB/WeMem with existing defenses.

For each dataset, two figures (Model accuracy vs. Attack AUC, and vs. TPR @ 0.1% FPR)
with one point per system: No defense (no_pruning), WeMem and PPB (at --sparsity),
SELENA, HAMP and DP-SGD. Every value is the mean over the last N epochs (default 5),
averaged across seeds. The GroupNorm + Poisson control of DP-SGD is left out (--with-control adds it).

Example:
  python src/plotting/generate_defense_plots.py --input results --output plots_paper/defenses
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from generate_barplots import iter_result_files, normalize_sparsity, parse_result_path, read_series, to_percent
from generate_scatter_plots import COLORS as SCATTER_COLORS
from generate_scatter_plots import padded_limits, set_nice_ticks

# (key, method folder, needs sparsity, label, colour, marker, marker size, hollow)
# The defenses reuse the colours of the pruning families in Figs. 2-3, with markers
# not used there (P, >, p), so they are not mistaken for pruning techniques. The
# DP-SGD control (only with --with-control) is a hollow version of the DP-SGD marker.
SYSTEMS = [
    ("no_defense", "no_pruning", False, "No defense", SCATTER_COLORS["baseline"], "D", 900, False),
    ("wemem", "lottery_ticket_no_rewind_l1_unstructured_wemem", True, "WeMem", SCATTER_COLORS["wemem"], "*", 2700, False),
    ("ppb", "oneshot_l1_unstructured_ppb", True, "PPB", SCATTER_COLORS["ppb"], "s", 820, False),
    ("selena", "selena", False, "SELENA", SCATTER_COLORS["l1u"], "P", 900, False),
    ("hamp", "hamp", False, "HAMP", SCATTER_COLORS["l1s"], ">", 900, False),
    ("dpsgd", "dpsgd", False, "DP-SGD", SCATTER_COLORS["l2s"], "p", 900, False),
    ("control", "control_groupnorm_poisson", False, "DP-SGD control", SCATTER_COLORS["l2s"], "p", 900, True),
]

# name -> (key in perf_global, axis label, file slug)
Y_METRICS = [
    ("attack_auc", "Attack AUC (%)", "accuracy_vs_attack_auc"),
    ("attack_tpr_at_fpr", "TPR @ 0.1% FPR (%)", "accuracy_vs_tpr_at_0p1_fpr"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Results directory (e.g. results).")
    parser.add_argument("--output", required=True, type=Path, help="Output directory for the figures.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets to plot (default: all with defenses).")
    parser.add_argument("--sparsity", default="0.5", help="Sparsity of PPB and WeMem (default: %(default)s).")
    parser.add_argument("--last-n", type=int, default=5, help="Final epochs to average (default: %(default)s).")
    parser.add_argument("--with-control", action="store_true", help="Add the DP-SGD GroupNorm + Poisson control.")
    parser.add_argument("--formats", nargs="+", choices=("pdf", "png"), default=["pdf"])
    parser.add_argument(
        "--dpsgd-method",
        nargs="+",
        default=["dpsgd"],
        help="Method folder of the DP-SGD runs (default: %(default)s), either one folder for every dataset "
        "or DATASET=FOLDER overrides, e.g. dpsgd Purchase=dpsgd_sigma1 Location=dpsgd_sigma1.",
    )
    parser.add_argument(
        "--suffix",
        default="",
        help="Appended to the output file names (e.g. _hamp_dp), so variants do not overwrite each other.",
    )
    return parser.parse_args()


def collect(args: argparse.Namespace, systems: list[tuple]) -> dict[tuple[str, str, str], float]:
    """Return {(dataset, system key, metric): mean over seeds of the last-N-epoch mean (%)}."""
    folder_to_system = {folder: (key, needs_sparsity) for key, folder, needs_sparsity, *_ in systems}
    for folder in args.dpsgd_folders.values():
        folder_to_system[folder] = ("dpsgd", False)
    sparsity = normalize_sparsity(args.sparsity)
    per_seed: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for source, raw in iter_result_files(args.input):
        parsed = parse_result_path(source)
        if not parsed or "n_rounds=" in source:
            continue
        dataset, method, _, run_sparsity = parsed
        if method not in folder_to_system or (args.datasets and dataset not in args.datasets):
            continue
        key, needs_sparsity = folder_to_system[method]
        if key == "dpsgd" and method != args.dpsgd_folders.get(dataset, args.dpsgd_folders[None]):
            continue
        if (run_sparsity == sparsity) != needs_sparsity:
            continue
        payload = json.loads(raw)
        rounds = sorted(payload.get("perf_global", {}).items(), key=lambda item: int(item[0]))[-args.last_n:]
        losses = [float(values["loss"]) for _, values in rounds if isinstance(values, dict) and "loss" in values]
        if losses and not any(math.isfinite(value) for value in losses):
            print(f"Skipped (training diverged, loss is NaN): {source}")
            continue
        for metric in ["accuracy"] + [name for name, _, _ in Y_METRICS]:
            series = read_series(payload, metric)
            if series:
                values = to_percent([value for _, value in series[-args.last_n:]])
                per_seed[(dataset, key, metric)].append(statistics.mean(values))
    return {key: statistics.mean(values) for key, values in per_seed.items()}


def draw(dataset: str, metric: str, y_label: str, slug: str, values: dict, systems: list[tuple], args) -> bool:
    points = [
        (key, label, color, marker, size, values[(dataset, key, "accuracy")], values[(dataset, key, metric)], hollow)
        for key, _, _, label, color, marker, size, hollow in systems
        if (dataset, key, "accuracy") in values and (dataset, key, metric) in values
    ]
    if len(points) < 2:
        return False

    with plt.rc_context(
        {"font.family": "DejaVu Sans", "font.size": 35, "axes.labelsize": 50, "xtick.labelsize": 38, "ytick.labelsize": 38}
    ):
        fig, ax = plt.subplots(figsize=(14.8, 10.0), facecolor="white")
        xs, ys = [p[5] for p in points], [p[6] for p in points]
        ax.set_xlim(*padded_limits(xs, minimum_span=4.0, lower_floor=0.0))
        if metric == "attack_tpr_at_fpr":
            ax.set_ylim(*padded_limits(ys, minimum_span=0.05, lower_floor=0.0))
            set_nice_ticks(ax.yaxis, widen=True)
            low, high = ax.get_ylim()
            if min(ys) - low < 0.03 * (high - low):
                # Keep a point at (or near) the bottom edge fully visible, e.g. TPR = 0.
                ax.set_ylim(min(ys) - 0.05 * (high - low), high)
        else:
            ax.set_ylim(*padded_limits(ys, minimum_span=8.0, lower_floor=0.0))

        # Shaded region: at least as accurate and less vulnerable than No defense.
        reference = next((p for p in points if p[0] == "no_defense"), None)
        if reference is not None:
            ref_x, ref_y = reference[5], reference[6]
            ax.fill_between([ref_x, ax.get_xlim()[1]], ax.get_ylim()[0], ref_y, color="#B8B8B8", alpha=0.28, linewidth=0, zorder=0)
            for line in (ax.axvline(ref_x), ax.axhline(ref_y)):
                line.set(color="#777777", linestyle=(0, (7, 6)), linewidth=2.2, zorder=1)

        for _, _, color, marker, size, x, y, hollow in points:
            ax.scatter(
                x, y, s=size, marker=marker, facecolor="white" if hollow else color,
                edgecolor=color if hollow else "white", linewidth=4.0 if hollow else 2.8, alpha=0.96, zorder=4,
            )

        ax.set_xlabel("Model accuracy (%)")
        ax.set_ylabel(y_label)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#A6A6A6")
        ax.tick_params(colors="#333333")
        fig.tight_layout()
        for fmt in args.formats:
            fig.savefig(args.output / f"{dataset}_defenses{args.suffix}_{slug}.{fmt}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return True


def draw_legend(systems: list[tuple], args) -> None:
    with plt.rc_context({"font.family": "DejaVu Sans", "legend.fontsize": 31}):
        fig, ax = plt.subplots(figsize=(23.5, 1.4), facecolor="white")
        ax.axis("off")
        handles = [
            Line2D([0], [0], marker=marker, linestyle="none", markersize=36 if marker == "*" else 22,
                   markerfacecolor="white" if hollow else color, markeredgecolor=color if hollow else "white",
                   markeredgewidth=3.0 if hollow else 1.0, label=label)
            for _, _, _, label, color, marker, _, hollow in systems
        ]
        ax.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, handletextpad=0.5, columnspacing=1.8)
        for fmt in args.formats:
            fig.savefig(args.output / f"ZZ_defenses_legend.{fmt}", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    systems = [s for s in SYSTEMS if args.with_control or s[0] != "control"]
    # {dataset or None (default): DP-SGD method folder}
    args.dpsgd_folders = {None: "dpsgd"}
    for item in args.dpsgd_method:
        dataset, _, folder = item.rpartition("=")
        args.dpsgd_folders[dataset or None] = folder
    values = collect(args, systems)
    defense_keys = {"selena", "hamp", "dpsgd"}
    datasets = sorted({d for d, key, _ in values if key in defense_keys})

    print(f"Mean over the last {args.last_n} epochs (%): accuracy / attack AUC / TPR @ 0.1% FPR")
    for dataset in datasets:
        for key, _, _, label, *_ in systems:
            cells = [values.get((dataset, key, m)) for m in ("accuracy", "attack_auc", "attack_tpr_at_fpr")]
            text = " / ".join("--" if v is None else f"{v:.2f}" for v in cells)
            print(f"  {dataset:10s} {label:11s} {text}")

    n_figures = sum(draw(d, m, label, slug, values, systems, args) for d in datasets for m, label, slug in Y_METRICS)
    draw_legend(systems, args)
    print(f"Figures: {n_figures} + legend -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
