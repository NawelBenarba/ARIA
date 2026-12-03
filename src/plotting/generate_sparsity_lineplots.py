#!/usr/bin/env python3
"""Metric vs. sparsity line plots, one row of four panels per (dataset, metric).

Panels (each with the unpruned model as a horizontal reference line):
  1. privacy-preserving pruning: WeMem, PPB
  2. L1-unstructured: 1-shot, iterative, lottery ticket
  3. L1-structured:   1-shot, iterative, lottery ticket
  4. L2-structured:   1-shot, iterative, lottery ticket

Input is the metrics_by_run.csv written by generate_barplots.py (each run averaged over
its last 5 epochs, then over seeds). Colours and markers follow the scatter plots
(Figs. 2-3), as do the legend labels (e.g. "L1-unstruct 1-shot"). The legend is a separate
figure whose four columns line up with the panels.

Example:
  python src/plotting/generate_sparsity_lineplots.py \
      --input-csv plots_paper/bars/metrics_by_run.csv --output plots_paper/sparsity \
      --datasets Location FairFace
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from generate_scatter_plots import BASELINE_METHOD, BASELINE_SPARSITY, COLORS, load_metrics

SPARSITIES = ["0.5", "0.6", "0.7", "0.8", "0.9"]

# (panel title, [(method folder, label, colour key, marker, line style)])
STRATEGIES = [("oneshot", "1-shot", "o", "-"), ("agp", "iter", "X", "--"), ("lottery_ticket", "lott", "^", ":")]
PANELS = [
    (
        "Privacy-preserving pruning",
        [
            ("lottery_ticket_no_rewind_l1_unstructured_wemem", "WeMem", "wemem", "*", "-"),
            ("oneshot_l1_unstructured_ppb", "PPB", "ppb", "s", "-"),
        ],
    ),
] + [
    (
        title,
        [(f"{prefix}_{family}_no_defense", f"{short} {label}", key, marker, style) for prefix, label, marker, style in STRATEGIES],
    )
    for title, family, short, key in [
        ("L1-unstructured pruning", "l1_unstructured", "L1-unstruct", "l1u"),
        ("L1-structured pruning", "l1_structured", "L1-struct", "l1s"),
        ("L2-structured pruning", "l2_structured", "L2-struct", "l2s"),
    ]
]

# (CSV metric, y-axis label, file slug)
METRICS = [
    ("global_accuracy", "Model accuracy (%)", "accuracy"),
    ("attack_auc", "Attack AUC (%)", "attack_auc"),
    ("attack_tpr", "TPR @ 0.1% FPR (%)", "tpr_at_0p1_fpr"),
]

FIGSIZE = (22.0, 4.6)
# Fixed margins (no tight cropping), so every row and the legend share the same panel positions.
SUBPLOTS = dict(left=0.065, right=0.995, wspace=0.12)
RC = {"font.family": "DejaVu Sans", "font.size": 18, "axes.labelsize": 21, "xtick.labelsize": 18, "ytick.labelsize": 18}
BASELINE_LABEL = "No pruning"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", default=["Location", "FairFace"])
    parser.add_argument("--formats", nargs="+", choices=("pdf", "png"), default=["pdf"])
    return parser.parse_args()


def baseline_handle() -> Line2D:
    return Line2D([0], [0], color=COLORS["baseline"], linewidth=2.6, label=BASELINE_LABEL)


def method_handle(label: str, key: str, marker: str, style: str) -> Line2D:
    return Line2D(
        [0], [0], color=COLORS[key], linestyle=style, linewidth=2.4, marker=marker,
        markersize=25 if marker == "*" else 10, markeredgecolor="white", markeredgewidth=1.0, label=label,
    )


def draw_row(dataset: str, metric: str, y_label: str, slug: str, values: dict, args) -> bool:
    baseline = values.get((dataset, BASELINE_SPARSITY, BASELINE_METHOD, metric))
    x = [float(s) * 100 for s in SPARSITIES]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(PANELS), figsize=FIGSIZE, sharey=True, facecolor="white")
        fig.subplots_adjust(bottom=0.2, top=0.97, **SUBPLOTS)
        drawn = False
        for ax, (_, methods) in zip(axes, PANELS):
            if baseline is not None:
                ax.axhline(baseline, color=COLORS["baseline"], linewidth=2.6, zorder=2)
            for method, label, key, marker, style in methods:
                points = [(xs, values.get((dataset, s, method, metric))) for xs, s in zip(x, SPARSITIES)]
                points = [(xs, v) for xs, v in points if v is not None]
                if not points:
                    print(f"  missing: {dataset} {method} {metric}")
                    continue
                handle = method_handle(label, key, marker, style)
                ax.plot(*zip(*points), color=handle.get_color(), linestyle=style, linewidth=2.4, marker=marker,
                        markersize=handle.get_markersize(), markeredgecolor="white", markeredgewidth=1.0, zorder=3)
                drawn = True
            ax.set_xticks(x)
            ax.set_xlim(x[0] - 3, x[-1] + 3)
            ax.set_xlabel("Sparsity (%)")
            ax.grid(True, linestyle="--", linewidth=0.8, color="#C8C8C8")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#A6A6A6")
            ax.tick_params(colors="#333333")
        axes[0].set_ylabel(y_label)
        if drawn:
            for fmt in args.formats:
                fig.savefig(args.output / f"{dataset}_sparsity_{slug}.{fmt}", dpi=300, facecolor="white")
        plt.close(fig)
    return drawn


def draw_legend(args) -> None:
    """Four legends without titles (as in Figs. 2-3), side by side with equal gaps, the whole
    group centred on the figure width."""
    gap = 0.035  # between two legend blocks, as a fraction of the figure width
    with plt.rc_context({**RC, "legend.fontsize": 16}):
        fig = plt.figure(figsize=(FIGSIZE[0], 1.0), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.axis("off")
        legends = []
        for _, methods in PANELS:
            handles = [baseline_handle()] + [method_handle(label, key, marker, style) for _, label, key, marker, style in methods]
            legend = ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.0, 0.5), ncol=2, frameon=False,
                               handlelength=2.0, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.0)
            ax.add_artist(legend)
            legends.append(legend)
        # Measure each block, then shift them so the group is centred.
        fig.canvas.draw()
        widths = [legend.get_window_extent().transformed(ax.transAxes.inverted()).width for legend in legends]
        x = (1.0 - (sum(widths) + gap * (len(widths) - 1))) / 2
        for legend, width in zip(legends, widths):
            legend.set_bbox_to_anchor((x, 0.5), transform=ax.transAxes)
            x += width + gap
        for fmt in args.formats:
            fig.savefig(args.output / f"ZZ_sparsity_legend.{fmt}", dpi=300, facecolor="white")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    values = load_metrics(args.input_csv)
    n = sum(draw_row(d, m, label, slug, values, args) for d in args.datasets for m, label, slug in METRICS)
    draw_legend(args)
    print(f"Figures: {n} rows + legend -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
