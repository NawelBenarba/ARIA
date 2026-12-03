#!/usr/bin/env python3
"""Create per-dataset, per-sparsity Accuracy/Attack scatter plots from final-run metrics.

Input is the metrics_by_run.csv written by generate_barplots.py (it needs the
`sparsity` column). The no_pruning baseline is shown in every sparsity's figures.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator



def set_nice_ticks(axis, min_step: float = 0.05, widen: bool = False) -> None:
    """About 4-6 ticks at steps of 1, 2 or 5 x 10^k, never finer than `min_step`.

    Tick labels get just enough decimals for the step (0.05 -> 2, 0.1 -> 1, 1 -> 0).
    With widen=True, a narrow axis that would show fewer than two ticks is widened to
    the surrounding steps (e.g. Purchase TPR scatter: 0.05-0.15).
    """
    is_y = axis is axis.axes.yaxis
    low, high = axis.axes.get_ylim() if is_y else axis.axes.get_xlim()
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 5, 10], min_n_ticks=4).tick_values(low, high)
    step = max(min_step, float(ticks[1] - ticks[0]))
    if widen:
        visible = [t for t in MultipleLocator(step).tick_values(low, high) if low - 1e-12 <= t <= high + 1e-12]
        if len(visible) < 2:
            new_low = max(0.0, math.floor(round(low / step, 9)) * step)
            new_high = math.ceil(round(high / step, 9)) * step
            if new_high - new_low < 2 * step:
                new_high = new_low + 2 * step
            (axis.axes.set_ylim if is_y else axis.axes.set_xlim)(new_low, new_high)
    decimals = max(0, -math.floor(math.log10(step) + 1e-9))
    axis.set_major_locator(MultipleLocator(step))
    axis.set_major_formatter(FormatStrFormatter(f"%.{decimals}f"))


METHODS = [
    ("no_pruning", "No pruning", "baseline", "D"),
    ("lottery_ticket_no_rewind_l1_unstructured_wemem", "WeMem", "wemem", "*"),
    ("oneshot_l1_unstructured_ppb", "PPB", "ppb", "s"),
    ("oneshot_l1_unstructured_no_defense", "L1-unstruct-1-shot", "l1u", "o"),
    ("agp_l1_unstructured_no_defense", "L1-unstruct-iter", "l1u", "X"),
    ("lottery_ticket_l1_unstructured_no_defense", "L1-unstruct-lott", "l1u", "^"),
    ("oneshot_l1_structured_no_defense", "L1-struct-1-shot", "l1s", "o"),
    ("agp_l1_structured_no_defense", "L1-struct-iter", "l1s", "X"),
    ("lottery_ticket_l1_structured_no_defense", "L1-struct-lott", "l1s", "^"),
    ("oneshot_l2_structured_no_defense", "L2-struct-1-shot", "l2s", "o"),
    ("agp_l2_structured_no_defense", "L2-struct-iter", "l2s", "X"),
    ("lottery_ticket_l2_structured_no_defense", "L2-struct-lott", "l2s", "^"),
]

COLORS = {
    "baseline": "#D62828",  # red
    "wemem": "#D4A20B",  # dark yellow
    "ppb": "#F4A261",
    "l1u": "#264653",
    "l1s": "#2A9D8F",
    "l2s": "#8AB17D",
}

FAMILY_LABELS = {
    "baseline": "No pruning",
    "wemem": "WeMem",
    "ppb": "PPB",
    "l1u": "L1-unstruct",
    "l1s": "L1-struct",
    "l2s": "L2-struct",
}

PAIRINGS = [
    ("attack_auc", "Attack AUC (%)", "accuracy_vs_attack_auc"),
    ("attack_tpr", "TPR @ 0.1% FPR (%)", "accuracy_vs_tpr_at_0p1_fpr"),
]


BASELINE_METHOD = "no_pruning"
# Must match BASELINE_SPARSITY in generate_barplots.py.
BASELINE_SPARSITY = "none"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("pdf", "png"),
        default=["pdf"],
        help="Figure file formats (default: pdf). Add png for slides: --formats pdf png",
    )
    return parser.parse_args()


def sparsity_slug(sparsity: str) -> str:
    return "sparsity_" + sparsity.replace(".", "p")


def load_metrics(path: Path) -> dict[tuple[str, str, str, str], float]:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "sparsity" not in (reader.fieldnames or []):
            raise SystemExit(f"{path} has no 'sparsity' column: regenerate it with generate_barplots.py")
        for row in reader:
            try:
                value = float(row["run_last_percent"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                key = (row["dataset"], row["sparsity"], row["method"], row["metric"])
                grouped[key].append(value)
    return {key: sum(values) / len(values) for key, values in grouped.items()}


def padded_limits(values: list[float], minimum_span: float, lower_floor: float | None = None) -> tuple[float, float]:
    low, high = min(values), max(values)
    span = max(high - low, minimum_span)
    padding = span * 0.16
    lower, upper = low - padding, high + padding
    if lower_floor is not None:
        lower = max(lower_floor, lower)
    return lower, upper


def draw_plot(
    dataset: str,
    sparsity: str | None,
    y_metric: str,
    y_label: str,
    slug: str,
    metrics: dict[tuple[str, str, str, str], float],
    output: Path,
    formats: list[str],
) -> bool:
    """Plot one figure. sparsity=None draws the baseline alone (dataset without pruned runs)."""
    points = []
    for method, label, family, marker in METHODS:
        method_sparsity = BASELINE_SPARSITY if method == BASELINE_METHOD else sparsity
        accuracy = metrics.get((dataset, method_sparsity, method, "global_accuracy"))
        y_value = metrics.get((dataset, method_sparsity, method, y_metric))
        if accuracy is not None and y_value is not None:
            points.append((label, family, marker, accuracy, y_value))
    if not points:
        return False
    # With a sparsity, skip figures that would only show the baseline.
    if sparsity is not None and not any(family != "baseline" for _, family, _, _, _ in points):
        return False

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 35,
            "axes.labelsize": 50,
            "xtick.labelsize": 38,
            "ytick.labelsize": 38,
        }
    ):
        fig, ax = plt.subplots(figsize=(14.8, 10.0), facecolor="white")
        ax.set_facecolor("white")

        x_values = [point[3] for point in points]
        y_values = [point[4] for point in points]
        ax.set_xlim(*padded_limits(x_values, minimum_span=4.0, lower_floor=0.0))
        if y_metric == "attack_tpr":
            ax.set_ylim(*padded_limits(y_values, minimum_span=0.05, lower_floor=0.0))
            set_nice_ticks(ax.yaxis, widen=True)
        else:
            ax.set_ylim(*padded_limits(y_values, minimum_span=8.0, lower_floor=0.0))

        baseline = next((point for point in points if point[1] == "baseline"), None)
        if baseline is not None:
            no_defense_x, no_defense_y = baseline[3], baseline[4]
            _, x_max = ax.get_xlim()
            y_min, _ = ax.get_ylim()
            ax.fill_between(
                [no_defense_x, x_max],
                y_min,
                no_defense_y,
                color="#B8B8B8",
                alpha=0.28,
                linewidth=0,
                zorder=0,
            )
            ax.axvline(
                no_defense_x,
                color="#777777",
                linestyle=(0, (7, 6)),
                linewidth=2.2,
                zorder=1,
            )
            ax.axhline(
                no_defense_y,
                color="#777777",
                linestyle=(0, (7, 6)),
                linewidth=2.2,
                zorder=1,
            )

        for _, family, marker, accuracy, y_value in points:
            ax.scatter(
                accuracy,
                y_value,
                s=2700 if family == "wemem" else (900 if family == "baseline" else 820),
                marker=marker,
                facecolor=COLORS[family],
                edgecolor="white",
                linewidth=2.8,
                alpha=0.96,
                zorder=4,
            )

        ax.set_xlabel("Model accuracy (%)")
        ax.set_ylabel(y_label)
        ax.grid(False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#A6A6A6")
        ax.spines["bottom"].set_color("#A6A6A6")
        ax.tick_params(colors="#333333")

        fig.tight_layout()
        if sparsity is None:
            stem = output / f"{dataset}_{slug}"
        else:
            stem = output / f"{dataset}_{sparsity_slug(sparsity)}_{slug}"
        for fmt in formats:
            fig.savefig(stem.with_suffix(f".{fmt}"), dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return True


LEGEND_TOP = 0.75


def draw_shared_legend(output: Path, formats: list[str]) -> None:
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 31, "legend.fontsize": 31}):
        fig, ax = plt.subplots(figsize=(23.5, 2.35), facecolor="white")
        ax.set_facecolor("white")
        ax.axis("off")

        def marker_handle(marker: str, color: str, label: str, size: float = 22) -> Line2D:
            return Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="none",
                markersize=size,
                markerfacecolor=color,
                markeredgecolor="white",
                label=label,
            )

        # Left block: methods with their own colour and marker, shown as one
        # coloured marker each, on a single row centred vertically.
        single_handles = [
            marker_handle("D", COLORS["baseline"], FAMILY_LABELS["baseline"]),
            marker_handle("*", COLORS["wemem"], FAMILY_LABELS["wemem"], size=36),
            marker_handle("s", COLORS["ppb"], FAMILY_LABELS["ppb"]),
        ]
        # Both blocks are anchored at the same top edge with the same row height, so the
        # left row lines up with the colour row of the right block.
        single_legend = ax.legend(
            handles=single_handles,
            loc="upper left",
            bbox_to_anchor=(0.0, LEGEND_TOP),
            ncol=len(single_handles),
            frameon=False,
            handleheight=0.9,
            handletextpad=0.55,
            columnspacing=1.8,
            borderaxespad=0.0,
        )
        ax.add_artist(single_legend)

        # Right block: family colours (top row) with the pruning schedule
        # markers directly underneath (bottom row). Legend columns are filled
        # top to bottom, so handles alternate colour, marker, colour, marker...
        families = ("l1u", "l1s", "l2s")
        schedules = (("o", "1-shot"), ("X", "iter"), ("^", "lott"))
        grid_handles = []
        for family, (marker, label) in zip(families, schedules):
            grid_handles.append(
                Patch(facecolor=COLORS[family], edgecolor="none", label=FAMILY_LABELS[family])
            )
            grid_handles.append(marker_handle(marker, "#6B6B6B", label))

        # Place the right block just after the left one (margins must be final
        # before measuring the left block).
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        fig.canvas.draw()
        left_box = single_legend.get_window_extent().transformed(ax.transAxes.inverted())
        ax.legend(
            handles=grid_handles,
            loc="upper left",
            bbox_to_anchor=(left_box.x1 + 0.03, LEGEND_TOP),
            ncol=len(families),
            frameon=False,
            handlelength=1.7,
            handleheight=0.9,
            handletextpad=0.55,
            columnspacing=1.8,
            labelspacing=0.6,
            borderaxespad=0.0,
        )
        stem = output / "ZZ_scatter_legend"
        for fmt in formats:
            fig.savefig(
                stem.with_suffix(f".{fmt}"),
                dpi=300,
                bbox_inches="tight",
                pad_inches=0.03,
                facecolor="white",
            )
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(args.input_csv)
    datasets = sorted({dataset for dataset, _, _, _ in metrics})
    n_figures = 0
    for dataset in datasets:
        sparsities = sorted(
            {s for d, s, _, _ in metrics if d == dataset and s != BASELINE_SPARSITY},
            key=float,
        )
        # Temporary: a dataset with only the baseline (no pruned runs yet) still gets
        # baseline-only figures, without a sparsity in their name.
        for sparsity in sparsities or [None]:
            for y_metric, y_label, slug in PAIRINGS:
                n_figures += draw_plot(
                    dataset, sparsity, y_metric, y_label, slug, metrics, args.output, args.formats
                )
    draw_shared_legend(args.output, args.formats)
    print(f"Datasets: {len(datasets)}; figures: {n_figures}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
