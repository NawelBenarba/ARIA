#!/usr/bin/env python3
"""Create accuracy and attack ROC-AUC bar plots, one figure set per dataset and sparsity.

Results are read from a results directory (e.g. outputs_g5k/) or a ZIP of it.
The no_pruning baseline has no sparsity and is shown in every sparsity's figures.

Each run's value is the mean of its last LAST_N_EPOCHS recorded epochs (the final
fine-tuning epochs for pruned models, the final training epochs for no_pruning).
In metrics_by_run.csv this mean is stored in the `run_last_percent` column, and
`rounds_retained` lists the epochs that were averaged.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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


# Exact order requested for the paper figures.
METHODS = [
    ("no_pruning", "No pruning", "baseline", ""),
    ("lottery_ticket_no_rewind_l1_unstructured_wemem", "WeMem", "wemem", ""),
    ("oneshot_l1_unstructured_ppb", "PPB", "ppb", ""),
    ("oneshot_l1_unstructured_no_defense", "L1-unstruct-1-shot", "l1u", ""),
    ("agp_l1_unstructured_no_defense", "L1-unstruct-iter", "l1u", "//"),
    ("lottery_ticket_l1_unstructured_no_defense", "L1-unstruct-lott", "l1u", ".."),
    ("oneshot_l1_structured_no_defense", "L1-struct-1-shot", "l1s", ""),
    ("agp_l1_structured_no_defense", "L1-struct-iter", "l1s", "//"),
    ("lottery_ticket_l1_structured_no_defense", "L1-struct-lott", "l1s", ".."),
    ("oneshot_l2_structured_no_defense", "L2-struct-1-shot", "l2s", ""),
    ("agp_l2_structured_no_defense", "L2-struct-iter", "l2s", "//"),
    ("lottery_ticket_l2_structured_no_defense", "L2-struct-lott", "l2s", ".."),
]

# Nature-inspired palette, paired with patterns for redundant encoding.
COLORS = {
    "baseline": "#E76F51",  # coral
    "wemem": "#E9C46A",     # sand yellow
    "ppb": "#F4A261",       # peach orange
    "l1u": "#264653",       # deep petrol blue
    "l1s": "#2A9D8F",       # turquoise
    "l2s": "#8AB17D",       # sage green
}

METRICS = {
    "global_accuracy": ("accuracy", "Model accuracy (%)", "accuracy"),
    "attack_auc": ("attack_auc", "Attack AUC (%)", "attack_auc"),
    "attack_tpr": (
        "attack_tpr_at_fpr",
        "TPR @ 0.1% FPR (%)",
        "tpr_at_0p1_fpr",
    ),
}

SEPARATORS_AFTER = (0, 2, 5, 8)

SPARSITIES = ("0.5", "0.6", "0.7", "0.8", "0.9")
BASELINE_METHOD = "no_pruning"
# Sparsity value stored for the baseline, which is shared by all sparsities.
BASELINE_SPARSITY = "none"
# Each run's metrics are averaged over its last N recorded epochs.
LAST_N_EPOCHS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        "--input-zip",
        dest="input",
        required=True,
        type=Path,
        help="Results directory (e.g. outputs_g5k) or a ZIP of it.",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("pdf", "png"),
        default=["pdf"],
        help="Figure file formats (default: pdf). Add png for slides: --formats pdf png",
    )
    parser.add_argument(
        "--tpr-decimals",
        type=int,
        default=1,
        help="Decimals for the TPR bar labels; each TPR bar is drawn at this rounded value (default: 1).",
    )
    parser.add_argument(
        "--accuracy-ymin",
        nargs="+",
        default=[],
        metavar="DATASET=VALUE",
        help="Start the accuracy y-axis at VALUE %% for DATASET instead of 0, "
        "e.g. --accuracy-ymin FairFace=60 Purchase=40",
    )
    parser.add_argument(
        "--sparsities",
        nargs="+",
        default=list(SPARSITIES),
        help="Sparsity levels to plot (default: %(default)s). Missing ones are skipped.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to plot, as named after dataset= in the folders (default: all).",
    )
    parser.add_argument(
        "--exclude",
        default=r"(^|/)n_rounds=",
        help="Regex on the relative result path; matching runs are skipped "
        "(default: %(default)r). Pass '' to disable.",
    )
    return parser.parse_args()


def normalize_sparsity(text: str) -> str:
    return f"{float(text):g}"


def sparsity_slug(sparsity: str) -> str:
    # No dots in file names, so the figures can be used directly in LaTeX.
    return "sparsity_" + sparsity.replace(".", "p")


def parse_result_path(path: str) -> tuple[str, str, str, str | None] | None:
    parts = PurePosixPath(path).parts
    if not path.endswith("results.json"):
        return None

    def field(name: str) -> str | None:
        return next((part.split("=", 1)[1] for part in parts if part.startswith(f"{name}=")), None)

    dataset, method, seed = field("dataset"), field("method"), field("exp_seed")
    sparsity = field("sparsity")
    if dataset and method and seed:
        return dataset, method, seed, normalize_sparsity(sparsity) if sparsity else None
    return None


def iter_result_files(source: Path):
    """Yield (relative_path, json_bytes) for every results.json in a directory or a ZIP."""
    if source.is_dir():
        for path in sorted(source.rglob("results.json")):
            yield path.relative_to(source).as_posix(), path.read_bytes()
    else:
        with ZipFile(source) as archive:
            for name in archive.namelist():
                if name.endswith("/results.json"):
                    yield name, archive.read(name)


def read_series(payload: dict, metric_key: str) -> list[tuple[int, float]]:
    series: list[tuple[int, float]] = []
    for round_text, values in payload.get("perf_global", {}).items():
        if not isinstance(values, dict) or metric_key not in values:
            continue
        try:
            round_number = int(round_text)
            value = float(values[metric_key])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            series.append((round_number, value))
    return sorted(series)


def to_percent(values: list[float]) -> list[float]:
    if values and max(abs(value) for value in values) <= 1.5:
        return [100.0 * value for value in values]
    return values


def load_results(
    source_path: Path, sparsities: list[str], exclude: str, datasets: list[str] | None = None
) -> tuple[list[dict[str, object]], list[str]]:
    wanted = {method for method, _, _, _ in METHODS}
    wanted_sparsities = {normalize_sparsity(value) for value in sparsities}
    exclude_re = re.compile(exclude) if exclude else None
    rows: list[dict[str, object]] = []
    warnings: list[str] = []
    seen: set[tuple[str, str, str, str, str]] = set()

    for source, raw in iter_result_files(source_path):
        if exclude_re and exclude_re.search(source):
            continue
        parsed = parse_result_path(source)
        if not parsed:
            continue
        dataset, method, seed, sparsity = parsed
        if method not in wanted or (datasets and dataset not in datasets):
            continue
        if method == BASELINE_METHOD:
            sparsity = BASELINE_SPARSITY
        elif sparsity is None:
            warnings.append(f"No sparsity= in path, skipped: {source}")
            continue
        elif sparsity not in wanted_sparsities:
            continue
        payload = json.loads(raw)
        for metric, (metric_key, _, _) in METRICS.items():
            identity = (dataset, sparsity, method, seed, metric)
            if identity in seen:
                warnings.append(f"Duplicate ignored: {identity} ({source})")
                continue
            seen.add(identity)
            series = read_series(payload, metric_key)
            # Each run contributes the mean of its last LAST_N_EPOCHS epochs.
            selected = series[-LAST_N_EPOCHS:]
            if selected and len(selected) < LAST_N_EPOCHS:
                warnings.append(f"Only {len(selected)} epochs (< {LAST_N_EPOCHS}): {identity} ({source})")
            if not selected:
                warnings.append(f"Missing metric: {identity} ({source})")
                continue
            values = to_percent([value for _, value in selected])
            rows.append(
                {
                    "dataset": dataset,
                    "sparsity": sparsity,
                    "method": method,
                    "seed": seed,
                    "metric": metric,
                    "run_last_percent": float(np.mean(values)),
                    "n_values_used": len(values),
                    "rounds_retained": ";".join(str(round_number) for round_number, _ in selected),
                    "values_percent_retained": ";".join(f"{value:.6f}" for value in values),
                    "source_file": source,
                }
            )
    return rows, warnings


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        key = (str(row["dataset"]), str(row["sparsity"]), str(row["method"]), str(row["metric"]))
        grouped[key].append(float(row["run_last_percent"]))
    summary: list[dict[str, object]] = []
    labels = {method: label for method, label, _, _ in METHODS}
    for (dataset, sparsity, method, metric), values in sorted(grouped.items()):
        std = float(np.std(values, ddof=1)) if len(values) > 1 else math.nan
        summary.append(
            {
                "dataset": dataset,
                "sparsity": sparsity,
                "method": method,
                "method_display": labels[method],
                "metric": metric,
                "mean_percent": float(np.mean(values)),
                "std_between_runs_percent": std,
                "n_runs": len(values),
            }
        )
    return summary


def plot_dataset_metric(
    dataset: str,
    sparsity: str | None,
    metric: str,
    summary: list[dict[str, object]],
    output: Path,
    formats: list[str],
    y_min: float = 0.0,
    tpr_decimals: int = 1,
) -> bool:
    """Plot one figure. sparsity=None draws the baseline alone (dataset without pruned runs).

    y_min is where the y-axis starts for percentage metrics (accuracy, attack AUC).
    """
    _, ylabel, output_slug = METRICS[metric]
    by_method = {
        str(row["method"]): row
        for row in summary
        if row["dataset"] == dataset
        and row["metric"] == metric
        and row["sparsity"] in (sparsity, BASELINE_SPARSITY)
    }
    available = [item for item in METHODS if item[0] in by_method]
    if not available:
        return False
    # With a sparsity, skip figures that would only show the baseline.
    if sparsity is not None and not any(method != BASELINE_METHOD for method, _, _, _ in available):
        return False

    labels = [label for _, label, _, _ in available]
    means = np.array([float(by_method[method]["mean_percent"]) for method, _, _, _ in available])
    stds = np.array(
        [
            0.0
            if math.isnan(float(by_method[method]["std_between_runs_percent"]))
            else float(by_method[method]["std_between_runs_percent"])
            for method, _, _, _ in available
        ]
    )
    if metric == "attack_tpr":
        # Draw each TPR bar at the rounded value printed above it, so bars with the
        # same label have the same height and a value shown as 0.0 has no bar.
        means = np.array([float(f"{mean:.{tpr_decimals}f}") for mean in means])
    colors = [COLORS[family] for _, _, family, _ in available]
    hatches = [hatch for _, _, _, hatch in available]
    x = np.arange(len(available))

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 28,
            "axes.labelsize": 40,
            "xtick.labelsize": 26,
            "ytick.labelsize": 32,
            "hatch.linewidth": 1.45,
        }
    ):
        fig, ax = plt.subplots(figsize=(22.0, 11.0), facecolor="white")
        ax.set_facecolor("white")
        bars = ax.bar(
            x,
            means,
            yerr=stds if np.any(stds) else None,
            width=0.72,
            color=colors,
            edgecolor=(1.0, 1.0, 1.0, 0.82),
            linewidth=1.15,
            capsize=4,
            error_kw={"elinewidth": 1.15, "capthick": 1.15, "ecolor": "#333333"},
            zorder=3,
        )
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)

        if metric == "attack_tpr":
            upper = max(float(np.max(means + stds)) * 1.30, 0.01)
            ax.set_ylim(0, upper)
            set_nice_ticks(ax.yaxis)
        else:
            ax.set_ylim(y_min, 100)
            ax.set_yticks(np.arange(y_min, 101, 10))
            hidden = [label for label, mean in zip(labels, means) if mean < y_min]
            if hidden:
                print(
                    f"Warning: {dataset} {metric}: y-axis starts at {y_min:g}%, "
                    f"so these bars are hidden: {', '.join(hidden)}"
                )
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels, rotation=34, ha="right")
        ax.grid(False)
        for after in SEPARATORS_AFTER:
            if after < len(available) - 1:
                ax.axvline(
                    after + 0.5,
                    color="#9A9A9A",
                    linestyle=(0, (4, 4)),
                    linewidth=1.0,
                    alpha=0.85,
                    zorder=1,
                )
        for bar, mean, std in zip(bars, means, stds):
            if metric == "attack_tpr":
                label_y = mean + std + upper * 0.025
            else:
                label_y = min(99.0, mean + std + 1.0)
            if metric == "attack_tpr":
                label = f"{mean:.{tpr_decimals}f}"
            else:
                # Keep one decimal for values that would otherwise appear as zero.
                label = f"{mean:.1f}" if abs(mean) < 0.5 else f"{mean:.0f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                label,
                ha="center",
                va="bottom",
                fontsize=27,
                color="#262626",
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#A6A6A6")
        ax.spines["bottom"].set_color("#A6A6A6")
        ax.tick_params(colors="#333333")
        fig.tight_layout()
        if sparsity is None:
            stem = output / f"{dataset}_{output_slug}"
        else:
            stem = output / f"{dataset}_{sparsity_slug(sparsity)}_{output_slug}"
        for fmt in formats:
            fig.savefig(stem.with_suffix(f".{fmt}"), dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return True


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            cleaned = dict(row)
            for field in ("run_last_percent", "mean_percent", "std_between_runs_percent"):
                if field in cleaned and isinstance(cleaned[field], float):
                    cleaned[field] = "" if math.isnan(cleaned[field]) else f"{cleaned[field]:.6f}"
            writer.writerow(cleaned)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    accuracy_ymin: dict[str, float] = {}
    for item in args.accuracy_ymin:
        name, sep, value = item.partition("=")
        try:
            accuracy_ymin[name] = float(value)
        except ValueError:
            sep = ""
        if not sep or not 0 <= accuracy_ymin[name] < 100:
            raise SystemExit(f"--accuracy-ymin: expected DATASET=VALUE with 0 <= VALUE < 100, got {item!r}")
    detail, warnings = load_results(args.input, args.sparsities, args.exclude, args.datasets)
    if args.datasets:
        found = {str(row["dataset"]) for row in detail}
        for name in args.datasets:
            if name not in found:
                warnings.append(f"Requested dataset not found: {name}")
                print(f"Warning: no results for dataset '{name}'")
    summary = aggregate(detail)
    datasets = sorted({str(row["dataset"]) for row in detail})
    n_figures = 0
    plotted: list[str] = []
    for dataset in datasets:
        sparsities = sorted(
            {
                str(row["sparsity"])
                for row in detail
                if row["dataset"] == dataset and row["sparsity"] != BASELINE_SPARSITY
            },
            key=float,
        )
        # Temporary: a dataset with only the baseline (no pruned runs yet) still gets
        # baseline-only figures, without a sparsity in their name.
        for sparsity in sparsities or [None]:
            drawn = [
                plot_dataset_metric(
                    dataset,
                    sparsity,
                    metric,
                    summary,
                    args.output,
                    args.formats,
                    accuracy_ymin.get(dataset, 0.0) if metric == "global_accuracy" else 0.0,
                    args.tpr_decimals,
                )
                for metric in METRICS
            ]
            if any(drawn):
                plotted.append(f"{dataset}@{sparsity or 'baseline only'}")
            n_figures += sum(drawn)

    write_csv(
        args.output / "metrics_by_run.csv",
        detail,
        [
            "dataset",
            "sparsity",
            "method",
            "seed",
            "metric",
            "run_last_percent",
            "n_values_used",
            "rounds_retained",
            "values_percent_retained",
            "source_file",
        ],
    )
    write_csv(
        args.output / "metrics_summary.csv",
        summary,
        [
            "dataset",
            "sparsity",
            "method",
            "method_display",
            "metric",
            "mean_percent",
            "std_between_runs_percent",
            "n_runs",
        ],
    )
    (args.output / "warnings.txt").write_text(
        "\n".join(warnings) + ("\n" if warnings else "No warnings.\n"), encoding="utf-8"
    )
    print(f"Datasets: {len(datasets)}; run-metric rows: {len(detail)}; warnings: {len(warnings)}")
    print(f"Figures: {n_figures} for {', '.join(plotted) or 'nothing'}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()
