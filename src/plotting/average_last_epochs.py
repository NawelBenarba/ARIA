#!/usr/bin/env python3
"""Average metrics over the last N epochs of each run and print LaTeX table rows.

For every (dataset, sparsity, method) run, each metric is averaged over the last
N recorded epochs of `perf_global` (in %). With several seeds, the per-run
averages are then averaged across seeds.

Output:
  * LaTeX rows ("50\\% & ... \\\\") per dataset and metric, with the columns in
    the same method order as the paper tables and figures ("--" when missing).
    The no_pruning baseline has no sparsity and is repeated in every row.
  * Optionally a CSV with all values (--output-csv).

Example:
  python src/plotting/average_last_epochs.py --input results --datasets FairFace
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

from generate_barplots import (
    BASELINE_METHOD,
    METHODS,
    SPARSITIES,
    iter_result_files,
    normalize_sparsity,
    parse_result_path,
    read_series,
    to_percent,
)

# Technique--strategy combinations that also exist as a "largest-magnitude" variant
# (e.g. oneshot_l1_unstructured_no_defense -> oneshot_l1_unstructured_largest_no_defense).
COMBINATIONS = [(method, label) for method, label, _, _ in METHODS if method.endswith("_no_defense")]


def largest_variant(method: str) -> str:
    return method.removesuffix("_no_defense") + "_largest_no_defense"


ALL_LABELS = {
    **{method: label for method, label, _, _ in METHODS},
    **{largest_variant(method): f"{label} (largest)" for method, label in COMBINATIONS},
}
ORDER = {method: index for index, method in enumerate(ALL_LABELS)}

# name -> (key in perf_global, label, decimals in the LaTeX rows)
METRICS = {
    "accuracy": ("accuracy", "Accuracy", 0),
    "tpr": ("attack_tpr_at_fpr", "TPR @ 0.1% FPR", 1),
    "auc": ("attack_auc", "Attack AUC", 0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="Results directory (e.g. results) or a ZIP of it.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets to include (default: all).")
    parser.add_argument("--last-n", type=int, default=5, help="Number of final epochs to average (default: 5).")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=list(METRICS),
        default=["accuracy", "tpr"],
        help="Metrics to report (default: accuracy tpr).",
    )
    parser.add_argument("--sparsities", nargs="+", default=list(SPARSITIES), help="Sparsity rows (default: %(default)s).")
    parser.add_argument(
        "--exclude",
        default=r"(^|/)n_rounds=",
        help="Regex on the relative result path; matching runs are skipped (default: %(default)r). '' disables.",
    )
    parser.add_argument("--output-csv", type=Path, default=None, help="Also write all values to this CSV.")
    parser.add_argument(
        "--magnitude-table",
        action="store_true",
        help="Print the smallest- vs largest-magnitude layout (Table 4): "
        "sparsity & No pruning & smallest & largest for each of the 9 technique--strategy combinations.",
    )
    return parser.parse_args()


def collect(args: argparse.Namespace) -> tuple[dict, list[str]]:
    """Return {(dataset, sparsity|None, method, metric): [per-run stats]} and warnings."""
    wanted_methods = set(ALL_LABELS)
    wanted_sparsities = {normalize_sparsity(value) for value in args.sparsities}
    exclude_re = re.compile(args.exclude) if args.exclude else None
    runs: dict[tuple, list[dict]] = defaultdict(list)
    warnings: list[str] = []
    seen: set[tuple] = set()

    for source, raw in iter_result_files(args.input):
        if exclude_re and exclude_re.search(source):
            continue
        parsed = parse_result_path(source)
        if not parsed:
            continue
        dataset, method, seed, sparsity = parsed
        if method not in wanted_methods or (args.datasets and dataset not in args.datasets):
            continue
        if method == BASELINE_METHOD:
            sparsity = None
        elif sparsity is None or sparsity not in wanted_sparsities:
            continue
        identity = (dataset, sparsity, method, seed)
        if identity in seen:
            warnings.append(f"Duplicate ignored: {source}")
            continue
        seen.add(identity)

        payload = json.loads(raw)
        for metric in args.metrics:
            series = read_series(payload, METRICS[metric][0])
            if not series:
                warnings.append(f"Missing {metric}: {source}")
                continue
            if len(series) < args.last_n:
                warnings.append(f"Only {len(series)} epochs (< {args.last_n}) for {metric}: {source}")
            window = series[-args.last_n:]
            values = to_percent([value for _, value in window])
            runs[(dataset, sparsity, method, metric)].append(
                {
                    "mean": statistics.mean(values),
                    "std_epochs": statistics.stdev(values) if len(values) > 1 else math.nan,
                    "epochs": f"{window[0][0]}-{window[-1][0]}",
                    "seed": seed,
                }
            )
    return runs, warnings


def summarize(runs: dict) -> dict[tuple, dict]:
    summary = {}
    for key, items in runs.items():
        means = [item["mean"] for item in items]
        summary[key] = {
            "mean_percent": statistics.mean(means),
            "std_between_seeds_percent": statistics.stdev(means) if len(means) > 1 else math.nan,
            "std_over_epochs_percent": statistics.mean(item["std_epochs"] for item in items),
            "n_runs": len(items),
            "epochs": ";".join(sorted({item["epochs"] for item in items})),
            "seeds": ";".join(sorted(item["seed"] for item in items)),
        }
    return summary


def table_columns(magnitude_table: bool) -> list[str]:
    """Methods in column order for the LaTeX rows."""
    if magnitude_table:
        # No pruning, then smallest / largest for each technique--strategy combination.
        columns = [BASELINE_METHOD]
        for method, _ in COMBINATIONS:
            columns += [method, largest_variant(method)]
        return columns
    return [method for method, _, _, _ in METHODS]


def print_latex(summary: dict, datasets: list[str], args: argparse.Namespace) -> None:
    columns = table_columns(args.magnitude_table)
    labels = " | ".join(ALL_LABELS[method] for method in columns)
    for dataset in datasets:
        for metric in args.metrics:
            _, metric_label, decimals = METRICS[metric]
            print(f"% {dataset}: {metric_label} (%), mean over the last {args.last_n} epochs")
            print(f"% columns: {labels}")
            for sparsity in sorted({normalize_sparsity(value) for value in args.sparsities}, key=float):
                cells = []
                for method in columns:
                    key = (dataset, None if method == BASELINE_METHOD else sparsity, method, metric)
                    row = summary.get(key)
                    cells.append(f"{row['mean_percent']:.{decimals}f}" if row else "--")
                print(f"            {float(sparsity) * 100:g}\\% & " + " & ".join(cells) + r" \\")
            print()


def write_csv(path: Path, summary: dict) -> None:
    fields = [
        "dataset",
        "sparsity",
        "method",
        "method_display",
        "metric",
        "mean_percent",
        "std_over_epochs_percent",
        "std_between_seeds_percent",
        "n_runs",
        "epochs",
        "seeds",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (dataset, sparsity, method, metric), row in sorted(
            summary.items(), key=lambda item: (item[0][0], item[0][3], float(item[0][1] or 0), ORDER[item[0][2]])
        ):
            out = {
                "dataset": dataset,
                "sparsity": sparsity or "none",
                "method": method,
                "method_display": ALL_LABELS[method],
                "metric": metric,
                **row,
            }
            for field in ("mean_percent", "std_over_epochs_percent", "std_between_seeds_percent"):
                out[field] = "" if math.isnan(out[field]) else f"{out[field]:.6f}"
            writer.writerow(out)


def main() -> None:
    args = parse_args()
    if args.last_n < 1:
        raise SystemExit("--last-n must be >= 1")
    runs, warnings = collect(args)
    summary = summarize(runs)
    datasets = sorted({key[0] for key in summary})
    for name in args.datasets or []:
        if name not in datasets:
            warnings.append(f"Requested dataset not found: {name}")

    print_latex(summary, datasets, args)
    if args.output_csv:
        write_csv(args.output_csv, summary)
        print(f"% CSV: {args.output_csv.resolve()}")
    for warning in warnings:
        print(f"% Warning: {warning}")


if __name__ == "__main__":
    main()
