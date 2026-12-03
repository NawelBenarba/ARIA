from armlet.audit.load_metrics import load_df_run
import argparse
import matplotlib.pyplot as plt
import pathlib
import os
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_df_multirun(exp_dir: str, metric_types: list[str]):

    json_metrics_paths = []
    for root, dirs, files in os.walk(exp_dir):
        for file in files:
            if file.endswith("results.json"):
                json_metrics_paths.append(os.path.join(root, file))

    if not json_metrics_paths:
        raise FileNotFoundError(f"No results.json found under {exp_dir}")

    df = []
    for path in json_metrics_paths:
        df_run = load_df_run(path, metric_types)
        pars = path.split(exp_dir)[1].replace(os.path.sep, ",").split(",")[1:-1]
        pars = {
            par.split("=")[0]: par.split("=")[1]
            for par in pars
            if len(par.split("=")) > 1
        }
        for key, val in pars.items():
            df_run[key] = val
        df.append(df_run)
    df = pd.concat(df, axis=0, ignore_index=True)
    return df


def plot_convergence(df: pd.DataFrame, title: str, out_path: pathlib.Path):
    df = df.assign(round=df["round"].astype(int))

    fig, axs = plt.subplots(2, sharex=True)
    for (method, exp_seed), group_df in df.groupby(["method", "exp_seed"]):
        label = f"method: {method} / exp_seed: {exp_seed}"
        for ax, metric in zip(axs, ["accuracy", "loss"]):
            data = group_df[group_df["metric_name"] == metric].sort_values("round")
            ax.plot(data["round"], data["metric_value"], label=label)

    axs[0].set_title(title)
    axs[0].set_ylabel("accuracy")
    axs[1].set_ylabel("loss")
    axs[1].set_xlabel("round")
    axs[0].legend(fontsize="small")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot convergence per dataset and scenario.")
    parser.add_argument("--datasets", nargs="+", default=["CIFAR_10", "CelebA"])
    parser.add_argument("--scenario", nargs="+", default=["ML", "FL"], choices=["ML", "FL"])
    parser.add_argument("--results-dir", type=pathlib.Path, default=REPO_ROOT / "results")
    parser.add_argument("--plots-dir", type=pathlib.Path, default=REPO_ROOT / "plots")
    args = parser.parse_args()

    for dataset in args.datasets:
        for scenario in args.scenario:
            exp_dir = args.results_dir / f"dataset={dataset}" / f"scenario={scenario}"
            df = load_df_multirun(str(exp_dir), ["perf_global"])
            plot_convergence(
                df,
                title=f"{dataset} ({scenario})",
                out_path=args.plots_dir / dataset / f"scenario={scenario}" / "convergence.png",
            )


if __name__ == "__main__":
    main()
