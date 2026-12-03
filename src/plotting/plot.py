import os
from typing import Any

import matplotlib
matplotlib.use("Agg")  # figures are saved to disk, not shown on screen
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import armlet.plot.basics_plot as armlet_basics_plot
from armlet.audit.load_metrics import load_df_multirun, preprocess_df_metrics, filter_and_aggregate_metrics
from armlet.plot.specific_plot import plot_metrics_per_FL_rounds, plot_bar_aggregated_metrics

# ARMLET's colours, reordered so that strong colours come first (affects this script only, not ARMLET)
armlet_basics_plot.COLORS = [
    "#2267FC", "#C40303", "#02AA2C", "#8906AA", "#F4A460", "#35C8E2",
    "#FA70EE", "#ECD266", "#00796B", "#283593", "#B47ECF", "#FF6347",   # dark teal and navy replace light green and light blue
    "#000000", "#8C564B", "#7F7F7F", "#BCBD22",   # extra: black, brown, grey, olive
]
# ARMLET's 12 markers + 4 extra, so that a figure can have up to 16 lines
armlet_basics_plot.MARKERS = ['o', '^', 's', 'x', 'd', 'P', 'h', 'v', 'p', '*', '<', '>',
                              'D', 'X', 'H', '8']

# Y-axis labels of the percentage metrics, drawn from 0 to 100 with a step of 10
PERCENTAGE_YLABELS = ["Accuracy (%)", "attack_auc"]


def main() -> Any:

    exp_dir = "./results"
    #exp_dir = "./outputs"

    metric_types = ["perf_global", "perf_locals", "perf_prefit", "perf_postfit", "comm_costs"]
    df = load_df_multirun(exp_dir, metric_types)
    df = preprocess_df_metrics(df)
    df["metric_cat"] = ""
    df["data_seed"] = "0"  # required by armlet's plotting code, but not part of the results/ folder names

    # Runs without a sparsity=/lambda= folder (e.g. no_pruning) get "none" instead of a missing value,
    # otherwise pandas silently drops them when grouping
    for col in ["sparsity", "lambda", "n_rounds"]:
        if col not in df.columns:
            df[col] = "none"
        df[col] = df[col].fillna("none")

    mask_perc_columns = df.apply(lambda x: x["metric_name"] in ["attack_auc"], axis=1)
    df.loc[mask_perc_columns, "metric_value"] = df.loc[mask_perc_columns, "metric_value"] * 100

    filter = {
        "metric_type": ["perf_global", "comm_costs"],
        "metric_name": ["accuracy", "loss", "attack_auc", "attack_tpr_at_fpr", "n_model_params_not_zero"],
        #"metric_name": ["accuracy", "attack_tpr_at_fpr"],
        "exp_seed": ["1", "5"],
        "sparsity": ["0.5", "none"],  # "none" = runs without a sparsity folder, e.g. no_pruning
        "dataset": ["CelebA"],
        # Uncomment one "method" line: with several, only the last one is used; with none, all methods are plotted
        
        # no_pruning
        "method": ["no_pruning"],

        #"method": ["no_pruning", "DGP"],

        # no_pruning + wemem
        #"method": ["no_pruning", "lottery_ticket_no_rewind_l1_unstructured_wemem"],
        
        # no_pruning + basic pruners
        #"method": ["no_pruning","oneshot_l1_unstructured_no_defense", "oneshot_l1_structured_no_defense", "oneshot_l2_structured_no_defense", "oneshot_slim_no_defense",
                    #"agp_l1_unstructured_no_defense", "agp_l1_structured_no_defense", "agp_l2_structured_no_defense", "agp_slim_no_defense",
                    #"lottery_ticket_l1_unstructured_no_defense", "lottery_ticket_l1_structured_no_defense", "lottery_ticket_l2_structured_no_defense", "lottery_ticket_slim_no_defense"],

        # no_pruning + basic pruners largest 
        #"method": ["oneshot_l1_unstructured_largest_no_defense", "oneshot_l1_structured_largest_no_defense", "oneshot_l2_structured_largest_no_defense",
                    #"agp_l1_unstructured_largest_no_defense", "agp_l1_structured_largest_no_defense", "agp_l2_structured_largest_no_defense",
                    #"lottery_ticket_l1_unstructured_largest_no_defense", "lottery_ticket_l1_structured_largest_no_defense", "lottery_ticket_l2_structured_largest_no_defense"],
             

        # oneshot pruners
        #"method": ["oneshot_l1_unstructured_no_defense", "oneshot_l1_structured_no_defense", "oneshot_l2_structured_no_defense", "oneshot_slim_no_defense"],
        
        # agp pruners
        #"method": ["agp_l1_unstructured_no_defense", "agp_l1_structured_no_defense", "agp_l2_structured_no_defense", "agp_slim_no_defense"],

        # lottery_ticket pruners
        #"method": ["lottery_ticket_l1_unstructured_no_defense", "lottery_ticket_l1_structured_no_defense", "lottery_ticket_l2_structured_no_defense", "lottery_ticket_slim_no_defense"],
        
        # no_pruning + basic pruners + wemem
        #"method": ["no_pruning","oneshot_l1_unstructured_no_defense", "oneshot_l1_structured_no_defense", "oneshot_l2_structured_no_defense", "oneshot_slim_no_defense",
                    #"agp_l1_unstructured_no_defense", "agp_l1_structured_no_defense", "agp_l2_structured_no_defense", "agp_slim_no_defense",
                    #"lottery_ticket_l1_unstructured_no_defense", "lottery_ticket_l1_structured_no_defense", "lottery_ticket_l2_structured_no_defense", "lottery_ticket_slim_no_defense", "lottery_ticket_no_rewind_l1_unstructured_wemem"],
        
        # ppb
        #"method": ["oneshot_l1_unstructured_ppb"],
        
        # no_pruning + ppb
        #"method": ["no_pruning", "oneshot_l1_unstructured_ppb"],
        
        # no_pruning + basic pruners + ppb
        #"method": ["no_pruning","oneshot_l1_unstructured_no_defense", "oneshot_l1_structured_no_defense", "oneshot_l2_structured_no_defense", "oneshot_slim_no_defense",
                    #"agp_l1_unstructured_no_defense", "agp_l1_structured_no_defense", "agp_l2_structured_no_defense", "agp_slim_no_defense",
                    #"lottery_ticket_l1_unstructured_no_defense", "lottery_ticket_l1_structured_no_defense", "lottery_ticket_l2_structured_no_defense", "lottery_ticket_slim_no_defense", "oneshot_l1_unstructured_ppb"],
        
        #"method": ["no_pruning", "DGP"],
        #"method": ["no_pruning", "lottery_ticket_no_rewind_l1_unstructured_wemem"],
        #"method": ["no_pruning", "agp_slim_no_defense", "lottery_ticket_slim_no_defense", "oneshot_slim_no_defense"],
        #"method": ["agp_l1_unstructured_no_defense", "lottery_ticket_l1_unstructured_no_defense", "oneshot_l1_unstructured_no_defense"],
        #"scenario": ["FL"],
        "scenario": ["ML"],
    }
    for key, val in filter.items():
        df = df[df[key].isin(val)]

    #print(df["source"].unique())
    df = df.drop(columns=["source"])

    group_by = ["method"]
    x_bar_groups = []

    for (dataset, scenario), df_run in df.groupby(["dataset", "scenario"]):
        # Save folder mirrors results/: plots/<dataset>/armlet/scenario=<scenario>/sparsity=<sparsity>/
        sparsities = sorted(s for s in df_run["sparsity"].unique() if s != "none") or ["none"]
        # save_dir = os.path.join("plots", dataset, "armlet", f"scenario={scenario}", f"sparsity={'+'.join(sparsities)}")
        save_dir = os.path.join("plots_armlet", dataset, "armlet", f"scenario={scenario}", f"sparsity={'+'.join(sparsities)}")
        os.makedirs(save_dir, exist_ok=True)

        # sparsity/lambda go in the legend when they vary, otherwise armlet draws them as separate figures
        legend_cols = list(group_by) + [col for col in ["sparsity", "lambda"] if df_run[col].nunique() > 1]
        plot_metrics_per_FL_rounds(df_run, legend_cols)

        if not plt.get_fignums():
            print(f"No figure drawn for {dataset} / scenario={scenario}: nothing saved")
            continue

        for ax in plt.gcf().axes:
            if ax.get_ylabel() in PERCENTAGE_YLABELS:
                ax.set_ylim(0, 105)
                ax.yaxis.set_major_locator(MultipleLocator(10))

        # Name the file after the plotted methods, so that another selection does not overwrite it
        methods = sorted(df_run["method"].unique())
        file_name = "+".join(methods)
        if len(file_name) > 200:  # too long for a file name
            file_name = f"{len(methods)}_methods"
        save_path = os.path.join(save_dir, f"{file_name}.png")
        plt.gcf().savefig(save_path, bbox_inches="tight")
        plt.close("all")
        print(f"Saved {save_path}")
    return

    group_by_columns = [col for col in df.columns if col not in ["round", "metric_value"]]
    df_agg = filter_and_aggregate_metrics(df, group_by_columns, agg_func="mean", last_n_rounds=10)

    plot_bar_aggregated_metrics(df_agg, x_bar_groups, group_by)


if __name__ == "__main__":
    main()
