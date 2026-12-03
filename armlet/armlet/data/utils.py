"""
This module contains the general data utilities.
"""

import os
import pandas as pd
import warnings

from sklearn.model_selection import train_test_split


def dataframe_stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.DataFrame,
    train_size: float | None = None,
    test_size: float | None = None,
):
    if test_size == 0.0:
            return X, None, y, None

    else:
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X,
                y,
                train_size=train_size,
                test_size=test_size,
                stratify=y,
            )
        except ValueError:
            warnings.warn(f"Stratified split failed. Falling back to random split.")
            X_tr, X_te, y_tr, y_te = train_test_split(
                X,
                y,
                train_size=train_size,
                test_size=test_size,
            )

        X_tr = X_tr.reset_index(drop=True)
        y_tr = y_tr.reset_index(drop=True)
        X_te = X_te.reset_index(drop=True)
        y_te = y_te.reset_index(drop=True)
        return X_tr, X_te, y_tr, y_te

def save_splitted_data_distribution(splitted_data, save_dir):
    df_dist = []
    for key, data in splitted_data.items():
        if "clients" in key:
            for sub_key, sub_data in data.items():
                n_samples = sub_data[1].shape[0] if sub_data != None else 0
                df_dist.append([key, sub_key, n_samples])
        else:
            n_samples = data[1].shape[0] if data != None else 0
            df_dist.append([key, "server", n_samples])
    df_dist = pd.DataFrame(df_dist, columns=["split", "source", "n_samples"])
    df_dist["perc_samples"] = df_dist.groupby("split", group_keys=False).apply(
        lambda df_group: df_group["n_samples"] / df_group["n_samples"].sum())
    df_dist = df_dist.sort_values("source")

    data_path = os.path.join(save_dir, "data_distribution.csv")
    df_dist.to_csv(data_path)
