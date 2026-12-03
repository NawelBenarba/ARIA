"""
This module contains the functions for saving data at a given step
of the data pipeline.
"""

import os
import yaml
import json
import torch


def save_data(
    data,
    data_cfg_dict: dict,
    mode: str,
    metrics: dict = {},
):

    save_dir = data_cfg_dict["saving"]["save_dir"]
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    if mode == "before_cleaning":
        subdir = "no_cleaning"
        if "cleaning" in data_cfg_dict.keys():
            del data_cfg_dict["cleaning"]
    elif mode == "after_cleaning":
        subdir = "{}_cleaning".format(data_cfg_dict["cleaning"]["name"])
    else:
        subdir = mode

    save_subdir = os.path.join(save_dir, subdir)
    if os.path.exists(save_subdir):
        print("Subdir \"{}\" already exists! Data is not saved!".format(save_subdir))
        return 0
    else:
        os.makedirs(save_subdir)

    for data_key, data_val in data.items():
        if data_val is not None:
            data_key_dir = os.path.join(save_subdir, data_key)
            os.mkdir(data_key_dir)

            if "clients" in data_key:
                for id_client, client_data in data_val.items():
                    if client_data is not None:
                        if mode == "after_processing":
                            save_tensors_to_pt(client_data, data_key_dir, prefix=id_client+"_")
                        else:
                            save_data_to_pkl(client_data, data_key_dir, prefix=id_client+"_")
    
            else:
                if mode == "after_processing":
                    save_tensors_to_pt(data_val, data_key_dir)
                else:
                    save_data_to_pkl(data_val, data_key_dir)

    data_cfg_dict["n_clients"] = len(data["clients_train"])

    data_config_path = os.path.join(save_subdir, "data_config.yaml")
    yaml.dump(data_cfg_dict, open(data_config_path, "w"))

    if len(metrics) > 0:
        data_cleaning_metrics_path = os.path.join(save_subdir, "data_cleaning_metrics.json")
        json.dump(metrics, open(data_cleaning_metrics_path, "w"), indent=4)

def save_data_to_pkl(data, path: str, prefix: str = ""):
    X, y = data
    X_path = os.path.join(path, "{}X.pkl".format(prefix))
    X.to_pickle(X_path)
    y_path = os.path.join(path, "{}y.pkl".format(prefix))
    y.to_pickle(y_path)

def save_tensors_to_pt(data, path: str, prefix: str = ""):
    if len(data) == 3:
        X, y, sa = data
        sa_path = os.path.join(path, "{}sa.pt".format(prefix))
        torch.save(sa, sa_path)
    else:
        X, y = data
    X_path = os.path.join(path, "{}X.pt".format(prefix))
    torch.save(X, X_path)
    y_path = os.path.join(path, "{}y.pt".format(prefix))
    torch.save(y, y_path)
