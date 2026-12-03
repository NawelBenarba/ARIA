"""
This module contains the functions for loading data dynamically (not from raw format).
"""

import pandas as pd
import os
import yaml
import torch


def load_data_from_folder(
    data_cfg_dict: dict,
    n_clients: int
):

    load_dir = data_cfg_dict["loading"]["load_dir"]
    assert os.path.exists(load_dir)

    is_processed_data = ("is_processed_data" in data_cfg_dict["loading"].keys()) and data_cfg_dict["loading"]["is_processed_data"]
    del data_cfg_dict["loading"]
    if "saving" in data_cfg_dict.keys(): 
        del data_cfg_dict["saving"]

    with open(os.path.join(load_dir, "data_config.yaml"), 'r') as file:
        saved_data_cfg_dict = yaml.safe_load(file)
    
    if "loading" in saved_data_cfg_dict.keys(): 
        del saved_data_cfg_dict["loading"]
    del saved_data_cfg_dict["saving"]

    if os.path.exists(os.path.join(load_dir, "data_cleaning_metrics.json")):
        is_data_cleaned = True
    else:
        is_data_cleaned = False
        if "cleaning" in data_cfg_dict.keys():
            del data_cfg_dict["cleaning"]
            del saved_data_cfg_dict["cleaning"]

    # Verify if the saved data have the same config
    data_cfg_dict["n_clients"] = n_clients
    assert data_cfg_dict == saved_data_cfg_dict

    data_keys = [name for name in os.listdir(load_dir) if os.path.isdir(os.path.join(load_dir, name))]
    data = init_data(n_clients)

    need_shadow_data = any(["shadow" in data_key for data_key in data_keys])
    if need_shadow_data:
        shadow_data = init_data(n_clients, prefix="shadow_")
        data.update(shadow_data)

    for data_key in data_keys:
        data_key_dir = os.path.join(load_dir, data_key)

        if "clients" in data_key:
            for id_client in range(n_clients):
                id_client = "client_{}".format(id_client)
                if is_processed_data:
                    data[data_key][id_client] = load_pt_data(data_key_dir, prefix=id_client+"_")
                else:
                    data[data_key][id_client] = load_pkl_data(data_key_dir, prefix=id_client+"_")

        else:
            if is_processed_data:
                data[data_key] = load_pt_data(data_key_dir)
            else:
                data[data_key] = load_pkl_data(data_key_dir)

    return data, is_data_cleaned

def init_data(n_clients, prefix=""):
    data = {}
    data["{}clients_train".format(prefix)] = {"client_{}".format(id_client): None for id_client in range(n_clients)}
    data["{}clients_test".format(prefix)] = {"client_{}".format(id_client): None for id_client in range(n_clients)}
    data["{}clients_val".format(prefix)] = {"client_{}".format(id_client): None for id_client in range(n_clients)}
    data["{}server_test".format(prefix)] = None
    data["{}server_val".format(prefix)] = None
    return data

def load_pkl_data(path: str, prefix: str = ""):
    X_path = os.path.join(path, "{}X.pkl".format(prefix))
    X = pd.read_pickle(X_path)
    y_path = os.path.join(path, "{}y.pkl".format(prefix))
    y = pd.read_pickle(y_path)
    return (X, y)

def load_pt_data(path: str, prefix: str = ""):
    X_path = os.path.join(path, "{}X.pt".format(prefix))
    X = torch.load(X_path, weights_only=True)
    y_path = os.path.join(path, "{}y.pt".format(prefix))
    y = torch.load(y_path, weights_only=True)
    sa_path = os.path.join(path, "{}sa.pt".format(prefix))
    if os.path.exists(sa_path):
        sa = torch.load(sa_path, weights_only=True)
        data = (X, y, sa)
    else:
        data = (X, y)
    return data
