"""
This module contains the functions for loading raw image datasets.
"""

import numpy as np
import pandas as pd
import os
import pickle
import torch
import torchvision


def load_CelebA_dataset(
    path: str,
    sensitive_attributes: list[str],
    **kwargs,
):

    ### data source: https://docs.pytorch.org/vision/0.17/generated/torchvision.datasets.CelebA.html

    attr_file_path = os.path.join(path, "list_attr_celeba.txt")
    df_attr = pd.read_csv(attr_file_path, sep=r"\s+", header=1)
    df_attr = df_attr.apply(lambda val: (val + 1) // 2)

    eval_partition_path = os.path.join(path, "list_eval_partition.txt")
    df_eval_partition = pd.read_csv(eval_partition_path, sep=r"\s+", index_col=0, names=["eval_partition"])

    df = pd.concat([df_attr, df_eval_partition], axis=1)
    df = df.reset_index(names="image_name")

    label = "Smiling"
    assert df[label].nunique() == 2

    df = df.rename(columns={"Young": "age", "Male": "gender"})
    for sensitive_attribute in sensitive_attributes:
        assert sensitive_attribute in df.columns
        assert df[sensitive_attribute].nunique() == 2

    bool_col = [label] + sensitive_attributes
    for bool_c in bool_col:
        df[bool_c] = df[bool_c].astype('boolean')

    img_dir =  os.path.join(path, "img_align_celeba")
    df["image_path"] = df["image_name"].apply(lambda val: os.path.join(img_dir, val))

    mask_train = df["eval_partition"] == 0
    X_train = df.loc[mask_train][["image_path"]+sensitive_attributes]
    y_train = df.loc[mask_train][[label]]
    X_test = df.loc[~mask_train][["image_path"]+sensitive_attributes]
    y_test = df.loc[~mask_train][[label]]

    return {"train": (X_train, y_train), "test": (X_test, y_test)}

def load_FairFace_dataset(
    path: str,
    sensitive_attributes: list[str],
    **kwargs,
):
    
    ### data source: https://github.com/dchen236/FairFace

    img_dir =  os.path.join(path, "fairface-img-margin025-trainval")
    train_data_path = os.path.join(path, "fairface_label_train.csv")
    test_data_path = os.path.join(path, "fairface_label_val.csv")

    data_dict = {}
    for set_name, data_path in [("train", train_data_path), ("test", test_data_path)]:

        df = pd.read_csv(data_path, header=0)

        label = "gender"
        df[label] = df[label].apply(lambda x: 1 if x == "Female" else 0)
        assert df[label].nunique() == 2

        for sensitive_attribute in sensitive_attributes:
            assert sensitive_attribute in df.columns
            if sensitive_attribute == "age":
                df[sensitive_attribute] = df[sensitive_attribute].apply(lambda x: True if x in ["40-49", "50-59", "60-69", "0-2"] else False)
            elif sensitive_attribute == "race":
                df[sensitive_attribute] = df[sensitive_attribute].apply(lambda x: True if x == "Middle Eastern" else False)
            assert df[sensitive_attribute].nunique() == 2

        bool_col = [label]
        df[bool_col] = df[bool_col].astype('boolean')

        df["image_path"] = df["file"].apply(lambda file: os.path.join(img_dir, file))

        X = df[["image_path"]+sensitive_attributes]
        y = df[[label]]
        data_dict[set_name] = (X, y)

    return data_dict

def load_CIFAR_10_dataset(path: str, **kwargs):
    file_names = [f"data_batch_{i}" for i in range(1, 6)]
    train_data_paths = [os.path.join(path, file_name) for file_name in file_names]

    train_data_dicts = [_unpickle(train_path) for train_path in train_data_paths]
    x_train = np.vstack([batch["data"] for batch in train_data_dicts])
    x_train = pd.DataFrame({"image_data": list(x_train)})
    x_train["image_data"] = x_train["image_data"].apply(lambda x: torch.from_numpy(x))
    y_train = []
    for batch in train_data_dicts:
        y_train.extend(batch["labels"])
    y_train = pd.DataFrame({"label": y_train}, dtype="int64")

    test_path = os.path.join(path, "test_batch")
    test_data_dict = _unpickle(test_path)
    x_test = pd.DataFrame({"image_data": list(test_data_dict["data"])})
    x_test["image_data"] = x_test["image_data"].apply(lambda x: torch.from_numpy(x))
    y_test = pd.DataFrame({"label": test_data_dict["labels"]}, dtype="int64")

    return {"train": (x_train, y_train), "test": (x_test, y_test)}

def load_EuroSAT_dataset(
    path: str,
    train_size: float,
    download: bool,
    train_subset_size: int | None,
    test_subset_size: int | None,
    split_strategy: str,
    **kwargs,
) -> dict:

    try:
        dataset = torchvision.datasets.EuroSAT(path, download=download)
    except Exception as exc:
        if not download:
            raise
        import ssl

        print(f"[EuroSAT] download failed. Retrying without SSL verification. Error: {exc}")
        ssl._create_default_https_context = ssl._create_unverified_context
        dataset = torchvision.datasets.EuroSAT(path, download=True)

    samples = getattr(dataset, "samples", None)
    if samples is None:
        samples = [(path_, target) for path_, target in zip(dataset._image_files, dataset.targets)]

    X = pd.DataFrame({"image_path": [sample_path for sample_path, _ in samples]})
    y = pd.DataFrame({"label": [int(label) for _, label in samples]})

    train_idx, test_idx = _train_test_indices(
        labels=y["label"].to_numpy(),
        train_size=float(train_size),
        strategy=split_strategy,
    )

    if train_subset_size is not None and train_subset_size > 0 and train_subset_size < len(train_idx):
        train_idx = np.random.choice(train_idx, size=int(train_subset_size), replace=False)
    if test_subset_size is not None and test_subset_size > 0 and test_subset_size < len(test_idx):
        test_idx = np.random.choice(test_idx, size=int(test_subset_size), replace=False)

    return {
        "train": (
            X.iloc[train_idx].reset_index(drop=True),
            y.iloc[train_idx].reset_index(drop=True),
        ),
        "test": (
            X.iloc[test_idx].reset_index(drop=True),
            y.iloc[test_idx].reset_index(drop=True),
        ),
    }

def _unpickle(file_path):
    with open(file_path, "rb") as fo:
        data_dict = pickle.load(fo, encoding="latin1")
    return data_dict

def _train_test_indices(labels: np.ndarray, train_size: float, strategy: str):
    if strategy == "torch_random_split":
        n_train = int(train_size * len(labels))
        indices = torch.randperm(len(labels)).numpy()
        return indices[:n_train], indices[n_train:]
    if strategy == "stratified":
        return _stratified_train_test_indices(labels, train_size=train_size)
    raise ValueError(f"Unknown EuroSAT split_strategy={strategy!r}.")

def _stratified_train_test_indices(labels: np.ndarray, train_size: float):
    train_indices = []
    test_indices = []
    for class_label in np.unique(labels):
        class_indices = np.where(labels == class_label)[0]
        np.random.shuffle(class_indices)
        n_train = int(train_size * len(class_indices))
        train_indices.extend(class_indices[:n_train].tolist())
        test_indices.extend(class_indices[n_train:].tolist())

    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
    return train_indices, test_indices
