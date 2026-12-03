"""
ARIA Defense — WeMeM (SWMR: Sliding Window + Memorization-based Regularization)
==============================================================================
Implements SWMR, the best defense of WeMeM (Shang et al., NDSS 2025), applied to the
fine-tuning that follows each pruning step.

Workflow:
  1. Initialization (once per run, in AriaDefenseClient.__init__): keeps the client's
     training samples in their original order (row i = sample i), reads the mem-score CSV
     produced by wemem_memscore.py, checks that its rows are the same samples (checksums),
     and ranks the samples of each class from high to low mem-score.
  2. Sliding window (each epoch): from each class c, takes the samples ranked
     [e * s_c, e * s_c + w_c), with w_c = width_ratio * n_c and s_c = floor(n_c / t) * stride_factor,
     t being the fine-tuning epochs per pruning step. `epoch` restarts at 0 at each pruning
     step, so the window restarts from the riskiest samples.
  3. Adaptive L2 (each epoch): the window's high-risk samples (mem-score >= tau) are trained
     first with weight decay lambda_r, then the others with lambda_g.

Works with both kinds of training loader: FastDataLoader (tabular, image), which holds the
samples as tensors, and torch's DataLoader over a lazy dataset (audio), which reads them on demand.

Reference: WeMeM paper, Sections 3.2 and 3.3; https://github.com/CactiLab/WeMeM
"""

import copy
from collections.abc import Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fluke.data import FastDataLoader
from torch.utils.data import DataLoader, Subset

from src.defense.ML import no_defense


def sample_labels(train_set: FastDataLoader | DataLoader) -> torch.Tensor:
    """Class of each sample, in the training set's order."""
    if isinstance(train_set, FastDataLoader):
        y = train_set.tensors[1]
        return y.reshape(len(y), -1)[:, 0].long()
    return torch.tensor(train_set.dataset.labels, dtype=torch.long)


def ordered_inputs(train_set: FastDataLoader | DataLoader, batch_size: int) -> Iterator[torch.Tensor]:
    """The inputs of the training set in its order, batch by batch, as the model receives them."""
    if isinstance(train_set, FastDataLoader):
        X = train_set.tensors[0]
        for start in range(0, len(X), batch_size):
            inputs = X[start:start + batch_size]
            yield inputs if train_set.transforms is None else train_set.transforms(inputs)
    else:
        loader = DataLoader(
            train_set.dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=train_set.collate_fn,
            num_workers=train_set.num_workers,
            pin_memory=train_set.pin_memory,
        )
        for batch in loader:
            yield batch[0]


def subset_loader(train_set: FastDataLoader | DataLoader, indices: np.ndarray | torch.Tensor):
    """A shuffled loader over the samples of train_set at `indices`."""
    if isinstance(train_set, FastDataLoader):
        return FastDataLoader(
            train_set.tensors[0][indices],
            train_set.tensors[1][indices],
            num_labels=train_set.num_labels,
            batch_size=train_set.batch_size,
            shuffle=True,
            transforms=train_set.transforms,
            skip_singleton=True,  # subset sizes vary per epoch: a last batch of 1 would crash BatchNorm
        )
    return DataLoader(
        Subset(train_set.dataset, indices.tolist()),
        batch_size=train_set.batch_size,
        shuffle=True,
        collate_fn=train_set.collate_fn,
        num_workers=train_set.num_workers,
        pin_memory=train_set.pin_memory,
    )


def checksums(train_set: FastDataLoader | DataLoader) -> np.ndarray:
    """Sum of each sample's features: identifies a sample without storing an id with it."""
    sums = [
        inputs.reshape(len(inputs), -1).double().sum(dim=1).cpu()
        for inputs in ordered_inputs(train_set, train_set.batch_size)
    ]
    return torch.cat(sums).numpy()


def init_state(train_set: FastDataLoader | DataLoader, cfg) -> dict:
    """
    Build the per-run state from the client's training set, before anything iterates it.
    The copy keeps the order in which wemem_memscore.py scored the samples: FastDataLoader
    shuffles by rebinding `tensors` to permuted copies on the loader being iterated (never
    this one), and torch's DataLoader only shuffles indices, leaving its dataset untouched.
    """
    train_set = copy.copy(train_set)
    labels = sample_labels(train_set)

    df = pd.read_csv(cfg.memscore_file)
    if len(df) != len(labels):
        raise ValueError(
            f"[WeMeM] {cfg.memscore_file} has {len(df)} rows but the training set has {len(labels)} samples."
        )
    mismatch = ~np.isclose(df["checksum"].to_numpy(), checksums(train_set), rtol=1e-6, atol=1e-6)
    if mismatch.any():
        raise ValueError(
            f"[WeMeM] {cfg.memscore_file} does not match the training set ({mismatch.sum()} rows differ, "
            f"first at row {np.argmax(mismatch)}). Recompute the mem-scores with wemem_memscore.py."
        )

    scores = torch.tensor(df["mem_score"].to_numpy(), dtype=torch.float64)
    ranked_by_class = []
    for c in labels.unique():
        class_idx = (labels == c).nonzero().squeeze(1)
        order = torch.argsort(scores[class_idx], descending=True, stable=True)
        ranked_by_class.append(class_idx[order])

    print(
        f"[WeMeM] Loaded {len(df)} mem-scores from {cfg.memscore_file}; "
        f"{(scores >= cfg.mem_thre).float().mean().item():.1%} are high-risk (>= {cfg.mem_thre})."
    )
    return {"train_set": train_set, "scores": scores, "ranked_by_class": ranked_by_class}


def fit_one_epoch(
    model: nn.Module,
    train_loader: FastDataLoader | DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    epoch: int,
    cfg,
    state: dict,
) -> tuple[float, float]:
    """
    One epoch of SWMR fine-tuning. `train_loader` is unused: the samples come from `state`.

    Returns:
        (accuracy, avg_loss) over the window.
    """
    window = []
    for class_idx in state["ranked_by_class"]:
        n_c = len(class_idx)
        width = max(1, round(cfg.width_ratio * n_c))
        stride = int((n_c // cfg.fine_tuning_epochs) * cfg.stride_factor)
        start = epoch * stride
        window.append(class_idx[start:start + width])
    window = torch.cat(window)

    if len(window) == 0:
        print(f"[WeMeM] Warning: epoch {epoch} window is empty (reached the end of every class).")
        return 0.0, 0.0

    is_risk = state["scores"][window] >= cfg.mem_thre
    subsets = [(window[is_risk], cfg.lambda_r), (window[~is_risk], cfg.lambda_g)]

    # One coefficient per sample type, through the optimizer's weight decay (as the reference's
    # two optimizers do), restored afterwards for whatever uses the optimizer next
    default_decays = [group["weight_decay"] for group in optimizer.param_groups]
    total_loss, correct, total = 0.0, 0.0, 0
    try:
        for indices, weight_decay in subsets:
            if len(indices) < 2:
                continue
            for group in optimizer.param_groups:
                group["weight_decay"] = weight_decay
            loader = subset_loader(state["train_set"], indices)
            accuracy, loss = no_defense.fit_one_epoch(model, loader, optimizer, criterion, device, epoch, cfg)
            total_loss += loss * len(indices)
            correct += accuracy * len(indices)
            total += len(indices)
    finally:
        for group, weight_decay in zip(optimizer.param_groups, default_decays):
            group["weight_decay"] = weight_decay

    if total == 0:
        return 0.0, 0.0
    return correct / total, total_loss / total
