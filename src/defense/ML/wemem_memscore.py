"""
WeMeM — Mem-score computation
=============================
Estimates the memorization score of each sample of the client's training set
(WeMeM, Eq. 4, after Feldman & Zhang):

    mem(x_i) = P(f_in(x_i) = y_i) - mean over the K-1 other sub-models of P(f_out(x_i) = y_i)

The training set is split into K disjoint, stratified subsets and one sub-model is trained
on each, with the target model's architecture and training recipe (the dataset's no_pruning
run). f_in is the sub-model trained on x_i's subset. Scores are min-max normalized to [0, 1].

The rows of the CSV follow the order of the client's training set right after the data
pipeline, which is the order WeMeM.init_state() sees. Each row stores the sample's checksum
so WeMeM can verify that the rows and the samples match.

Usage (from ARIA/aria, with the dataset's no_pruning experiment):
    python -m src.defense.ML.wemem_memscore +experiment=dsn2027/image/cifar10/no_pruning
Optional overrides:
    +memscore.n_subsets=5       number of disjoint subsets / sub-models (K)
    +memscore.epochs=90         training epochs of each sub-model (default: the no_pruning run's)

Output: <paths.root_dir>/memscore/<dataset_name>_<model class>.csv, the default
`memscore_file` of configs/method/hyperparameters/client/defense/wemem.yaml.
"""

import os
import sys

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from fluke import FlukeENV
from fluke.config import OptimizerConfigurator

import armlet.run  # noqa: F401  registers ARMLET's OmegaConf resolvers (keep_last_str, ...)
from armlet.data import data_pipeline
from armlet.federation import _infer_input_size
from armlet.utils.configs import ArmletConfiguration

from src.defense.ML import no_defense
from src.defense.ML.WeMeM import checksums, ordered_inputs, sample_labels, subset_loader


def train_submodel(cfg, train_set, indices: np.ndarray, epochs: int, device) -> torch.nn.Module:
    """Train the target architecture on train_set[indices] with the no_pruning recipe."""
    client_cfg = cfg.method.hyperparameters.client
    model = hydra.utils.instantiate(cfg.method.hyperparameters.model).to(device)
    optimizer, scheduler = OptimizerConfigurator(
        optimizer_cfg=client_cfg.optimizer,
        scheduler_cfg=client_cfg.scheduler,
    )(model)
    criterion = hydra.utils.instantiate(client_cfg.loss)
    loader = subset_loader(train_set, indices)
    model.train()
    for epoch in range(epochs):
        accuracy, loss = no_defense.fit_one_epoch(model, loader, optimizer, criterion, device, epoch, None)
        if scheduler is not None:
            scheduler.step()
    print(f"    last epoch: train accuracy {accuracy:.4f}, loss {loss:.4f}")
    return model


@torch.no_grad()
def true_label_probabilities(model, train_set, device) -> np.ndarray:
    """P(f(x_i) = y_i) for every sample of train_set, in its order."""
    labels = sample_labels(train_set)
    model.eval()
    probabilities = []
    start = 0
    for inputs in ordered_inputs(train_set, 4 * train_set.batch_size):
        outputs = model(inputs.to(device)).cpu()
        batch_labels = labels[start:start + len(inputs)]
        start += len(inputs)
        if outputs.ndim == 1 or outputs.shape[-1] == 1:
            p_positive = torch.sigmoid(outputs.reshape(-1))
            probabilities.append(torch.where(batch_labels == 1, p_positive, 1 - p_positive))
        else:
            p_all = torch.softmax(outputs, dim=1)
            probabilities.append(p_all.gather(1, batch_labels.unsqueeze(1)).squeeze(1))
    return torch.cat(probabilities).double().numpy()


def stratified_subsets(labels: np.ndarray, n_subsets: int, seed: int) -> np.ndarray:
    """Subset id (0..n_subsets-1) of each sample: every class is spread evenly over the subsets."""
    rng = np.random.default_rng(seed)
    subset_of = np.empty(len(labels), dtype=int)
    for c in np.unique(labels):
        class_idx = rng.permutation(np.flatnonzero(labels == c))
        for k, chunk in enumerate(np.array_split(class_idx, n_subsets)):
            subset_of[chunk] = k
    return subset_of


@hydra.main(version_base=None, config_path="pkg://armlet.configs", config_name="federation")
def main(cfg: DictConfig) -> None:
    cfg = ArmletConfiguration(cfg)
    memscore_cfg = cfg.get("memscore", {})
    n_subsets = memscore_cfg.get("n_subsets", 5)
    epochs = memscore_cfg.get("epochs", cfg.protocol.n_rounds * cfg.method.hyperparameters.client.local_epochs)

    data_splitter, _ = data_pipeline(cfg)
    FlukeENV().configure(cfg)
    device = FlukeENV().get_device()

    # Same adjustments as armlet.federation.run_federation, so the sub-models match the target model
    data_container = data_splitter.data_container
    train_set = data_container.clients_tr[0]
    cfg.method.hyperparameters.model.input_size = _infer_input_size(train_set)
    cfg.method.hyperparameters.model.num_classes = (
        1 if data_container.num_classes <= 2 else data_container.num_classes
    )

    labels = sample_labels(train_set).numpy()
    subset_of = stratified_subsets(labels, n_subsets, cfg.data.seed)
    print(f"[WeMeM mem-scores] {len(labels)} samples, {data_container.num_classes} classes, "
          f"{n_subsets} sub-models x {epochs} epochs")

    probabilities = np.empty((n_subsets, len(labels)))
    for k in range(n_subsets):
        print(f"[WeMeM mem-scores] Training sub-model {k + 1}/{n_subsets} on {np.sum(subset_of == k)} samples")
        model = train_submodel(cfg, train_set, np.flatnonzero(subset_of == k), epochs, device)
        probabilities[k] = true_label_probabilities(model, train_set, device)

    rows = np.arange(len(labels))
    p_in = probabilities[subset_of, rows]
    p_out = (probabilities.sum(axis=0) - p_in) / (n_subsets - 1)
    scores = p_in - p_out
    scores = (scores - scores.min()) / (scores.max() - scores.min())
    print(f"[WeMeM mem-scores] mean P_in {p_in.mean():.4f}, mean P_out {p_out.mean():.4f}")

    model_name = cfg.method.hyperparameters.model["_target_"].split(".")[-1]
    output_path = os.path.join(cfg.paths.root_dir, "memscore", f"{cfg.data.dataset.dataset_name}_{model_name}.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame({
        "sample_index": rows,
        "checksum": checksums(train_set),
        "mem_score": scores,
    }).to_csv(output_path, index=False)
    print(f"[WeMeM mem-scores] Saved to {output_path}")


if __name__ == "__main__":
    # Keep Hydra's files away from the no_pruning run's output directory
    if not any(arg.startswith("hydra.run.dir=") for arg in sys.argv[1:]):
        sys.argv.append("hydra.run.dir=${paths.root_dir}/memscore/hydra/${data.dataset.dataset_name}")
    main()
