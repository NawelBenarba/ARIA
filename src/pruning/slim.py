"""
ARIA Pruning — Network Slimming (NNI 2.6, SlimPruner)
=======================================================
Masks channels according to the magnitude of the BatchNorm2d scaling factors (gamma).
.compress() first trains the model for `training_epochs` epochs with an L1 penalty
(`scale` * sum |gamma|) added to the loss, then masks the channels with the smallest |gamma|.

NNI 2.6 signature:
    SlimPruner(model, config_list, trainer, traced_optimizer, criterion,
               training_epochs, scale=0.0001, mode='global')
  - mode="global": one threshold over all BN layers → config key "total_sparsity"
  - mode="normal": one threshold per BN layer       → config key "sparsity"

The runtime arguments (trainer, traced_optimizer, criterion) are built by the pipeline
from the client's training setup, so the sparsifying training uses the same optimizer
and loss as normal training.

NNI algorithm name (for AGPPruner / LotteryTicketPruner): "slim".

REQUIREMENT: the model must have BatchNorm2d layers (e.g. AudioCNN uses GroupNorm).

Reference: "Learning Efficient Convolutional Networks through Network Slimming"
           Liu et al., ICCV 2017
"""

import nni
import torch.nn as nn
from nni.algorithms.compression.v2.pytorch.pruning import SlimPruner


NNI_ALGORITHM = "slim"
PRUNER = SlimPruner


def config_list(pruning_cfg) -> list[dict]:
    sparsity_key = "total_sparsity" if pruning_cfg["mode"] == "global" else "sparsity"
    return [{sparsity_key: pruning_cfg["sparsity"], "op_types": ["BatchNorm2d"]}]


def pruner_params(pruning_cfg) -> dict:
    return {
        "training_epochs": pruning_cfg["training_epochs"],
        "scale": pruning_cfg["scale"],
        "mode": pruning_cfg["mode"],
    }


def validate_model(model: nn.Module) -> None:
    if not any(isinstance(m, nn.BatchNorm2d) for m in model.modules()):
        raise ValueError(
            "SlimPruner requires BatchNorm2d layers in the model. "
            "The current model has none (GroupNorm/LayerNorm are not supported)."
        )


def make_traced_optimizer(optimizer_cfg, model: nn.Module):
    """
    NNI-traced optimizer with the same class and hyperparameters as the client's
    training optimizer (fluke OptimizerConfigurator: .optimizer, .optimizer_cfg).
    """
    # A list, not the generator: nni.trace instantiates the optimizer (consuming the
    # generator) and NNI later re-reads the same traced arguments.
    return nni.trace(optimizer_cfg.optimizer)(
        list(model.parameters()), **dict(optimizer_cfg.optimizer_cfg)
    )
