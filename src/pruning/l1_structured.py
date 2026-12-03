"""
ARIA Pruning — L1 Structured (NNI 2.6, L1NormPruner)
======================================================
Masks entire filters (Conv2d) / output neurons (Linear) with the smallest L1 norm.
`sparsity` is the fraction of filters/neurons pruned in each layer, except the output layer.

NNI algorithm name (for AGPPruner / LotteryTicketPruner): "l1".

Reference: "Pruning Filters for Efficient ConvNets"
           Li et al., ICLR 2017
"""

from nni.algorithms.compression.v2.pytorch.pruning import L1NormPruner


NNI_ALGORITHM = "l1"
PRUNER = L1NormPruner
PROTECT_OUTPUT_LAYER = True  # get_pruner excludes the last Linear layer: pruning its neurons removes classes


def config_list(pruning_cfg) -> list[dict]:
    return [{"sparsity": pruning_cfg["sparsity"], "op_types": ["Conv2d", "Linear"]}]


def pruner_params(pruning_cfg) -> dict:
    return {}
