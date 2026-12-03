"""
ARIA Pruning — L1 Unstructured (NNI 2.6, LevelPruner)
=======================================================
Zeros out individual weights with the smallest magnitude (unstructured sparsity)
in every Conv2d and Linear layer, except the output layer. `sparsity` is the fraction
of weights pruned in each layer.

NNI algorithm name (for AGPPruner / LotteryTicketPruner): "level".

Reference: "Learning both Weights and Connections for Efficient Neural Networks"
           Han et al., NeurIPS 2015
"""

from nni.algorithms.compression.v2.pytorch.pruning import LevelPruner


NNI_ALGORITHM = "level"
PRUNER = LevelPruner
PROTECT_OUTPUT_LAYER = True  # get_pruner excludes the last Linear layer, as for the structured pruners


def config_list(pruning_cfg) -> list[dict]:
    return [{"sparsity": pruning_cfg["sparsity"], "op_types": ["Conv2d", "Linear"]}]


def pruner_params(pruning_cfg) -> dict:
    return {}
