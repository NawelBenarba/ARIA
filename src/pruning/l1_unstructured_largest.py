"""
ARIA Pruning — L1 Unstructured, Largest Magnitude (NNI 2.6, LevelPruner variant)
=================================================================================
Inverse of l1_unstructured: zeros out the individual weights with the LARGEST
magnitude and keeps the smallest ones, in every Conv2d and Linear layer except the
output layer. `sparsity` is the fraction of weights pruned in each layer.

NNI algorithm name (for AGPPruner / LotteryTicketPruner): "level_largest", registered
in NNI's iterative_pruner.PRUNER_DICT when this module is imported.
"""

import torch
from nni.algorithms.compression.v2.pytorch.pruning import LevelPruner, iterative_pruner
from nni.algorithms.compression.v2.pytorch.pruning.tools import NormalSparsityAllocator


class LargestSparsityAllocator(NormalSparsityAllocator):
    """NormalSparsityAllocator that prunes the entries with the largest metric (|w| for LevelPruner)."""

    def generate_sparsity(self, metrics):
        masks = {}
        for name, wrapper in self.pruner.get_modules_wrapper().items():
            assert name in metrics, f"Metric of {name} is not calculated."
            metric = metrics[name].clone()
            if self.continuous_mask:
                # Iterative strategies reload the previous masks: the weights already pruned
                # must rank as the largest, so they count toward the target sparsity.
                metric[self._compress_mask(wrapper.weight_mask) == 0] = float("inf")
            prune_num = int(wrapper.config["total_sparsity"] * metric.numel())
            mask = torch.ones_like(metric)
            if prune_num > 0:
                # Indices, not a threshold: exact prune count even with tied magnitudes
                idx = torch.topk(metric.view(-1), prune_num, largest=True).indices
                mask.view(-1)[idx] = 0
            masks[name] = self._expand_mask(name, mask)
            if self.continuous_mask:
                masks[name]["weight"] *= wrapper.weight_mask
        return masks


class LargestLevelPruner(LevelPruner):
    """LevelPruner that prunes the largest-magnitude weights."""

    def reset_tools(self):
        # LevelPruner.reset_tools only creates its allocator when none is set
        if self.sparsity_allocator is None:
            self.sparsity_allocator = LargestSparsityAllocator(self)
        super().reset_tools()

NNI_ALGORITHM = "level_largest"
PRUNER = LargestLevelPruner
PROTECT_OUTPUT_LAYER = True  # get_pruner excludes the last Linear layer, as for l1_unstructured

# Lets AGPPruner / LotteryTicketPruner build it from pruning_algorithm="level_largest"
iterative_pruner.PRUNER_DICT[NNI_ALGORITHM] = LargestLevelPruner

def config_list(pruning_cfg) -> list[dict]:
    return [{"sparsity": pruning_cfg["sparsity"], "op_types": ["Conv2d", "Linear"]}]

def pruner_params(pruning_cfg) -> dict:
    return {}
