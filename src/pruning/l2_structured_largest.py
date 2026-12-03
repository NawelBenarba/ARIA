"""
ARIA Pruning — L2 Structured, Largest Norm (NNI 2.6, L2NormPruner variant)
===========================================================================
Inverse of l2_structured: masks entire filters (Conv2d) / output neurons (Linear) with
the LARGEST L2 norm and keeps the smallest ones. `sparsity` is the fraction of
filters/neurons pruned in each layer, except the output layer.

NNI algorithm name (for AGPPruner / LotteryTicketPruner): "l2_largest", registered
in NNI's iterative_pruner.PRUNER_DICT when this module is imported.
"""

from nni.algorithms.compression.v2.pytorch.pruning import L2NormPruner, iterative_pruner

from src.pruning.l1_unstructured_largest import LargestSparsityAllocator


class LargestL2NormPruner(L2NormPruner):
    """L2NormPruner that prunes the filters/neurons with the largest L2 norm."""

    def reset_tools(self):
        # NormPruner.reset_tools only creates its allocator when none is set
        if self.sparsity_allocator is None:
            self.sparsity_allocator = LargestSparsityAllocator(self, dim=0)
        super().reset_tools()


NNI_ALGORITHM = "l2_largest"
PRUNER = LargestL2NormPruner
PROTECT_OUTPUT_LAYER = True  # get_pruner excludes the last Linear layer: pruning its neurons removes classes

# Lets AGPPruner / LotteryTicketPruner build it from pruning_algorithm="l2_largest"
iterative_pruner.PRUNER_DICT[NNI_ALGORITHM] = LargestL2NormPruner

def config_list(pruning_cfg) -> list[dict]:
    return [{"sparsity": pruning_cfg["sparsity"], "op_types": ["Conv2d", "Linear"]}]

def pruner_params(pruning_cfg) -> dict:
    return {}
