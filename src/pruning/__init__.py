"""
ARIA Pruning Module (NNI 2.6)
=============================
A pruning configuration combines a pruning *algorithm* (how the masks are computed)
with a *strategy* (how pruning and training are scheduled).

Algorithms (one file each, NNI 2.6 basic pruners)
-------------------------------------------------
  - "l1_unstructured" → l1_unstructured.py  (LevelPruner,  Conv2d + Linear)
  - "l1_unstructured_largest" → l1_unstructured_largest.py  (LevelPruner variant that
                        prunes the largest-magnitude weights, Conv2d + Linear)
  - "l1_structured"   → l1_structured.py    (L1NormPruner, Conv2d + Linear)
  - "l1_structured_largest" → l1_structured_largest.py  (L1NormPruner variant that
                        prunes the largest-norm filters/neurons, Conv2d + Linear)
  - "l2_structured"   → l2_structured.py    (L2NormPruner, Conv2d + Linear)
  - "l2_structured_largest" → l2_structured_largest.py  (L2NormPruner variant that
                        prunes the largest-norm filters/neurons, Conv2d + Linear)
  - "slim"            → slim.py             (SlimPruner,   BatchNorm2d)

Strategies
----------
  - "oneshot"        : the algorithm's basic pruner, a single .compress(), then the
                       pipeline fine-tunes for `epochs` epochs.
  - "agp"            : NNI AGPPruner. `total_iteration` pruning steps along the AGP
                       schedule s_k = s * (1 - (1 - k/K)^3), fine-tuning `epochs`
                       epochs after each step (Zhu & Gupta, 2017).
  - "lottery_ticket" : NNI LotteryTicketPruner (reset_weight=True). `total_iteration`
                       rounds of train → prune → rewind the surviving weights to their
                       initial values (Frankle & Carbin, ICLR 2019).
  - "lottery_ticket_no_rewind" : NNI LotteryTicketPruner (reset_weight=False), started
                       from the trained weights. `total_iteration` rounds of prune (same
                       geometric schedule) → fine-tune, without rewinding: the iterative
                       pruning of WeMeM (Shang et al., NDSS 2025).

To add an algorithm: create <name>.py exposing NNI_ALGORITHM, PRUNER, config_list(cfg)
and pruner_params(cfg) (optionally validate_model(model) and PROTECT_OUTPUT_LAYER = True,
which excludes the model's last Linear layer from pruning), then register it in ALGORITHMS.
"""

import os
import warnings
from contextlib import contextmanager

import torch.nn as nn
from nni.algorithms.compression.v2.pytorch.pruning import AGPPruner, LotteryTicketPruner

from src.pruning import (
    l1_unstructured, l1_unstructured_largest, l1_structured, l1_structured_largest,
    l2_structured, l2_structured_largest, slim,
)


# Maps `algorithm` (used in YAML configs) → module
ALGORITHMS = {
    "l1_unstructured": l1_unstructured,
    "l1_unstructured_largest": l1_unstructured_largest,
    "l1_structured":   l1_structured,
    "l1_structured_largest": l1_structured_largest,
    "l2_structured":   l2_structured,
    "l2_structured_largest": l2_structured_largest,
    "slim":            slim,
}

# Maps iterative `strategy` → NNI 2.6 iterative pruner
ITERATIVE_PRUNERS = {
    "agp":            AGPPruner,
    "lottery_ticket": LotteryTicketPruner,
    "lottery_ticket_no_rewind": LotteryTicketPruner,
}

STRATEGIES = ("oneshot", *ITERATIVE_PRUNERS)


def get_pruner(pruning_cfg, model, finetuner=None, log_dir: str = ".", **runtime_params):
    """
    Factory: instantiate the NNI pruner described by the pruning config.

    Args:
        pruning_cfg    : Pruning config (keys: algorithm, strategy, sparsity, and
                         total_iteration for iterative strategies, plus the algorithm's own keys).
        model          : The torch.nn.Module to prune.
        finetuner      : Callable(model) run by NNI at each iteration (iterative strategies only).
        log_dir        : Where NNI's iterative pruners store their intermediate models.
        runtime_params : Extra constructor arguments that cannot come from the YAML
                         (SlimPruner: trainer, traced_optimizer, criterion).

    Returns:
        "oneshot"        → the algorithm's basic pruner (wraps the model; call .compress()).
        "agp"            → AGPPruner.
        "lottery_ticket", "lottery_ticket_no_rewind" → LotteryTicketPruner.
        For iterative pruners, call .compress() and .get_best_result() inside
        allow_full_model_loading().
    """
    algorithm_name = pruning_cfg["algorithm"]
    strategy = pruning_cfg["strategy"]
    if algorithm_name not in ALGORITHMS:
        raise ValueError(f"Unknown pruning algorithm '{algorithm_name}'. Available: {sorted(ALGORITHMS)}")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown pruning strategy '{strategy}'. Available: {list(STRATEGIES)}")

    algorithm = ALGORITHMS[algorithm_name]
    if hasattr(algorithm, "validate_model"):
        algorithm.validate_model(model)

    config_list = algorithm.config_list(pruning_cfg)
    if getattr(algorithm, "PROTECT_OUTPUT_LAYER", False):
        linear_layers = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]
        if linear_layers:
            config_list.append({"exclude": True, "op_names": [linear_layers[-1]]})
    params = {**algorithm.pruner_params(pruning_cfg), **runtime_params}

    if strategy == "oneshot":
        return algorithm.PRUNER(model, config_list, **params)

    iterative_kwargs = {}
    if strategy == "lottery_ticket":
        iterative_kwargs["reset_weight"] = True
    elif strategy == "lottery_ticket_no_rewind":
        iterative_kwargs["reset_weight"] = False
    with allow_full_model_loading():
        return ITERATIVE_PRUNERS[strategy](
            model,
            config_list,
            pruning_algorithm=algorithm.NNI_ALGORITHM,
            total_iteration=pruning_cfg["total_iteration"],
            log_dir=log_dir,
            keep_intermediate_result=False,
            finetuner=finetuner,
            speed_up=False,
            pruning_params=params,
            **iterative_kwargs,
        )


@contextmanager
def allow_full_model_loading():
    """
    NNI 2.6's iterative pruners save whole models with torch.save(model) in their log_dir
    and reload them with torch.load(path), which torch >= 2.6 refuses by default
    (weights_only=True). This lets those calls load full models again; calls that pass
    weights_only explicitly (e.g. fluke's checkpoint loading) are not affected.
    """
    previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.*")
            yield
    finally:
        if previous is None:
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
        else:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous
