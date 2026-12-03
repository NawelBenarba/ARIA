"""VGG11 with GroupNorm instead of BatchNorm, for Opacus DP-SGD and its Poisson control."""

import torch
from torch import nn
from armlet.utils.net import VGG11
from opacus.validators import ModuleValidator


class VGG11GroupNorm(nn.Module):
    """ARMLET's VGG11 (same layers and initialisation) with every BatchNorm2d replaced by GroupNorm.

    Opacus computes per-example gradients and cannot handle BatchNorm, which mixes samples within
    a batch. ModuleValidator.fix swaps each BatchNorm2d(C) for GroupNorm(min(32, C), C).
    In-place ReLUs are made out-of-place (same outputs): Opacus' per-sample gradient hooks
    forbid in-place ops on hooked activations.
    """

    def __init__(self, input_size: int, num_classes: int, **kwargs) -> None:
        super().__init__()
        
        self.model = ModuleValidator.fix(VGG11(input_size=input_size, num_classes=num_classes))
        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
