import torch.nn as nn
from rtdl_revisiting_models import ResNet as Resnet_Tabular

class ResNetTabular(nn.Module):
    """
    ARMLET-compatible wrapper for the rtdl tabular ResNet.

    Args:
        input_size        (int)  : Number of input features (set by ARMLET from data).
        num_classes       (int)  : Number of output classes (set by ARMLET from data).
        n_blocks          (int)  : Number of residual blocks. Default: 6.
        d_block           (int)  : Block width (input/output dimension of each block). Default: 256.
        d_hidden_multiplier (float): Hidden width multiplier → d_hidden = int(d_block * d_hidden_multiplier). Default: 2.0.
        dropout1          (float): Dropout rate inside each block (after ReLU). Default: 0.1.
        dropout2          (float): Residual dropout rate (after second linear). Default: 0.05.
    """

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        n_blocks: int = 6,
        d_block: int = 256,
        d_hidden_multiplier: float = 2.0,
        dropout1: float = 0.1,
        dropout2: float = 0.05,
        **kwargs,  # absorb any extra ARMLET kwargs (e.g., _target_)
    ) -> None:
        super().__init__()
        self.model = Resnet_Tabular(
            d_in=input_size,
            d_out=num_classes,
            n_blocks=n_blocks,
            d_block=d_block,
            d_hidden=None,
            d_hidden_multiplier=d_hidden_multiplier,
            dropout1=dropout1,
            dropout2=dropout2,
        )

    def forward(self, x):
        """Forward pass — delegates entirely to the underlying rtdl ResNet."""
        return self.model(x)


class ResNetTabularGroupNorm(nn.Module):
    """Replace RTDL BatchNorm with GroupNorm for Opacus per-example gradients."""

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        n_blocks: int = 6,
        d_block: int = 256,
        d_hidden_multiplier: float = 2.0,
        dropout1: float = 0.1,
        dropout2: float = 0.05,
        **kwargs,
    ) -> None:
        super().__init__()
        from opacus.validators import ModuleValidator
        raw_model = Resnet_Tabular(
            d_in=input_size,
            d_out=num_classes,
            n_blocks=n_blocks,
            d_block=d_block,
            d_hidden=None,
            d_hidden_multiplier=d_hidden_multiplier,
            dropout1=dropout1,
            dropout2=dropout2,
        )
        self.model = ModuleValidator.fix(raw_model)

    def forward(self, x):
        return self.model(x)
