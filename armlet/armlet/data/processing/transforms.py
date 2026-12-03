import torch
import torch.nn as nn


# Divide all elements of a tensor by the same factor
class DivTransform(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor / self.factor


# Reshape a tensor, keeping the number of elements
class ReshapeTransform(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = list(size)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.view(self.size).float()

class ToRGB(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, image):
        return image.convert("RGB")


class WaveformNormalizer(torch.nn.Module):

    def __init__(self, normalization):
        super().__init__()
        if normalization is not None and normalization not in ["none", "peak"]:
            raise ValueError(f"Unknown normalization mode: {normalization}")
        self.normalization = normalization

    def forward(self, waveform):
        if self.normalization is None or self.normalization == "none":
            return waveform
        elif self.normalization == "peak":
            peak = waveform.abs().max()
            if peak.item() > 0:
                return waveform / peak
            return waveform
