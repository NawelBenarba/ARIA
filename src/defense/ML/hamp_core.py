"""HAMP training loss and test-time score replacement.

Reference: DependableSystemsLab/MIA_defense_HAMP, purchase/purchase-train-hamp.py,
purchase/attack.py (binary-feature reference inputs) and cifar10/attack.py (random-image
reference inputs).

Multi-class models (K >= 2 logits) follow the reference code. Binary models with a single
logit z (e.g. FairFace, num_classes=1) are handled as the equivalent two-class model with
logits [0, z], since softmax([0, z]) = [1 - sigmoid(z), sigmoid(z)].
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def high_entropy_label_probabilities(
    n_classes: int, entropy_fraction: float = 0.8, step: float = 0.01
) -> tuple[float, float]:
    """Return the true-class mass and the mass of each other class.

    Decrease the true-class mass by step until entropy reaches entropy_fraction
    times the natural logarithm of the class count.
    """
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")
    if not 0.0 <= entropy_fraction <= 1.0:
        raise ValueError("entropy_fraction must be in [0, 1]")
    if not 0 < step < 1:
        raise ValueError("step must be in (0, 1)")

    threshold = entropy_fraction * math.log(n_classes)
    min_top = 1.0 / n_classes
    top = 1.0
    while True:
        other = (1.0 - top) / (n_classes - 1)
        entropy = -(top * math.log(top) if top > 0 else 0.0)
        if other > 0:
            entropy -= (n_classes - 1) * other * math.log(other)
        if entropy + 1e-12 >= threshold or top <= min_top:
            break
        top = max(min_top, top - step)
    return top, (1.0 - top) / (n_classes - 1)


def make_soft_targets(
    labels: torch.Tensor,
    n_classes: int,
    entropy_fraction: float = 0.8,
    *,
    step: float = 0.01,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert integer [batch] class labels to HAMP soft-label distributions."""
    if labels.ndim != 1 or labels.dtype not in (torch.long, torch.int32, torch.int64):
        raise ValueError("labels must be a 1D integer tensor")
    if labels.numel() and (labels.min().item() < 0 or labels.max().item() >= n_classes):
        raise ValueError("labels outside [0, n_classes)")
    top, other = high_entropy_label_probabilities(n_classes, entropy_fraction, step)
    targets = torch.full((labels.numel(), n_classes), other, device=labels.device, dtype=dtype)
    return targets.scatter_(1, labels.long().unsqueeze(1), top)


def hamp_training_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    entropy_fraction: float = 0.8,
    alpha: float = 0.01,
    step: float = 0.01,
    kl_reduction: str = "reference_mean",
) -> torch.Tensor:
    """Compute KL(target || prediction) minus alpha times mean prediction entropy.

    reference_mean averages KL over both examples and classes, matching the
    Purchase reference code. batchmean averages over examples only, changing
    the relative weight of the entropy term.
    """
    if logits.ndim != 2 or logits.shape[0] != labels.numel() or logits.shape[1] < 2:
        raise ValueError("logits must be [batch, n_classes>=2] matching labels")
    if logits.shape[0] == 0:
        raise ValueError("empty batches are not supported")
    if alpha < 0:
        raise ValueError("alpha must be nonnegative")
    if kl_reduction not in {"reference_mean", "batchmean"}:
        raise ValueError("unsupported KL reduction")
    targets = make_soft_targets(
        labels, logits.shape[1], entropy_fraction, step=step, dtype=logits.dtype
    )
    log_probs = F.log_softmax(logits, dim=1)
    per_element_kl = F.kl_div(log_probs, targets, reduction="none")
    kl = per_element_kl.mean() if kl_reduction == "reference_mean" else per_element_kl.sum(dim=1).mean()
    prediction_entropy = -(log_probs.exp() * log_probs).sum(dim=1).mean()
    return kl - alpha * prediction_entropy


def rank_preserving_score_replacement(
    original_scores: torch.Tensor, nonmember_scores: torch.Tensor
) -> torch.Tensor:
    """Assign sorted reference scores according to the original score ranks.

    Distinct maxima preserve argmax. Ties can change the selected class.
    """
    if original_scores.ndim != 2 or original_scores.shape != nonmember_scores.shape:
        raise ValueError("score tensors must have identical [batch, class] shape")
    if original_scores.device != nonmember_scores.device:
        raise ValueError("score tensors must be on the same device")
    if original_scores.dtype != nonmember_scores.dtype:
        raise ValueError("score tensors must have the same dtype")
    if not torch.isfinite(original_scores).all() or not torch.isfinite(nonmember_scores).all():
        raise ValueError("scores must be finite")
    ordered_scores = nonmember_scores.sort(dim=1).values
    ranks = original_scores.argsort(dim=1, stable=True)
    return torch.empty_like(original_scores).scatter_(1, ranks, ordered_scores)


class HAMPCrossEntropyLoss(torch.nn.Module):
    """Adapt the HAMP loss to ARMLET labels shaped [B] or [B, 1]."""

    def __init__(
        self,
        entropy_fraction: float = 0.8,
        alpha: float = 0.01,
        step: float = 0.01,
        kl_reduction: str = "reference_mean",
    ) -> None:
        super().__init__()
        self.entropy_fraction = entropy_fraction
        self.alpha = alpha
        self.step = step
        self.kl_reduction = kl_reduction

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if labels.ndim == 2 and labels.shape[-1] == 1:
            labels = labels.squeeze(-1)
        if logits.ndim == 2 and logits.shape[1] == 1:
            # Binary single-logit model (BCE-style float labels in {0, 1}): use the
            # equivalent two-class logits [0, z] and integer labels.
            logits = torch.cat((torch.zeros_like(logits), logits), dim=1)
            labels = labels.round().long()
        if labels.ndim != 1:
            raise ValueError("HAMP labels must be [batch] or [batch, 1]")
        if labels.dtype not in (torch.int64, torch.int32):
            raise ValueError("HAMP labels must be integer class indices")
        return hamp_training_loss(
            logits, labels,
            entropy_fraction=self.entropy_fraction,
            alpha=self.alpha,
            step=self.step,
            kl_reduction=self.kl_reduction,
        )


def generate_purchase_synthetic_nonmembers(
    inputs: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    seed: int | None = None,
) -> torch.Tensor:
    """Sample independent Bernoulli(0.5) features matching the input tensor.

    The Purchase reference generator uses binary values independently of the
    original features.
    """
    if not isinstance(inputs, torch.Tensor):
        raise TypeError("inputs must be a torch.Tensor")
    if not inputs.is_floating_point():
        raise ValueError("inputs must have a floating-point dtype (e.g. torch.float32)")
    if inputs.ndim == 0:
        raise ValueError("inputs must have at least one dimension")
    if generator is not None and seed is not None:
        raise ValueError("Cannot provide both generator and seed")

    if seed is not None:
        device_type = inputs.device.type
        gen_device = inputs.device if device_type != "meta" else "cpu"
        gen = torch.Generator(device=gen_device).manual_seed(seed)
    else:
        gen = generator

    if gen is not None and gen.device != inputs.device:
        return torch.randint(
            0,
            2,
            inputs.shape,
            generator=gen,
            device=gen.device,
            dtype=inputs.dtype,
        ).to(device=inputs.device)

    return torch.randint(
        0,
        2,
        inputs.shape,
        generator=gen,
        device=inputs.device,
        dtype=inputs.dtype,
    )


# Alias matching DependableSystemsLab/MIA_defense_HAMP purchase/attack.py
random_flip = generate_purchase_synthetic_nonmembers


def generate_image_synthetic_nonmembers(
    inputs: torch.Tensor,
    *,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Random images shaped like ``inputs`` [batch, channels, H, W], normalised like the data.

    As in the HAMP reference code for CIFAR-10 (cifar10/attack.py, ``random_flip``): pixel
    values are random integers in [0, 255) divided by 255, then each channel is normalised
    with the dataset mean and std.
    """
    if inputs.ndim != 4:
        raise ValueError("image inputs must be a 4D tensor [batch, channels, height, width]")
    channels = inputs.shape[1]
    if len(mean) != channels or len(std) != channels:
        raise ValueError("mean and std must have one value per channel")
    gen_device = generator.device if generator is not None else inputs.device
    pixels = torch.randint(0, 255, inputs.shape, generator=generator, device=gen_device).to(
        device=inputs.device, dtype=inputs.dtype
    ) / 255.0
    mean_t = torch.as_tensor(mean, device=inputs.device, dtype=inputs.dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, device=inputs.device, dtype=inputs.dtype).view(1, -1, 1, 1)
    return (pixels - mean_t) / std_t


class HampProtectedInferenceModel(torch.nn.Module):
    """Return protected scores after replacing them in rank order.

    Multi-class models: log probabilities [batch, K]. Binary single-logit models: the
    protected probability of the positive class [batch, 1] (ARMLET's Shokri attack reads a
    single output in [0, 1] as a probability).

    reference="binary": random binary feature vectors (tabular, e.g. Purchase, Location).
    reference="image": random images normalised with image_mean / image_std (e.g. FairFace).

    The generator advances across calls so a seed reproduces the sequence
    of reference inputs.
    """

    def __init__(
        self,
        base_model: torch.nn.Module,
        *,
        generator: torch.Generator | None = None,
        seed: int | None = None,
        eps: float = 1e-12,
        reference: str = "binary",
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(base_model, torch.nn.Module):
            raise TypeError("base_model must be a torch.nn.Module")
        if generator is not None and seed is not None:
            raise ValueError("Cannot provide both generator and seed")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if reference not in {"binary", "image"}:
            raise ValueError("reference must be 'binary' or 'image'")
        if reference == "image" and (image_mean is None or image_std is None):
            raise ValueError("reference='image' requires image_mean and image_std")

        self.base_model = base_model
        self.eps = eps
        self.reference = reference
        self.image_mean = list(image_mean) if image_mean is not None else None
        self.image_std = list(image_std) if image_std is not None else None

        if seed is not None:
            self.generator = torch.Generator().manual_seed(seed)
        else:
            self.generator = generator

        self.last_original_probs: torch.Tensor | None = None
        self.last_reference_probs: torch.Tensor | None = None
        self.last_protected_probs: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute protected pseudo-logits for input batch ``x``."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if not x.is_floating_point():
            raise ValueError("x must have a floating-point dtype")
        if self.reference == "binary":
            if x.ndim != 2:
                raise ValueError("x must be a 2D tensor [batch_size, num_features]")
            x_ref = generate_purchase_synthetic_nonmembers(x, generator=self.generator)
        else:
            x_ref = generate_image_synthetic_nonmembers(
                x, mean=self.image_mean, std=self.image_std, generator=self.generator
            )

        original_logits = self.base_model(x)
        if original_logits.ndim != 2:
            raise ValueError("base_model must output 2D logits [batch, n_outputs]")
        binary = original_logits.shape[1] == 1

        original_probs = self._class_probabilities(original_logits)
        ref_probs = self._class_probabilities(self.base_model(x_ref))

        protected_probs = rank_preserving_score_replacement(original_probs, ref_probs)

        self.last_original_probs = original_probs
        self.last_reference_probs = ref_probs
        self.last_protected_probs = protected_probs

        if binary:
            # Probability of the positive class, same [batch, 1] shape as the model output.
            return protected_probs[:, 1:]
        return torch.log(protected_probs.clamp_min(self.eps))

    @staticmethod
    def _class_probabilities(logits: torch.Tensor) -> torch.Tensor:
        """Softmax over K >= 2 logits; [1 - p, p] with p = sigmoid(z) for a single logit."""
        if logits.shape[1] == 1:
            positive = torch.sigmoid(logits)
            return torch.cat((1.0 - positive, positive), dim=1)
        return F.softmax(logits, dim=-1)
