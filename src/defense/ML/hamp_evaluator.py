"""Apply HAMP score replacement in ARMLET membership evaluation.

Both the attack training data (shadow-model outputs) and the target queries use
HAMP-protected scores, as in the original HAMP evaluation
"""
from __future__ import annotations

import torch
import torch.nn as nn

from armlet.attack.evaluator import MIAEvaluator
from armlet.attack.mia.shokri import ShokriMIA
from src.defense.ML.hamp_core import HampProtectedInferenceModel


class HampShokriMIA(ShokriMIA):
    """Shokri attack trained on HAMP-protected shadow-model outputs."""

    def __init__(
        self,
        *args,
        hamp_seed: int | None = None,
        hamp_eps: float = 1e-12,
        hamp_reference: str = "binary",
        hamp_image_mean: list[float] | None = None,
        hamp_image_std: list[float] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.hamp_eps = hamp_eps
        self.hamp_generator = torch.Generator().manual_seed(hamp_seed) if hamp_seed is not None else None
        self.hamp_reference = dict(
            reference=hamp_reference,
            image_mean=list(hamp_image_mean) if hamp_image_mean is not None else None,
            image_std=list(hamp_image_std) if hamp_image_std is not None else None,
        )

    def _compute_X_attack(self, model, dataloader):
        # Shadow models answer like the deployed HAMP model: scores replaced in rank order.
        protected = HampProtectedInferenceModel(
            model, generator=self.hamp_generator, eps=self.hamp_eps, **self.hamp_reference
        )
        return super()._compute_X_attack(protected, dataloader)


class HampMIAEvaluator(MIAEvaluator):
    """Wrap the target only when passing it to the attack evaluator."""

    def __init__(
        self,
        *args,
        seed: int | None = None,
        eps: float = 1e-12,
        reference: str = "binary",
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.seed = seed
        self.eps = eps
        self.reference = dict(
            reference=reference,
            image_mean=list(image_mean) if image_mean is not None else None,
            image_std=list(image_std) if image_std is not None else None,
        )
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None
        self.protected_model: HampProtectedInferenceModel | None = None

    @torch.no_grad()
    def evaluate(
        self,
        round: int,
        model: nn.Module,
        device: torch.device = torch.device("cpu"),
    ) -> dict:
        """Evaluate the attack with protected target scores."""
        if (round != 1) and (round % self.eval_every != 0):
            return {}

        if (model is None) or (self.attack_data_loader is None):
            return {}

        if round < self.eval_min_epoch:
            return {}

        if self.protected_model is None or self.protected_model.base_model is not model:
            self.protected_model = HampProtectedInferenceModel(
                model,
                generator=self.generator,
                eps=self.eps,
                **self.reference,
            )

        return super().evaluate(round=round, model=self.protected_model, device=device)
