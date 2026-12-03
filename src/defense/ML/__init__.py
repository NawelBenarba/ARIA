"""
ARIA Defense Module
====================
Registry of all WeMeM-style defense techniques for fine-tuning.

Each defense lives in its own file (one-file-per-method pattern) and exposes
a single `fit_one_epoch()` function with this uniform signature:

    fit_one_epoch(model, train_loader, optimizer, criterion,
                  device, epoch, cfg, **extra_kwargs) -> tuple[float, float]

A defense that needs per-run state (e.g. WeMeM's mem-score ranking) also exposes
`init_state(train_set, cfg) -> dict`: the client builds it once, before anything
iterates the training set, and passes it to fit_one_epoch() as `state`.
"""

from functools import partial
from typing import Any

from torch import nn
from torch.utils.data import DataLoader

from fluke.config import OptimizerConfigurator
from fluke.data import FastDataLoader
from fluke.utils import clear_cuda_cache
from fluke.utils.model import optimizer_to

from armlet.FL_pipeline.FL_algorithms import ArmletClient

from src.defense.ML import no_defense, WeMeM, PPB


# Maps defense_name (used in YAML configs and CLI) → module with fit_one_epoch()
DEFENSE_REGISTRY = {
    "no_defense": no_defense,
    "wemem": WeMeM,
    "ppb": PPB,
}

ADV_DEFENSES = set()


class AriaDefenseClient(ArmletClient):

    def __init__(
        self,
        index: int,
        train_set: FastDataLoader | DataLoader,
        test_set: FastDataLoader | DataLoader,
        val_set: FastDataLoader | None,
        other_data: dict,
        optimizer_cfg: OptimizerConfigurator,
        loss_fn: nn.Module,
        model_cfg,
        attack_cfg,
        defense,
        local_epochs: int,
        fine_tuning_epochs: int = 0,
        clipping: float = 0,
        persistency: bool = True,
        **kwargs: Any,
    ) -> None:
        # The experiment reports server MIA metrics only, so do not construct a
        # second attack evaluator for the client.
        super().__init__(
            index=index,
            train_set=train_set,
            test_set=test_set,
            val_set=val_set,
            other_data=other_data,
            optimizer_cfg=optimizer_cfg,
            loss_fn=loss_fn,
            model_cfg=model_cfg,
            attack_cfg=None,
            local_epochs=local_epochs,
            fine_tuning_epochs=fine_tuning_epochs,
            clipping=clipping,
            persistency=persistency,
            **kwargs,
        )

        self._defense_cfg = defense
        self._defense_fn = get_defense_fn(defense.name)
        defense_module = DEFENSE_REGISTRY[defense.name]
        if hasattr(defense_module, "init_state"):
            self._defense_fn = partial(self._defense_fn, state=defense_module.init_state(train_set, defense))
        print(f"[Staged pruning pipeline] Selected defense: {defense.name}")

    def fit(self, override_local_epochs: int = 0) -> float:

        epochs = (
            override_local_epochs
            if override_local_epochs > 0
            else self.hyper_params.local_epochs
        )
        self.model.train()
        self.model.to(self.device)

        if self.optimizer is None:
            self.optimizer, self.scheduler = self._optimizer_cfg(self.model)
        else:
            optimizer_to(self.optimizer, str(self.device))

        total_loss = 0.0
        for epoch in range(epochs):
            _, loss = self._defense_fn(
                model=self.model,
                train_loader=self.train_set,
                optimizer=self.optimizer,
                criterion=self.hyper_params.loss_fn,
                device=str(self.device),
                epoch=epoch,
                cfg=self._defense_cfg,
            )
            total_loss += loss
            if self.scheduler is not None:
                self.scheduler.step()

        self.model.cpu()

        # Move optimizer to cpu
        if self.optimizer is not None:
            optimizer_to(self.optimizer, "cpu")

        clear_cuda_cache()
        return total_loss / max(epochs, 1)


def get_defense_fn(defense_name: str):
    if defense_name not in DEFENSE_REGISTRY:
        raise ValueError(
            f"Unknown defense '{defense_name}'. "
            f"Available: {sorted(DEFENSE_REGISTRY.keys())}"
        )
    return DEFENSE_REGISTRY[defense_name].fit_one_epoch
