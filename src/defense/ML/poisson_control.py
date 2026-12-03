"""Non-private Adam control using the same Poisson sampler as Opacus DP-SGD."""
from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
from torch.nn import Module
from torch.utils.data import DataLoader

from fluke import DDict
from fluke.data import FastDataLoader
from fluke.utils.model import optimizer_to
from fluke.config import OptimizerConfigurator

from opacus.data_loader import DPDataLoader
from armlet.FL_pipeline.FL_algorithms import ArmletCentralizedFL, ArmletClient
import hydra


class NonPrivatePoissonClient(ArmletClient):
    """Run ordinary Adam on variable-sized Poisson batches."""

    def __init__(
        self,
        index: int,
        train_set: FastDataLoader | DataLoader,
        test_set: FastDataLoader | DataLoader,
        val_set: FastDataLoader | None,
        other_data: dict[str, FastDataLoader | DataLoader | None],
        optimizer_cfg: OptimizerConfigurator,
        loss_fn: Module,
        model_cfg,
        attack_cfg,
        local_epochs: int,
        fine_tuning_epochs: int = 0,
        clipping: float = 0,
        persistency: bool = True,
        **kwargs,
    ):
        super().__init__(
            index=index,
            train_set=train_set,
            test_set=test_set,
            val_set=val_set,
            other_data=other_data,
            optimizer_cfg=optimizer_cfg,
            loss_fn=loss_fn,
            model_cfg=model_cfg,
            attack_cfg=attack_cfg,
            local_epochs=local_epochs,
            fine_tuning_epochs=fine_tuning_epochs,
            clipping=clipping,
            persistency=persistency,
            **kwargs,
        )
        self.poisson_loader = None
        self.step_count: int = 0
        self.actual_dataset_len: int = 0
        self.sample_rate: float = 0.0

    def fit(self, override_local_epochs: int = 0) -> float:
        """Train on nonempty Poisson batches and return their mean loss."""
        epochs: int = (
            override_local_epochs if override_local_epochs > 0 else self.hyper_params.local_epochs
        )

        self.model.train()
        self.model.to(self.device)

        if self.optimizer is None:
            self.optimizer, self.scheduler = self._optimizer_cfg(self.model)
            optimizer_to(self.optimizer, str(self.device))

            if isinstance(self.train_set, FastDataLoader):
                raw_loader = self.train_set.as_dataloader()
            elif isinstance(self.train_set, DataLoader):
                raw_loader = self.train_set
            else:
                raise TypeError(f"Unsupported train_set type: {type(self.train_set)}")

            self.actual_dataset_len = len(raw_loader.dataset)
            batch_size = getattr(raw_loader, "batch_size", None) or getattr(self.train_set, "batch_size", 64)

            # Derive the sampling rate from loader length, as in DP-SGD.
            self.poisson_loader = DPDataLoader.from_data_loader(raw_loader)
            self.sample_rate = self.poisson_loader.sample_rate

            print(
                f"[Poisson Control Client {self.index}] Initialized Non-Private Poisson Loader: "
                f"N={self.actual_dataset_len}, target_batch_size={batch_size}, "
                f"sample_rate={self.sample_rate:.6f}, batches_per_epoch={len(self.poisson_loader)}"
            )
        else:
            optimizer_to(self.optimizer, str(self.device))

        running_loss = 0.0
        n_batches = 0
        total_samples_epoch = 0

        for _ in range(epochs):
            for batch in self.poisson_loader:
                X, y = batch[:2]
                batch_len = len(X)
                # Mean cross-entropy is undefined on an empty draw.
                if batch_len == 0:
                    continue

                X, y = X.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                y_hat = self.model(X)
                # Single-logit models (BCE) need y as [B, 1]; multi-class ones take [B].
                if y.dim() > 1 and y.size(-1) == 1 and y_hat.size(-1) != 1:
                    y = y.squeeze(-1)
                loss = self.hyper_params.loss_fn(y_hat, y)
                loss.backward()

                self.optimizer.step()
                self.step_count += 1
                running_loss += loss.item()
                n_batches += 1
                total_samples_epoch += batch_len

            if self.scheduler is not None:
                self.scheduler.step()

        avg_loss = running_loss / max(n_batches, 1)
        print(
            f"[Poisson Control Client {self.index} | Round {self._last_round}] "
            f"Batches: {n_batches}, Samples seen: {total_samples_epoch}, "
            f"Avg Loss: {avg_loss:.5f}, Cumulative Steps: {self.step_count}"
        )

        self.model.cpu()
        if self.optimizer is not None:
            optimizer_to(self.optimizer, "cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return avg_loss


class ArmletPoissonControlAlgorithm(ArmletCentralizedFL):
    """Use Poisson sampling in the non-private ARMLET control."""

    def get_client_class(self) -> type[NonPrivatePoissonClient]:
        """Return the Poisson control client class."""
        return NonPrivatePoissonClient

    def init_clients(
        self,
        clients_tr_data: list[FastDataLoader],
        clients_te_data: list[FastDataLoader],
        config: DDict,
    ) -> Sequence[NonPrivatePoissonClient]:
        """Initialize Poisson control clients converting FastDataLoader to Poisson loader."""
        self._fix_opt_cfg(config.optimizer)
        optimizer_cfg = OptimizerConfigurator(
            optimizer_cfg=config.optimizer,
            scheduler_cfg=config.scheduler,
        )
        loss = hydra.utils.instantiate(config.loss)
        attack_cfg = self.hyper_params.attack if "attack" in self.hyper_params.keys() else None

        clients = [
            self.get_client_class()(
                index=i,
                train_set=clients_tr_data[i],
                test_set=clients_te_data[i],
                val_set=self.clients_val[i],
                other_data={key: val[i] for key, val in self.other_clients_data.items()},
                optimizer_cfg=optimizer_cfg,
                loss_fn=deepcopy(loss),
                model_cfg=self.hyper_params.model,
                attack_cfg=attack_cfg,
                **config.exclude("optimizer", "loss", "batch_size", "scheduler"),
            )
            for i in range(self.n_clients)
        ]
        return clients
