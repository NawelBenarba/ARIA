"""Opacus DP-SGD clients for ARMLET.

References: Abadi et al. (CCS 2016) and Yousefpour et al. (2021).
"""
from __future__ import annotations

from copy import deepcopy
from typing import Sequence

from torch.nn import Module
from torch.utils.data import DataLoader

from fluke.comm import Message
from fluke.data import FastDataLoader
from fluke.utils import clear_cuda_cache
from fluke.utils.model import optimizer_to, safe_load_state_dict
from fluke.config import OptimizerConfigurator
from fluke import DDict
import hydra

from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager

from armlet.FL_pipeline.FL_algorithms import ArmletCentralizedFL, ArmletClient


class DPSGDClient(ArmletClient):
    """Reuse the Opacus engine and accountant across local rounds."""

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
        dpsgd_cfg: dict | None = None,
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
        self.dpsgd_cfg: dict = dpsgd_cfg or {}
        self.privacy_engine: PrivacyEngine | None = None
        self.dp_loader = None
        self.step_count: int = 0
        self.cumulative_epsilons: list[tuple[int, float, float, int]] = []
        self.actual_dataset_len: int = 0
        self.batch_size: int = getattr(self.train_set, "batch_size", 64)
        self.effective_sample_rate: float = 0.0

    def receive_model(self) -> None:
        """Load server weights into the underlying module without replacing the wrapper."""
        msg = self.channel.receive(self.index, "server", msg_type="model")
        if self.model is None:
            self.model = msg.payload
        else:
            target_model = self.model._module if hasattr(self.model, "_module") else self.model
            safe_load_state_dict(target_model, msg.payload.state_dict())

    def send_model(self) -> None:
        """Send the underlying model without the Opacus wrapper."""
        target_model = self.model._module if hasattr(self.model, "_module") else self.model
        self.channel.send(
            Message(target_model, "model", self.index, inmemory=None),
            "server",
        )

    def fit(self, override_local_epochs: int = 0) -> float:
        """Run local Opacus updates and return the mean raw batch loss."""
        epochs: int = (
            override_local_epochs if override_local_epochs > 0 else self.hyper_params.local_epochs
        )

        self.model.train()
        self.model.to(self.device)

        if self.privacy_engine is None:
            self.optimizer, self.scheduler = self._optimizer_cfg(self.model)
            optimizer_to(self.optimizer, str(self.device))

            # Convert FastDataLoader to standard PyTorch DataLoader for Poisson sampling
            if isinstance(self.train_set, FastDataLoader):
                data_loader = self.train_set.as_dataloader()
            elif isinstance(self.train_set, DataLoader):
                data_loader = self.train_set
            else:
                raise TypeError(f"Unsupported train_set type for DP-SGD: {type(self.train_set)}")

            self.actual_dataset_len = len(data_loader.dataset)
            self.batch_size = getattr(data_loader, "batch_size", None) or getattr(self.train_set, "batch_size", 64)

            noise_multiplier = float(self.dpsgd_cfg.get("noise_multiplier", 1.0))
            max_grad_norm = float(self.dpsgd_cfg.get("max_grad_norm", 1.0))
            accountant = str(self.dpsgd_cfg.get("accountant", "rdp"))
            secure_mode = bool(self.dpsgd_cfg.get("secure_mode", False))
            poisson_sampling = bool(self.dpsgd_cfg.get("poisson_sampling", True))

            self.privacy_engine = PrivacyEngine(
                accountant=accountant,
                secure_mode=secure_mode,
            )

            self.model, self.optimizer, self.dp_loader = self.privacy_engine.make_private(
                module=self.model,
                optimizer=self.optimizer,
                data_loader=data_loader,
                noise_multiplier=noise_multiplier,
                max_grad_norm=max_grad_norm,
                poisson_sampling=poisson_sampling,
            )

            self.effective_sample_rate = 1 / len(self.dp_loader)

            print(
                f"[DP-SGD Client {self.index}] Initialized Opacus PrivacyEngine: "
                f"noise_multiplier={noise_multiplier}, max_grad_norm={max_grad_norm}, "
                f"dataset_size={self.actual_dataset_len}, sample_rate={self.effective_sample_rate:.12g}, "
                f"accountant={accountant}, secure_mode={secure_mode}, poisson={poisson_sampling}"
            )
        else:
            optimizer_to(self.optimizer, str(self.device))

        running_loss = 0.0
        n_batches = 0
        # Optional dpsgd.max_physical_batch_size: feed each logical (Poisson) batch to the GPU in chunks
        # of at most that many samples, to bound the memory of the per-sample gradients (large models).
        # Opacus accumulates the clipped per-sample gradients over the chunks, then adds the noise and
        # steps once per logical batch: same update and same privacy accounting, only slower.
        # Not set (e.g. Purchase): the original loop below, one logical batch at a time.
        max_physical_batch_size = self.dpsgd_cfg.get("max_physical_batch_size")
        for _ in range(epochs):
            if max_physical_batch_size:
                with BatchMemoryManager(
                    data_loader=self.dp_loader,
                    max_physical_batch_size=int(max_physical_batch_size),
                    optimizer=self.optimizer,
                ) as memory_safe_loader:
                    batch_loss, batch_len = 0.0, 0
                    for X, y in memory_safe_loader:
                        X, y = X.to(self.device), y.to(self.device)
                        self.optimizer.zero_grad()
                        y_hat = self.model(X)
                        loss = self.hyper_params.loss_fn(y_hat, y)
                        loss.backward()
                        self.optimizer.step()
                        if len(y) > 0:
                            batch_loss += loss.item() * len(y)
                            batch_len += len(y)
                        # Log per logical batch, as the loop below: the step and its loss (mean over
                        # all its samples) are counted once the optimizer has really stepped.
                        if not self.optimizer._is_last_step_skipped:
                            self.step_count += 1
                            running_loss += batch_loss / max(batch_len, 1)
                            n_batches += 1
                            batch_loss, batch_len = 0.0, 0
            else:
                for X, y in self.dp_loader:
                    X, y = X.to(self.device), y.to(self.device)
                    self.optimizer.zero_grad()
                    y_hat = self.model(X)
                    loss = self.hyper_params.loss_fn(y_hat, y)
                    loss.backward()
                    self.optimizer.step()
                    self.step_count += 1
                    running_loss += loss.item()
                    n_batches += 1

            if self.scheduler is not None:
                self.scheduler.step()

        delta = float(self.dpsgd_cfg.get("delta", 1e-6))
        eps = self.privacy_engine.get_epsilon(delta=delta)
        self.cumulative_epsilons.append((self._last_round, eps, delta, self.step_count))
        # Saved in results.json under custom_fields[<round>]["dpsgd_client_<index>"]
        # (cumulative epsilon up to this round; the last round holds the final budget).
        self.notify(
            event="track_item",
            round=self._last_round,
            item=f"dpsgd_client_{self.index}",
            value={
                "epsilon": float(eps),
                "delta": delta,
                "noise_multiplier": float(self.dpsgd_cfg.get("noise_multiplier", float("nan"))),
                "max_grad_norm": float(self.dpsgd_cfg.get("max_grad_norm", float("nan"))),
                "n_train": int(self.actual_dataset_len),
                "batch_size": int(self.batch_size),
                "sample_rate": float(self.effective_sample_rate),
                "steps": int(self.step_count),
            },
        )

        print(
            f"[DP-SGD Client {self.index} | Round {self._last_round}] "
            f"Batches this round: {n_batches} | Cumulative steps: {self.step_count} | "
            f"Privacy: ε = {eps:.5f} (δ = {delta})"
        )

        running_loss = running_loss / max(n_batches, 1)
        self.model.cpu()
        if self.optimizer is not None:
            optimizer_to(self.optimizer, "cpu")

        clear_cuda_cache()
        return running_loss


class ArmletDPSGDAlgorithm(ArmletCentralizedFL):
    """Use Opacus clients in the centralized ARMLET algorithm."""

    def __init__(self, *args, **kwargs):
        self.dpsgd_cfg = kwargs.pop("dpsgd", {})
        if hasattr(self.dpsgd_cfg, "copy"):
            self.dpsgd_cfg = dict(self.dpsgd_cfg)
        super().__init__(*args, **kwargs)

    def get_client_class(self) -> type[ArmletDPSGDClient]:
        """Return the DP-SGD client class."""
        return ArmletDPSGDClient

    def init_clients(
        self,
        clients_tr_data: list[FastDataLoader],
        clients_te_data: list[FastDataLoader],
        config: DDict,
    ) -> Sequence[ArmletDPSGDClient]:
        """Initialize DP-SGD clients with dpsgd_cfg passed as keyword argument."""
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
                dpsgd_cfg=self.dpsgd_cfg,
                **config.exclude("optimizer", "loss", "batch_size", "scheduler"),
            )
            for i in range(self.n_clients)
        ]
        return clients

    def run(self, n_rounds: int, eligible_perc: float, finalize: bool = True, **kwargs) -> None:
        """Run DP-SGD training and report final cumulative privacy budget."""
        super().run(n_rounds=n_rounds, eligible_perc=eligible_perc, finalize=finalize, **kwargs)

        print("DP-SGD privacy accounting")
        for i, client in enumerate(self.clients):
            if isinstance(client, ArmletDPSGDClient) and client.cumulative_epsilons:
                last_round, final_eps, delta, total_steps = client.cumulative_epsilons[-1]
                print(f"Client {i}:")
                print(f"  Training population N: {client.actual_dataset_len}")
                print(f"  Batch size B:         {client.batch_size}")
                print(f"  Sampling ratio q:     {client.effective_sample_rate:.6f}")
                print(f"  Total DP-SGD steps:   {total_steps}")
                print(f"  Total rounds:         {last_round}")
                print(f"  Final Privacy Budget: ε = {final_eps:.5f} (δ = {delta})")
