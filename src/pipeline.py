
from pathlib import Path
from typing import Any
import copy
import itertools
import os

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from fluke import FlukeENV
from armlet.FL_pipeline.FL_algorithms import ArmletCentralizedFL
from nni.algorithms.compression.v2.pytorch.base.pruner import PrunerModuleWrapper

from src.defense.ML import AriaDefenseClient
from src.pruning import allow_full_model_loading, get_pruner, slim
from src.utils.logger import INIT_WEIGHTS_FILE


class AriaMLPipeline(ArmletCentralizedFL):

    def __init__(
        self,
        *args: Any,
        pruning,
        output_dir: str,
        **kwargs: Any,
    ) -> None:

        super().__init__(*args, **kwargs)

        self.output_dir = Path(output_dir)
        self.models_dir = self.output_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

        if pruning is None:
            raise ValueError(
                "This pipeline requires a pruning configuration."
            )
        self.pruning_cfg = pruning

        self._resume_requested = bool(kwargs.get("resume"))
        self._resume_path = kwargs["resume"]["path"] if self._resume_requested else None
        if not self._resume_requested:
            raise ValueError(
                "This pipeline requires an ARMLET checkpoint through method.resume.path."
            )

        if len(self.clients) != 1:
            raise ValueError(
                "This pipeline is only working with one client (standard ML, not FL)."
            )
        
        if self.server.rounds <= 0:
            raise RuntimeError(
                "The resumed ARMLET checkpoint does not contain a valid "
                "completed-round counter."
            )

    def get_client_class(self):
        return AriaDefenseClient

    def run(self, n_rounds, eligible_perc, finalize=True, **kwargs) -> None:

        # Phase 2: pruning and fine-tuning

        print(
            "[Staged pruning pipeline] Loaded no_pruning checkpoint at round "
            f"{self.server.rounds}."
        )

        client = self.clients[0]
        loss_fn = self.server.loss_fn
        loss_fn = copy.deepcopy(loss_fn).to(self.server.device)
        model = copy.deepcopy(self.server.model).to(self.server.device)
        self._best_accuracy = 0.0

        strategy = self.pruning_cfg["strategy"]
        if strategy == "oneshot":
            model, masks = self._run_oneshot(client, model, loss_fn)
        elif strategy == "agp":
            model, masks = self._run_agp(client, model, loss_fn)
        elif strategy == "lottery_ticket":
            model, masks = self._run_lottery_ticket(client, model, loss_fn)
        elif strategy == "lottery_ticket_no_rewind":
            model, masks = self._run_lottery_ticket_no_rewind(client, model, loss_fn)
        else:
            raise ValueError(f"Unknown pruning strategy '{strategy}'.")

        print(f"Best fine-tune test accuracy: {self._best_accuracy:.4f}")
        self.server.model = model
        self._export(model, masks)

    def _run_oneshot(self, client, model, loss_fn):
        """Prune once with the algorithm's basic pruner, then fine-tune `epochs` epochs."""
        client.notify("start_pruning_init_compress", client_id=client.index)
        pruner = get_pruner(
            self.pruning_cfg, model, **self._runtime_pruner_params(client, model, loss_fn)
        )
        model, masks = pruner.compress()
        client.notify(
            "end_pruning_init_compress",
            client_id=client.index,
            round=self.server.rounds+1,
            pruning_cfg=self.pruning_cfg,
        )

        self._fine_tune(client, model, loss_fn)
        pruner._unwrap_model()
        return model, masks

    def _run_agp(self, client, model, loss_fn):
        """
        NNI AGPPruner: for k = 0..total_iteration, prune up to s * (1 - (1 - k/K)^3)
        (previous masks are kept), then call the finetuner.
        Step k = 0 has sparsity 0 (nothing pruned): its fine-tuning is skipped, so the
        model gets exactly total_iteration x `epochs` epochs of fine-tuning.
        """
        steps = _PruningStepNotifier(self, client, n_steps=self.pruning_cfg["total_iteration"] + 1)

        def finetuner(wrapped_model):
            steps.end()
            if _is_dense(wrapped_model):
                print("[Staged pruning pipeline] AGP step 0 prunes nothing: skipping its fine-tuning.")
            else:
                self._fine_tune(client, wrapped_model, loss_fn)
            steps.start()

        pruner = get_pruner(
            self.pruning_cfg,
            model,
            finetuner=finetuner,
            log_dir=str(self.output_dir / "nni_pruning"),
            **self._runtime_pruner_params(client, model, loss_fn),
        )
        steps.start()
        with allow_full_model_loading():
            pruner.compress()
            # No evaluator → the "best" result is the last iteration's
            _, model, masks, _, _ = pruner.get_best_result()
        steps.end()
        return model, masks

    def _run_lottery_ticket(self, client, model, loss_fn):
        """
        NNI LotteryTicketPruner (reset_weight=True), started from theta_0. Each of the
        total_iteration rounds: train (finetuner) → prune (geometric schedule,
        s_k = 1 - (1 - s)^(k/K), previous masks kept) → rewind the weights to theta_0.
        The result is the winning ticket (theta_0 + final masks), trained for `epochs` epochs.

        Round 1 trains the dense network from theta_0, which is exactly the no_pruning run:
        its finetuner loads the trained no_pruning weights instead of retraining.
        """
        trained_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(self._load_init_weights())

        steps = _PruningStepNotifier(self, client, n_steps=self.pruning_cfg["total_iteration"])
        pruner = None

        def finetuner(wrapped_model):
            steps.end()
            if _is_dense(wrapped_model):
                print("[Staged pruning pipeline] Lottery ticket round 1: using the trained no_pruning weights.")
                pruner.pruner._unwrap_model()
                wrapped_model.load_state_dict(trained_state)
                pruner.pruner._wrap_model()
            else:
                self._fine_tune(client, wrapped_model, loss_fn)
            steps.start()

        pruner = get_pruner(
            self.pruning_cfg,
            model,
            finetuner=finetuner,
            log_dir=str(self.output_dir / "nni_pruning"),
            **self._runtime_pruner_params(client, model, loss_fn),
        )
        with allow_full_model_loading():
            pruner.compress()
            # No evaluator → the "best" result is the last iteration's
            _, model, masks, _, _ = pruner.get_best_result()
        steps.end()

        print("[Staged pruning pipeline] Training the final ticket.")
        self._fine_tune(client, model, loss_fn, masks)
        return model, masks

    def _run_lottery_ticket_no_rewind(self, client, model, loss_fn):
        """
        NNI LotteryTicketPruner (reset_weight=False), started from the trained no_pruning
        weights. Each of the total_iteration rounds: prune (geometric schedule,
        s_k = 1 - (1 - s)^(k/K), previous masks kept) → fine-tune (finetuner), with no
        rewinding and no final ticket training: the iterative pruning of WeMeM.
        Every round prunes (k starts at 1), so every round is fine-tuned.
        """
        steps = _PruningStepNotifier(self, client, n_steps=self.pruning_cfg["total_iteration"])

        def finetuner(wrapped_model):
            steps.end()
            self._fine_tune(client, wrapped_model, loss_fn)
            steps.start()

        pruner = get_pruner(
            self.pruning_cfg,
            model,
            finetuner=finetuner,
            log_dir=str(self.output_dir / "nni_pruning"),
            **self._runtime_pruner_params(client, model, loss_fn),
        )
        steps.start()
        with allow_full_model_loading():
            pruner.compress()
            # No evaluator → the "best" result is the last iteration's
            _, model, masks, _, _ = pruner.get_best_result()
        steps.end()
        return model, masks

    def _fine_tune(self, client, model, loss_fn, masks=None) -> None:
        """
        Fine-tune for `epochs` epochs with a fresh optimizer, keeping pruned weights at 0.
        `masks` is needed only when the model is not wrapped by NNI.
        """
        client.notify("start_fine_tuning", client_id=client.index, round=self.server.rounds + 1)
        # Do NOT call export_model() here: it would unwrap NNI modules and
        # allow the optimizer to freely restore pruned weights during fine-tuning.
        #
        # Instead, register backward hooks directly on each pruned parameter.
        # Whenever loss.backward() is called inside any defense's fit_one_epoch(),
        # PyTorch will automatically zero the gradients for pruned positions
        # before optimizer.step(), keeping those weights at zero throughout
        # the entire fine-tuning stage — without touching any defense module.
        hook_handles = _freeze_pruned_weights(model, masks)
        optimizer, scheduler = client._optimizer_cfg(model)
        # A cosine schedule restarts over the fine-tuning epochs (the baseline's T_max is its n_rounds);
        # other schedulers are not stepped, so their fine-tuning LR stays constant
        if isinstance(scheduler, CosineAnnealingLR):
            scheduler = CosineAnnealingLR(optimizer, T_max=self.pruning_cfg["epochs"], eta_min=scheduler.eta_min)
        else:
            scheduler = None
        for epoch in range(self.pruning_cfg["epochs"]):
            test_accuracy = self._fine_tune_epoch(client, model, optimizer, loss_fn, epoch)
            self._best_accuracy = max(self._best_accuracy, test_accuracy)
            if scheduler is not None:
                scheduler.step()
        for handle in hook_handles:
            handle.remove()
        client.notify("end_fine_tuning", client_id=client.index)

    def _fine_tune_epoch(self, client, model, optimizer, loss_fn, epoch) -> float:
        """One fine-tuning epoch with the client's defense, then server evaluation.
        Returns the test accuracy."""
        model.train()
        train_accuracy, train_loss = client._defense_fn(
            model=model,
            train_loader=client.train_set,
            optimizer=optimizer,
            criterion=loss_fn,
            device=self.server.device,
            epoch=epoch,
            cfg=client._defense_cfg,
        )
        client.notify(event="track_item", round=self.server.rounds + 1, item="train_accuracy", value=train_accuracy)
        client.notify(event="track_item", round=self.server.rounds + 1, item="train_loss", value=train_loss)
        client.notify(
            "end_fit",
            round= self.server.rounds+1,
            client_id=client.index,
            model=model,
            loss=train_loss,
        )

        self.server.model = model
        self.server._compute_evaluation(round=self.server.rounds, eligible=[])
        self.server.notify(event="end_round", round=self.server.rounds+1)
        self.server.rounds += 1

        # Metrics are stored in the logger tracker, keyed by integer round
        test_accuracy = FlukeENV().get_logger().tracker["global"][self.server.rounds]["accuracy"]
        print(f"Test accuracy: {test_accuracy:.4f}")
        return test_accuracy

    def _runtime_pruner_params(self, client, model, loss_fn) -> dict:
        """
        Pruner arguments that cannot come from the YAML (only SlimPruner needs any).
        The sparsifying training of SlimPruner uses the same per-epoch training, optimizer
        (class + hyperparameters) and loss as the fine-tuning; NNI adds the L1 penalty
        on BN gamma to the loss. `model` must not be wrapped by NNI here.
        """
        if self.pruning_cfg["algorithm"] != "slim":
            return {}

        epochs = itertools.count()

        def trainer(model, optimizer, criterion):
            # NNI passes the penalized loss as a plain function; give it the loss module's
            # type so the defenses' isinstance checks (e.g. BCEWithLogitsLoss) still hold.
            penalized_loss = copy.copy(loss_fn)
            penalized_loss.forward = criterion
            model.train()
            client._defense_fn(
                model=model,
                train_loader=client.train_set,
                optimizer=optimizer,
                criterion=penalized_loss,
                device=self.server.device,
                epoch=next(epochs),
                cfg=client._defense_cfg,
            )

        return {
            "trainer": trainer,
            "traced_optimizer": slim.make_traced_optimizer(client._optimizer_cfg, model),
            "criterion": loss_fn,
        }

    def _load_init_weights(self) -> dict:
        """Weights at initialization (theta_0) saved by AriaLog during the no_pruning run."""
        init_path = Path(self._resume_path) / INIT_WEIGHTS_FILE
        if not init_path.exists():
            raise FileNotFoundError(
                "The lottery ticket strategy rewinds to the weights at initialization, "
                f"expected at {init_path}. Re-run the no_pruning: AriaLog saves them at the start "
                "of round 1."
            )
        return torch.load(init_path, weights_only=True, map_location=self.server.device)

    def _export(self, model, masks) -> None:
        """Save the final pruned model (masks baked into the weights) and its masks,
        in the same format as NNI's Pruner.export_model()."""
        _apply_masks(_masked_parameters(model, masks))
        torch.save(model.state_dict(), os.path.join(self.models_dir, "pruned_finetuned_final.pth"))
        torch.save(masks, os.path.join(self.models_dir, "pruned_mask_final.pth"))


class _PruningStepNotifier:
    """
    Emits the logger's pruning-time events around each NNI pruning step: the first step
    as start/end_pruning_init_compress, the following ones as start/end_pruning_iter.
    NNI's iterative pruners run their steps internally, so start()/end() are called
    from the finetuner and around .compress().
    """

    def __init__(self, pipeline, client, n_steps: int):
        self.pipeline = pipeline
        self.client = client
        self.n_steps = n_steps
        self.n_started = 0
        self.pending = False

    def start(self):
        if self.n_started == self.n_steps:
            return
        event = "start_pruning_init_compress" if self.n_started == 0 else "start_pruning_iter"
        self.client.notify(event, client_id=self.client.index)
        self.n_started += 1
        self.pending = True

    def end(self):
        if not self.pending:
            return
        round = self.pipeline.server.rounds + 1
        if self.n_started == 1:
            self.client.notify(
                "end_pruning_init_compress",
                client_id=self.client.index,
                round=round,
                pruning_cfg=self.pipeline.pruning_cfg,
            )
        else:
            self.client.notify(
                "end_pruning_iter",
                client_id=self.client.index,
                round=round,
                prune_iter=self.n_started - 1,
            )
        self.pending = False


def _masked_parameters(model, masks=None) -> list:
    """
    (parameter, mask) pairs of the pruned layers. Read from the NNI wrappers when the
    model is wrapped, or from `masks` ({layer_name: {"weight": mask, "bias": mask}})
    when it is not.
    """
    pairs = []
    if masks is None:
        for module in model.modules():
            if isinstance(module, PrunerModuleWrapper):
                pairs.append((module.module.weight, module.weight_mask))
                if module.module.bias is not None and module.bias_mask is not None:
                    pairs.append((module.module.bias, module.bias_mask))
    else:
        modules = dict(model.named_modules())
        for name, layer_masks in masks.items():
            for param_name, mask in layer_masks.items():
                param = getattr(modules[name], param_name, None)
                if param is not None and mask is not None:
                    pairs.append((param, mask))
    return pairs


def _apply_masks(masked_parameters) -> None:
    with torch.no_grad():
        for param, mask in masked_parameters:
            param.mul_(mask.to(param.device))


def _freeze_pruned_weights(model, masks=None) -> list:
    """Zero the pruned weights and their gradients, so the optimizer never revives them.
    Returns the hook handles."""
    masked_parameters = _masked_parameters(model, masks)
    _apply_masks(masked_parameters)
    return [
        param.register_hook(lambda grad, mask=mask.to(param.device): grad * mask)
        for param, mask in masked_parameters
    ]


def _is_dense(wrapped_model) -> bool:
    """True if no weight is pruned in the NNI-wrapped model."""
    return all(
        bool(module.weight_mask.all())
        for module in wrapped_model.modules()
        if isinstance(module, PrunerModuleWrapper)
    )
