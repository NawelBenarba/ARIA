"""SELENA training with ARMLET's partition and evaluation interfaces.

Supports multi-class models (K logits, softmax) and binary models with a single logit
(num_classes=1, sigmoid), e.g. FairFace.
"""

import hashlib
import json
import os
import secrets
import tempfile
from copy import deepcopy
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from fluke import DDict, FlukeENV

from armlet.FL_pipeline.FL_algorithms import ArmletCentralizedFL


def _training_snapshot(loader):
    if loader.size != len(loader.tensors[0]):
        raise ValueError("SELENA requires the full canonical training partition.")
    features, labels = (
        tensor.detach().to(device="cpu", copy=True).contiguous()
        for tensor in loader.tensors[:2]
    )
    fingerprint = hashlib.sha256()
    for tensor in (features, labels):
        fingerprint.update(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        fingerprint.update(memoryview(tensor.numpy()).cast("B"))
    return features, labels, fingerprint.hexdigest()


def _private_assignment_seed(partition, k, l, output_dir, checkpoint_dir):
    # Private metadata directory: ARIA_SELENA_PRIVATE_DIR if set, else ~/.selena_private.
    root = os.environ.get("ARIA_SELENA_PRIVATE_DIR") or str(Path.home() / ".selena_private")
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.is_relative_to(Path(path).resolve()) for path in (output_dir, checkpoint_dir)):
        raise ValueError("SELENA metadata must be stored outside the public output directories.")

    metadata = {"partition_sha256": partition, "k": k, "l": l}
    replay = os.environ.get("ARIA_SELENA_REPLAY_METADATA")
    if replay:
        previous = json.loads(Path(replay).read_text())
        if any(previous.get(key) != value for key, value in metadata.items()):
            raise ValueError("SELENA replay metadata does not match the partition, K and L.")
        seed = previous.get("assignment_seed")
        if type(seed) is not int or not 0 <= seed < 2**128:
            raise ValueError("Invalid seed in SELENA replay metadata.")
    else:
        seed = secrets.randbits(128)

    directory = Path(tempfile.mkdtemp(prefix="selena-", dir=root))
    path = directory / "assignment.json"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        json.dump({**metadata, "assignment_seed": seed}, stream)
    return seed


def _sample_exclusions(n_rows, k, l, seed):
    rng = np.random.default_rng(seed)
    exclusions = np.empty((n_rows, l), dtype=np.int64)
    for row in exclusions:
        row[:] = rng.choice(k, size=l, replace=False)
    return torch.from_numpy(exclusions)


def _teacher_rows(exclusions, teacher_id):
    excluded = (exclusions == teacher_id).any(dim=1)
    return (~excluded).nonzero(as_tuple=True)[0], excluded.nonzero(as_tuple=True)[0]


def _training_batches(rows, batch_size):
    if rows.numel() < 2 or batch_size < 2:
        raise ValueError("SELENA requires at least two training rows and a batch size of at least two.")
    batches = list(rows[torch.randperm(rows.numel())].split(batch_size))
    if len(batches[-1]) == 1:
        singleton = batches.pop()
        batches[-1] = torch.cat((batches[-1], singleton))
    return batches


def _soft_cross_entropy(logits, targets):
    if logits.shape[1] == 1:
        # Binary single-logit model: BCE against the soft probability of the positive class.
        return F.binary_cross_entropy_with_logits(logits, targets)
    return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def _probabilities(logits):
    """Class probabilities: sigmoid for a single logit, softmax otherwise."""
    if logits.shape[1] == 1:
        return torch.sigmoid(logits.float())
    return F.softmax(logits, dim=1, dtype=torch.float32)


def _train_epoch(model, optimizer, features, targets, rows, batch_size, loss_fn, device):
    model.train()
    for batch in _training_batches(rows, batch_size):
        optimizer.zero_grad(set_to_none=True)
        logits = model(features[batch].to(device))
        loss = loss_fn(logits, targets[batch].to(device))
        loss.backward()
        optimizer.step()


@torch.no_grad()
def _accumulate_predictions(model, features, excluded, totals, counts, batch_size, device):
    model.eval()
    if excluded.numel() == 0:
        return
    for rows in excluded.split(batch_size):
        logits = model(features[rows].to(device))
        totals.index_add_(0, rows, _probabilities(logits).cpu())
        counts.index_add_(0, rows, torch.ones_like(rows))


class SelenaPipeline(ArmletCentralizedFL):
    def __init__(
        self, hyperparameters, n_clients, data_splitter, additional_data, selena, output_dir, **kwargs
    ):
        if n_clients != 1 or kwargs.get("resume"):
            raise ValueError("SELENA requires one client and a fresh start.")
        self.k = selena["k"]
        self.l = selena["l"]
        self.teacher_epochs = selena["teacher_epochs"]
        if not 1 <= self.l < self.k or self.teacher_epochs < 1:
            raise ValueError("SELENA requires 1 <= L < K and at least one teacher epoch.")
        self.output_dir = output_dir
        self._canonical_train = additional_data["server_train"]

        # ARMLET eagerly prepares MIA when constructing the server or client.
        target_hyperparameters = deepcopy(hyperparameters)
        self._audit_cfg = DDict(target_hyperparameters.pop("attack"))
        if not self._audit_cfg.attack_server_side or self._audit_cfg.attack_client_side:
            raise ValueError("SELENA uses server-side Shokri evaluation.")
        super().__init__(target_hyperparameters, n_clients, data_splitter, additional_data, **kwargs)

    def init_server(self, model, data, config):
        self._target_test = data
        return super().init_server(model, None, config)

    def _new_model_and_optimizer(self):
        model = hydra.utils.instantiate(self.hyper_params.model).to(self.server.device)
        optimizer, scheduler = self.clients[0]._optimizer_cfg(model)
        # Teachers use a fixed LR (scheduler ignored); the student steps the scheduler once per
        # epoch, like no_pruning. The shadow models retain their configured scheduler.
        return model, optimizer, scheduler

    def run(self, n_rounds, eligible_perc, finalize=True, **kwargs):
        if n_rounds < 1 or self.server.val_set is None:
            raise ValueError("SELENA requires student epochs and a target validation partition.")
        checkpoint_dir = FlukeENV().get_save_options()[0]
        if checkpoint_dir is None:
            raise ValueError("SELENA requires a student checkpoint directory.")
        if any(Path(checkpoint_dir).glob("*server.pth")):
            raise FileExistsError("The SELENA checkpoint directory already contains a server checkpoint.")

        features, labels, partition = _training_snapshot(self._canonical_train)
        seed = _private_assignment_seed(partition, self.k, self.l, self.output_dir, checkpoint_dir)
        exclusions = _sample_exclusions(len(features), self.k, self.l, seed)
        soft_targets = self._distill_targets(features, labels, exclusions)
        del exclusions

        # Shadow and attack models are trained once here; each student epoch is then attacked.
        self._build_attack_evaluator()
        student = self._fit_student(features, soft_targets, n_rounds)
        del soft_targets
        self.server.model = student.cpu()
        # ARMLET evaluates and serializes a zero-based round counter.
        self.server.rounds = n_rounds - 1
        self.save(path=checkpoint_dir, global_only=True, round=n_rounds)

    def _distill_targets(self, features, labels, exclusions):
        device = self.server.device
        batch_size = self.hyper_params.client.batch_size
        criterion = self.clients[0].hyper_params.loss_fn
        totals = torch.zeros((len(features), self.hyper_params.model.num_classes))
        counts = torch.zeros(len(features), dtype=torch.long)

        for teacher_id in range(self.k):
            permitted, excluded = _teacher_rows(exclusions, teacher_id)
            model, optimizer, _ = self._new_model_and_optimizer()
            for _ in range(self.teacher_epochs):
                _train_epoch(model, optimizer, features, labels, permitted, batch_size, criterion, device)
            _accumulate_predictions(model, features, excluded, totals, counts, batch_size, device)
            del model, optimizer
        if not torch.all(counts == self.l):
            raise RuntimeError("Every SELENA target must use exactly L excluded teacher predictions.")
        return totals.div_(self.l)

    def _fit_student(self, features, soft_targets, epochs):
        model, optimizer, scheduler = self._new_model_and_optimizer()
        evaluator = FlukeENV().get_evaluator()
        device = self.server.device
        batch_size = self.hyper_params.client.batch_size
        rows = torch.arange(len(features))

        for epoch in range(1, epochs + 1):
            _train_epoch(model, optimizer, features, soft_targets, rows, batch_size, _soft_cross_entropy, device)
            if scheduler is not None:
                scheduler.step()
            # Test utility + Shokri attack on the current student, logged as round `epoch`
            # (without the round callbacks that can save client state).
            self.server.model = model
            self.server.rounds = epoch - 1
            metrics = self.server.evaluate(evaluator, self.server.test_set)
            self.server.notify("server_evaluation", round=epoch, eval_type="global", evals=metrics)
        return model.eval()

    def _build_attack_evaluator(self):
        config = self._audit_cfg
        self.server.test_set = self._target_test
        self.server.attack_evaluator = hydra.utils.instantiate(
            config.eval,
            _recursive_=False,
            train_set=self._canonical_train,
            test_set=self.server.test_set,
            attack_cfg=config.exclude("eval", "attack_client_side", "attack_server_side"),
            shadow_data={
                split: self.other_server_data[f"shadow_server_{split}"]
                for split in ("train", "val", "test")
            },
            model_cfg=self.hyper_params.model,
            optimizer_cfg=self.clients[0]._optimizer_cfg,
            loss_fn=self.clients[0].hyper_params.loss_fn,
            device=self.server.device,
        )
