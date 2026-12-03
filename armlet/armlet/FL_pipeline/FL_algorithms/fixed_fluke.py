from typing import Any
import os

import torch
from torch.nn import Module

from fluke.algorithms import CentralizedFL
from fluke.client import Client
from fluke.server import Server
from fluke.utils import clear_cuda_cache
from fluke.utils.model import optimizer_to


class FixedFlukeClient(Client):

   # Fix fluke bug by passing the model to the device before initializing the optimizer
    def load(self, path: str, model: Module) -> dict[str, Any]:
        """Load the client state from a file.

        Args:
            path (str): The path to the file where the client state is saved.
            model (torch.nn.Module): The model to use for the client.

        Returns:
            dict: The loaded client state.
        """
        state = torch.load(path, weights_only=True)
        if state["modopt"]["model"] is not None:
            self.model = model.to(self.device)
            self.optimizer, self.scheduler = self._optimizer_cfg(self.model)
            self._modopt.load_state_dict(state["modopt"])
            self.model.cpu()
        else:
            self.model = None

        self._index = state["index"]
        self._last_round = state["last_round"]
        return state

    def fit(self, override_local_epochs: int = 0) -> float:
        """Client's local training procedure.

        Args:
            override_local_epochs (int, optional): Overrides the number of local epochs,
                by default 0 (use the default number of local epochs as in
                ``hyper_params.local_epochs``).

        Returns:
            float: The average loss of the model during the training.
        """
        epochs: int = (
            override_local_epochs if override_local_epochs > 0 else self.hyper_params.local_epochs
        )

        self.model.train()
        self.model.to(self.device)

        if self.optimizer is None:
            self.optimizer, self.scheduler = self._optimizer_cfg(self.model)
        else:
            optimizer_to(self.optimizer, str(self.device))

        running_loss = 0.0
        for _ in range(epochs):
            for _, (X, y) in enumerate(self.train_set):
                X, y = X.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                y_hat = self.model(X)
                loss = self.hyper_params.loss_fn(y_hat, y)
                loss.backward()
                self._clip_grads(self.model)
                self.optimizer.step()
                running_loss += loss.item()
            self.scheduler.step()

        running_loss /= epochs * len(self.train_set)
        self.model.cpu()

        # Move optimizer to cpu
        if self.optimizer is not None:
            optimizer_to(self.optimizer, "cpu")

        clear_cuda_cache()
        return running_loss


class FixedFlukeServer(Server):

    def load(self, path: str) -> dict[str, Any]:
        state = super().load(path)
        self.rounds +=1 # fix Fluke bug
        return state

class FixedFlukeCentralizedFL(CentralizedFL):

    def save(self, path: str, global_only: bool = False, round: int | None = None) -> str:
        """Save the algorithm state into files in the specified directory.

        Args:
            path (str): Path to the folder where the algorithm state will be saved.
            global_only (bool, optional): Whether to save only the global model. Defaults to
                ``False``.
            round (int, optional): Round number. Defaults to ``None``.

        Returns:
            str: Path to the folder where the algorithm state was saved.
        """

        assert path is not None

        if not os.path.exists(path):
            os.makedirs(path)

        prefix = f"r{str(round).zfill(4)}_" if round is not None else ""
        self.server.save(os.path.join(path, f"{prefix}server.pth"))
        if not global_only:
            for i, client in enumerate(self.clients):
                client.save(os.path.join(path, f"{prefix}client_{i}.pth"))

        return path
