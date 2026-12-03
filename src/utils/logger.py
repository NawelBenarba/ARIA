import json
import os
import socket
import time
from datetime import datetime

import torch

from fluke import FlukeENV
from armlet.utils.log import ArmletLog, _calculate_model_size_in_bits, _calculate_n_model_params
from armlet.audit.auditor import OnlineAuditor

# Weights at initialization (theta_0), saved in the no_pruning's models/ directory
INIT_WEIGHTS_FILE = "init_server.pth"

# Where/when a run ran (host, GPU, start/end, duration), saved next to results.json
RUN_INFO_FILE = "run_info.json"


class AriaLog(ArmletLog):

    def __init__(
        self,
        log_dir: str | None = None,
        comm_costs_tracker : dict = {},
        metric_target : dict = {},
        auditor: OnlineAuditor | None = None,
        **kwargs,
    ):
        super().__init__(log_dir, comm_costs_tracker, metric_target, auditor)
        self.start_pruning_init_compress_time = {}
        self.start_pruning_iter_time = {}
        self.start_fine_tuning_time = {}
        self.start_fine_tuning_round = {}
        self.total_fine_tuning_time = 0.0  # sum over all the fine-tuning stages of the run
        self._error = None
        self._start_time = time.time()  # once per run, after data loading and model setup

    def log(self, message: str) -> None:
        # ARMLET logs "Error: ..." just before closing the logger of a crashed run
        if isinstance(message, str) and message.startswith("Error:"):
            self._error = message
        return super().log(message)

    def close(self) -> None:
        self._save_run_info()
        return super().close()

    def _save_run_info(self) -> None:
        """Write run_info.json (host, GPU, start/end time, duration) next to results.json."""
        if self.log_dir is None:
            return
        start, end = self._start_time, time.time()
        cuda = torch.cuda.is_available()
        info = {
            "host": socket.gethostname(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": torch.cuda.get_device_name(torch.cuda.current_device()) if cuda else None,
            "oar_job_id": os.environ.get("OAR_JOB_ID"),
            "start": datetime.fromtimestamp(start).isoformat(timespec="seconds"),
            "end": datetime.fromtimestamp(end).isoformat(timespec="seconds"),
            "duration_s": round(end - start, 1),
            "status": "failed" if self._error else "completed",
            "error": self._error,
        }
        os.makedirs(self.log_dir, exist_ok=True)
        with open(os.path.join(self.log_dir, RUN_INFO_FILE), "w") as f:
            json.dump(info, f, indent=4)

    def start_round(self, round, global_model):
        super().start_round(round, global_model)
        # Save the weights at initialization (theta_0) of a no_pruning run, next to the
        # regular checkpoints. Needed by the lottery ticket strategy to rewind the surviving weights.
        save_path = FlukeENV().get_save_options()[0]
        if round == 1 and save_path is not None:
            os.makedirs(save_path, exist_ok=True)
            init_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
            torch.save(init_state, os.path.join(save_path, INIT_WEIGHTS_FILE))

    def end_fit(self, round, client_id, model, loss, **kwargs):
        # Training loss of the client's local fit (mean over its batches/local epochs),
        # saved in results.json custom_fields
        self.add_scalar(f"train_loss/client_{client_id}", loss, round)
        return super().end_fit(round, client_id, model, loss, **kwargs)

    def start_pruning_init_compress(self, client_id):
        self.start_pruning_init_compress_time[client_id] = time.time()

    def end_pruning_init_compress(self, client_id, round, pruning_cfg):
        pruning_time = time.time() - self.start_pruning_init_compress_time[client_id]
        self.tracker.add(
            perf_type="comp_cost",
            metrics={"pruning_init_compress_time": pruning_time},
            round=round,
            client_id=client_id,
        )
        print(
            f"[Staged pruning pipeline] Applied '{pruning_cfg["pruner_name"]}' with "
            f"sparsity={pruning_cfg["sparsity"]} in {pruning_time:.2f}s"
        )

    def start_pruning_iter(self, client_id):
        self.start_pruning_iter_time[client_id] = time.time()

    def end_pruning_iter(self, client_id, round, prune_iter):
        pruning_time = time.time() - self.start_pruning_iter_time[client_id]
        self.tracker.add(
            perf_type="comp_cost",
            metrics={"pruning_iter_time": pruning_time},
            round=round,
            client_id=client_id,
        )
        print(
            "[Staged pruning pipeline] Pruning iteration "
            f"{prune_iter + 1} in {pruning_time:.2f}s"
        )

    def start_fine_tuning(self, client_id, round):
        # A fine-tuning stage = all the epochs that follow one pruning step. The round is
        # stored now because the server round counter advances during the stage.
        self.start_fine_tuning_time[client_id] = time.time()
        self.start_fine_tuning_round[client_id] = round

    def end_fine_tuning(self, client_id):
        # Wall-clock of the stage: training passes + per-epoch evaluation and attack
        # inference, the same convention as ARMLET's training_time.
        fine_tuning_time = time.time() - self.start_fine_tuning_time[client_id]
        self.tracker.add(
            perf_type="comp_cost",
            metrics={"fine_tuning_time": fine_tuning_time},
            round=self.start_fine_tuning_round[client_id],
            client_id=client_id,
        )
        # Run total, in the slot ARMLET uses for training_time (round -1, server).
        # Rewritten after each stage, so a crashed run keeps the total so far.
        self.total_fine_tuning_time += fine_tuning_time
        self.tracker.add(
            perf_type="comp_cost",
            metrics={"fine_tuning_time": self.total_fine_tuning_time},
            round=-1,
            client_id=None,
        )
        print(
            f"[Staged pruning pipeline] Fine-tuned in {fine_tuning_time:.2f}s "
            f"(total: {self.total_fine_tuning_time:.2f}s)"
        )

    def _track_communication_cost(
        self,
        model,
        round: int,
        client_id: int | None = None,
    ) -> None:
        comm_cost_metrics = {
            "model_size_in_bits": _calculate_model_size_in_bits(model),
            "n_model_params": _calculate_n_model_params(model),
            "n_model_params_not_zero": _calculate_n_model_params_not_zero(model),
        }
        self.tracker.add(
            perf_type="comm_cost",
            metrics=comm_cost_metrics,
            round=round,
            client_id=client_id,
        )


# THIS LOGIC MEASURES THE NON ZERO PARAMS AND TOTAL NUMBER OF PARAMS IN THE WHOLE NETWORK
def _calculate_n_model_params_not_zero(model):
        return int(sum(torch.count_nonzero(param) for param in model.parameters()))
