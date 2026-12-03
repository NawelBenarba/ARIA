"""This file prepares config fixtures for other tests."""

from pathlib import Path

import pytest
from hydra import compose, initialize
from omegaconf import DictConfig, open_dict


def _compose_cfg(config_name, overrides, tmp_path) -> DictConfig:
    with initialize(version_base=None, config_path="../armlet/configs"):
        cfg = compose(config_name=config_name, overrides=overrides)

        with open_dict(cfg):
            cfg.paths.output_dir = str(tmp_path)

            if config_name in ["federation", "hpo"]:
                cfg.protocol.n_clients = 2
                cfg.protocol.n_rounds = 1
                cfg.method.hyperparameters.client.local_epochs = 1
                cfg.eval.pre_fit = False
                cfg.eval.post_fit = False
                cfg.eval.locals = False

    return cfg

@pytest.fixture
def cfg_federation(request, tmp_path: Path) -> DictConfig:
    hydra_overrides = request.param if hasattr(request, 'param') else []
    return _compose_cfg("federation", hydra_overrides, tmp_path)

@pytest.fixture
def cfg_hpo_mode(request, tmp_path: Path) -> DictConfig:
    hydra_overrides = request.param if hasattr(request, 'param') else []
    return _compose_cfg("hpo", hydra_overrides, tmp_path)

@pytest.fixture
def cfg_post_hoc_audit(request, tmp_path: Path) -> DictConfig:
    hydra_overrides = request.param if hasattr(request, 'param') else []
    return _compose_cfg("post_hoc_audit", hydra_overrides, tmp_path)
