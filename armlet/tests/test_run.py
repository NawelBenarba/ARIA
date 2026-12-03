import pytest

from armlet.utils.configs import ArmletConfiguration
from armlet.federation import run_federation
from armlet.audit import run_post_hoc_audit
from armlet.hpo import run_hpo_federation


def test_run_federation(cfg_federation):
    assert cfg_federation.armlet.mode == "federation"
    armlet_cfg = ArmletConfiguration(cfg_federation)
    run_federation(armlet_cfg)

def test_run_hpo_federation(cfg_hpo_mode):
    assert cfg_hpo_mode.armlet.mode == "hpo"
    run_hpo_federation(cfg_hpo_mode)

def test_post_hoc_audit(cfg_post_hoc_audit):
    assert cfg_post_hoc_audit.armlet.mode == "post_hoc_audit"
    armlet_cfg = ArmletConfiguration(cfg_post_hoc_audit)
    run_post_hoc_audit(armlet_cfg)
