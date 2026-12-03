import pytest
from omegaconf import DictConfig


def test_config_federation(cfg_federation: DictConfig) -> None:
    """Tests the federation configuration provided by the `cfg` pytest fixture.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    assert cfg_federation
    _test_armlet_config_group(cfg_federation.armlet)
    _test_paths_config_group(cfg_federation.paths)
    _test_data_config_group(cfg_federation.data)
    _test_exp_config_group(cfg_federation.exp)
    _test_protocol_config_group(cfg_federation.protocol)
    _test_method_config_group(cfg_federation.method)
    _test_eval_config_group(cfg_federation.eval)
    _test_logger_config_group(cfg_federation.logger)
    assert "save" in cfg_federation.keys()

def _test_armlet_config_group(cfg_armlet):
    assert cfg_armlet
    assert cfg_armlet.mode

def _test_paths_config_group(cfg_paths):
    assert cfg_paths
    assert cfg_paths.root_dir
    assert cfg_paths.data_dir
    assert cfg_paths.output_dir

def _test_data_config_group(cfg_data):
    assert cfg_data
    assert cfg_data.dataset
    assert cfg_data.dataset.dataset_name
    assert cfg_data.dataset._target_
    assert cfg_data.dataset.path
    assert cfg_data.splitter
    assert cfg_data.splitter._target_
    assert "keep_test" in cfg_data.splitter.keys()
    assert "keep_val" in cfg_data.splitter.keys()
    assert "server_test" in cfg_data.splitter.keys()
    assert "server_val" in cfg_data.splitter.keys()
    assert "server_union" in cfg_data.splitter.keys()
    assert "server_split" in cfg_data.splitter.keys()
    assert "server_val_split" in cfg_data.splitter.keys()
    assert "client_split" in cfg_data.splitter.keys()
    assert "client_val_split" in cfg_data.splitter.keys()
    assert "uniform_test" in cfg_data.splitter.keys()
    assert cfg_data.splitter.distribution
    assert cfg_data.splitter.distribution._target_
    assert cfg_data.others
    assert "sampling_perc" in cfg_data.others.keys()
    assert "seed" in cfg_data.keys()

def _test_exp_config_group(cfg_exp):
    assert cfg_exp
    assert cfg_exp.device
    assert "seed" in cfg_exp.keys()
    assert "inmemory" in cfg_exp.keys()
    assert "train" in cfg_exp.keys()

def _test_protocol_config_group(cfg_protocol):
    assert cfg_protocol
    assert "eligible_perc" in cfg_protocol.keys()
    assert "n_clients" in cfg_protocol.keys()
    assert "n_rounds" in cfg_protocol.keys()

def _test_method_config_group(cfg_method):
    assert cfg_method
    assert cfg_method._target_
    assert cfg_method.hyperparameters
    assert cfg_method.hyperparameters.client
    assert "batch_size" in cfg_method.hyperparameters.client.keys()
    assert "local_epochs" in cfg_method.hyperparameters.client.keys()
    assert cfg_method.hyperparameters.client.loss
    assert cfg_method.hyperparameters.client.loss._target_
    assert cfg_method.hyperparameters.client.optimizer
    assert cfg_method.hyperparameters.client.optimizer.name
    assert "lr" in cfg_method.hyperparameters.client.optimizer.keys()
    assert cfg_method.hyperparameters.client.scheduler
    assert cfg_method.hyperparameters.client.scheduler.name
    assert cfg_method.hyperparameters.server
    assert cfg_method.hyperparameters.model
    assert cfg_method.hyperparameters.model._target_

def _test_eval_config_group(cfg_eval):
    assert cfg_eval
    assert cfg_eval._target_
    assert "eval_every" in cfg_eval.keys()
    assert "pre_fit" in cfg_eval.keys()
    assert "post_fit" in cfg_eval.keys()
    assert "locals" in cfg_eval.keys()
    assert "server" in cfg_eval.keys()

def _test_logger_config_group(cfg_logger):
    assert cfg_logger
    assert cfg_logger._target_

def test_config_data_processing(cfg_federation: DictConfig) -> None:
    assert cfg_federation.data.processing

adult_overrides = [
    "data/dataset=tabular/adult",
    "data/processing=tabular",
    "+data/cleaning=remove_mv",
    "method/hyperparameters/model=log_regression",
    "eval=binary_only_global",
]

@pytest.mark.parametrize(
    "cfg_federation",
    [adult_overrides],
    ids=["adult"],
    indirect=True,
)
def test_config_data_cleaning(cfg_federation: DictConfig) -> None:
    assert cfg_federation.data.cleaning
    assert cfg_federation.data.cleaning.name

audiomnist_lazy_overrides = [
    "data/dataset=audio/audiomnist",
    "data/processing=audio_lazy",
    "+data/loader_format=audio_lazy_log_mel",
    "method/hyperparameters/model=audio_cnn",
    "eval=multiclass_fluke",
    "exp=gpu",
]

@pytest.mark.parametrize(
    "cfg_federation",
    [audiomnist_lazy_overrides],
    ids=["audiomnist_lazy"],
    indirect=True,
)
def test_config_data_loader_format(cfg_federation: DictConfig) -> None:
    assert cfg_federation.data.loader_format
    assert cfg_federation.data.loader_format._target_

@pytest.mark.parametrize(
    "cfg_federation",
    [["+data/saving=after_processing"]],
    ids=["saving"],
    indirect=True,
)
def test_config_data_saving(cfg_federation: DictConfig) -> None:
    assert cfg_federation.data.saving
    cfg_saving = cfg_federation.data.saving

    assert cfg_saving.save_dir

    if "save_data_before_cleaning" in cfg_saving:
        before_cleaning = cfg_saving.save_data_before_cleaning
    else:
        before_cleaning = False
    if "save_data_after_cleaning" in cfg_saving:
        after_cleaning = cfg_saving.save_data_after_cleaning
    else:
        after_cleaning = False
    if "save_data_after_processing" in cfg_saving:
        after_processing = cfg_saving.save_data_after_processing
    else:
        after_processing = False
    assert before_cleaning or after_cleaning or after_processing

@pytest.mark.parametrize(
        "cfg_federation",
        [["+data/loading=static"]],
        ids=["loading"],
        indirect=True,
)
def test_config_data_loading(cfg_federation: DictConfig) -> None:
    assert cfg_federation.data.loading
    cfg_loading = cfg_federation.data.loading
    assert "static" in cfg_loading.keys()
    assert cfg_loading.load_dir
    assert "is_processed_data" in cfg_loading.keys()

data_selection_overrides = [
    "+method/hyperparameters/data_selection=random",
    "method._target_=armlet.FL_pipeline.data_selection.FL_algorithms.DataSelectionCentralizedFL",
]

@pytest.mark.parametrize(
        "cfg_federation",
        [data_selection_overrides],
        ids=["data_selection"],
        indirect=True,
)
def test_config_data_selection(cfg_federation: DictConfig) -> None:
    assert cfg_federation.method.hyperparameters.data_selection
    cfg_data_selection = cfg_federation.method.hyperparameters.data_selection
    assert cfg_data_selection.name
    assert cfg_data_selection.client
    assert cfg_data_selection.client._target_

attack_overrides = [
    "data/splitter=shadow",
    "+method/hyperparameters/attack=rmia",
]

@pytest.mark.parametrize(
        "cfg_federation",
        [attack_overrides],
        ids=["attack"],
        indirect=True,
)
def test_config_attacks(cfg_federation: DictConfig) -> None:
    assert cfg_federation.method.hyperparameters.attack
    cfg_attack = cfg_federation.method.hyperparameters.attack
    assert cfg_attack._target_
    assert cfg_attack.eval
    assert cfg_attack.eval._target_
    assert "eval_every" in cfg_attack.eval.keys()
    assert "eval_min_epoch" in cfg_attack.eval.keys()
    assert "tpr_fpr" in cfg_attack.eval.keys()
    assert "best_balanced_asr" in cfg_attack.eval.keys()
    assert "delta_metrics" in cfg_attack.eval.keys()

def test_config_hpo(cfg_hpo_mode: DictConfig) -> None:
    test_config_federation(cfg_hpo_mode)
    _test_hpo_config_group(cfg_hpo_mode.hpo)

def _test_hpo_config_group(cfg_hpo):
    assert cfg_hpo
    assert "n_trials" in cfg_hpo.keys()
    assert "n_gpu_per_task" in cfg_hpo.keys()
    assert "n_cpu_per_task" in cfg_hpo.keys()
    assert cfg_hpo.objective in ["max", "min"]
    assert cfg_hpo.search_space_func
    assert cfg_hpo.score_func
    assert cfg_hpo.score_func._target_
    assert cfg_hpo.optuna_sampler
    assert cfg_hpo.optuna_sampler._target_

@pytest.mark.parametrize(
        "cfg_federation",
        [["+audit=online"]],
        ids=["audit"],
        indirect=True,
)
def test_config_online_audit(cfg_federation: DictConfig) -> None:
    _test_audit_config_group(cfg_federation.audit)

def _test_audit_config_group(cfg_audit):
    assert cfg_audit
    assert cfg_audit.metric_types_to_audit
    assert "perf_global" in cfg_audit.metric_types_to_audit.keys()
    assert "perf_locals" in cfg_audit.metric_types_to_audit.keys()
    assert "perf_prefit" in cfg_audit.metric_types_to_audit.keys()
    assert "perf_postfit" in cfg_audit.metric_types_to_audit.keys()
    assert "comp_costs" in cfg_audit.metric_types_to_audit.keys()
    assert "comm_costs" in cfg_audit.metric_types_to_audit.keys()
    assert "last_n_rounds" in cfg_audit.keys()
    assert cfg_audit.agg_func

def test_config_post_hoc_audit(cfg_post_hoc_audit: DictConfig) -> None:
    cfg = cfg_post_hoc_audit
    assert cfg
    _test_armlet_config_group(cfg.armlet)
    _test_paths_config_group(cfg.paths)
    _test_audit_config_group(cfg.audit)
    assert cfg.audit.exp_dir
