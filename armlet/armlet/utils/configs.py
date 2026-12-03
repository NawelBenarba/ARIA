from cerberus import Validator

from omegaconf import DictConfig, OmegaConf

from fluke import DDict
from fluke.config import Configuration, ConfigurationError


class ArmletConfiguration(Configuration):

    def __init__(
        self,
        cfg: DictConfig,
    ):
        super().__init__(force_validation=False)

        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        cfg_ddict = DDict(cfg_dict)
        self.update(cfg_ddict)
        self._validate()

    __FEDERATION_SCHEMA = {
        "armlet": {
            "type": "dict",
            "required": True,
            "schema": {
                "mode": {"type": "string", "required": True},
            }
        },
        "paths": {
            "type": "dict",
            "required": True,
            "schema": {
                "root_dir": {"type": "string", "required": True},
                "data_dir": {"type": "string", "required": True},
                "output_dir": {"type": "string", "required": True},
            }
        },
        "data": {
            "type": "dict",
            "required": True,
            "schema": {
                "dataset": {
                    "type": "dict",
                    "required": True,
                    "schema": {
                        "dataset_name": {"type": "string", "required": True},
                        "_target_": {"type": "string", "required": True},
                        "path": {"type": "string", "required": True},
                    },
                },
                "splitter": {
                    "type": "dict",
                    "required": True,
                    "schema": {
                        "_target_": {"type": "string", "required": True},
                        "keep_test": {"type": "boolean", "required": True},
                        "keep_val": {"type": "boolean", "required": True},
                        "server_test": {"type": "boolean", "required": True},
                        "server_val": {"type": "boolean", "required": True},
                        "server_union": {"type": "boolean", "required": True},
                        "server_split": {"type": "float", "required": True, "min": 0.0, "max": 1.0},
                        "server_val_split": {"type": "float", "required": True, "min": 0.0, "max": 1.0},
                        "client_split": {"type": "float", "required": True, "min": 0.0, "max": 1.0},
                        "client_val_split": {"type": "float", "required": True, "min": 0.0, "max": 1.0},
                        "uniform_test": {"type": "boolean", "required": True},
                        "distribution": {
                            "type": "dict",
                            "required": True,
                            "schema": {
                                "_target_": {"type": "string", "required": True},
                            },
                        },
                    },
                },
                "others": {
                    "type": "dict",
                    "required": True,
                    "schema": {
                        "sampling_perc": {"type": "float", "required": True, "min": 0.001, "max": 1.0},
                    }
                },
                "seed": {"type": "integer", "required": True},
            },
        },
        "exp": {
            "type": "dict",
            "required": True,
            "schema": {
                "device": {
                    "required": True,
                    "anyof": [
                        {
                            "type": "string",
                            "anyof": [
                                {"allowed": ["cpu", "cuda", "mps"]},
                                {"regex": "^cuda:[0-9]+$"},
                            ],
                        },
                        {"type": "list"},
                    ],
                },
                "seed": {"type": "integer", "required": True},
                "inmemory": {"type": "boolean", "required": True},
                "train": {"type": "boolean", "required": True},
            },
        },
        "protocol": {
            "type": "dict",
            "required": True,
            "schema": {
                "eligible_perc": {"type": "float", "required": True, "min": 0.0, "max": 1.0},
                "n_clients": {"type": "integer", "required": True, "min": 1},
                "n_rounds": {"type": "integer", "required": True, "min": 1},
            },
        },
        "method": {
            "type": "dict",
            "required": True,
            "schema": {
                "hyperparameters": {
                    "type": "dict",
                    "required": True,
                    "schema": {
                        "client": {
                            "type": "dict",
                            "required": True,
                            "schema": {
                                "batch_size": {"type": "integer", "required": True, "min": 0},
                                "local_epochs": {"type": "integer", "required": True, "min": 1},
                                "loss": {
                                    "type": "dict",
                                    "required": True,
                                    "schema": {
                                        "_target_": {"type": "string", "required": True},
                                    },
                                },
                                "optimizer": {
                                    "type": "dict",
                                    "required": True,
                                    "schema": {
                                        "name": {"type": "string", "required": True},
                                        "lr": {"type": "float", "required": True},
                                    },
                                },
                                "scheduler": {
                                    "type": "dict",
                                    "required": True,
                                    "schema": {
                                        "name": {"type": "string", "required": True}
                                    },
                                },
                            },
                        },
                        "server": {"type": "dict"},
                        "model": {
                            "type": "dict",
                            "required": True,
                            "schema": {
                                "_target_": {"type": "string", "required": True},
                            },
                        },
                    },
                },
                "_target_": {"type": "string", "required": True},
            },
        },
        "eval": {
            "type": "dict",
            "required": True,
            "schema": {
                "_target_": {"type": "string", "required": True},
                "eval_every": {"type": "integer", "required": True, "min": 1},
                "pre_fit": {"type": "boolean", "required": True},
                "post_fit": {"type": "boolean", "required": True},
                "locals": {"type": "boolean", "required": True},
                "server": {"type": "boolean", "required": True},
            },
        },
        "logger": {
            "type": "dict",
            "required": True,
            "schema": {
                "_target_": {"type": "string", "required": True},
            },
        },
        "save": {
            "type": "dict",
            "required": True,
        },
    }

    __HPO_SCHEMA = __FEDERATION_SCHEMA.copy()
    __HPO_SCHEMA["hpo"] = {
        "type": "dict",
        "required": True,
        "schema": {
            "n_trials": {"type": "integer", "required": True},
            "n_gpu_per_task": {"type": "integer", "required": True},
            "n_cpu_per_task": {"type": "integer", "required": True},
            "objective": {"type": "string", "required": True},
            "search_space_func": {"type": "string", "required": True},
            "score_func": {
                "type": "dict",
                "required": True,
                "schema": {"_target_": {"type": "string", "required": True}},
            },
            "optuna_sampler": {
                "type": "dict",
                "required": True,
                "schema": {
                    "_target_": {"type": "string", "required": True},
                    "seed": {"type": "integer", "required": True},
                },
            }
        },
    }

    __POST_HOC_AUDIT_SCHEMA = {
        "armlet": {
            "type": "dict",
            "required": True,
            "schema": {
                "mode": {"type": "string", "required": True},
            }
        },
        "paths": {
            "type": "dict",
            "required": True,
            "schema": {
                "root_dir": {"type": "string", "required": True},
                "data_dir": {"type": "string", "required": True},
                "output_dir": {"type": "string", "required": True},
            }
        },
        "audit": {
            "type": "dict",
            "required": True,
            "schema": {
                "metric_types_to_audit": {
                    "type": "dict",
                    "required": True,
                    "schema": {
                        "perf_global": {"type": "boolean", "required": True},
                        "perf_locals": {"type": "boolean", "required": True},
                        "perf_prefit": {"type": "boolean", "required": True},
                        "perf_postfit": {"type": "boolean", "required": True},
                        "comp_costs": {"type": "boolean", "required": True},
                        "comm_costs": {"type": "boolean", "required": True},
                    },
                },
                "last_n_rounds": {"type": "integer", "required": True},
                "agg_func": {"type": "string", "required": True},
                "exp_dir": {"type": "string", "required": True},
            }
        },
    }

    def _validate(self) -> None:

        cfg_dict = self.to_dict()

        mode = cfg_dict["armlet"]["mode"]
        if mode == "federation":
            schema = self.__FEDERATION_SCHEMA
        elif mode == "hpo":
            schema = self.__HPO_SCHEMA
        elif mode == "post_hoc_audit":
            schema = self.__POST_HOC_AUDIT_SCHEMA
        else:
            schema = None

        validator = Validator(
            schema=schema,
            allow_unknown=True,
        )

        valid_result = validator.validate(cfg_dict)
        if not valid_result:
            raise ConfigurationError(errors_dict=validator.errors)
