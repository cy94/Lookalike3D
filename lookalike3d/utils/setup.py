'''
Shared setup for train.py / test.py: experiment dir, model creation, weight loading, loggers.
'''
import logging
import os
import warnings

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
from pytorch_lightning import seed_everything

from lookalike3d.trainer.lightning_module import LookalikeClassification
from lookalike3d.utils.checkpoint import load_model_weights


def quiet_warnings():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    # hydra sets the root logger to INFO, which logs every Hugging Face Hub request
    logging.getLogger("httpx").setLevel(logging.WARNING)


def setup_experiment(cfg: DictConfig, train_mode: bool):
    '''
    Resolve the experiment name and output dir, seed everything, create the LightningModule,
    optionally load weights from general.checkpoint and create the loggers.
    '''
    with open_dict(cfg):
        cfg.general.train_mode = train_mode
        # resolve the (timestamp) experiment name once so that all paths agree
        cfg.general.experiment_name = str(cfg.general.experiment_name)
        cfg.general.save_dir = str(cfg.general.save_dir)

    seed_everything(cfg.general.seed)
    os.makedirs(cfg.general.save_dir, exist_ok=True)
    print(f'Output dir: {cfg.general.save_dir}')

    module = LookalikeClassification(cfg)

    if cfg.general.checkpoint is not None:
        # the module wraps the pair classifier as module.model -> strip "model." from the checkpoint keys
        load_model_weights(module.model, cfg.general.checkpoint, prefix='model.', strict=cfg.general.strict_load)

    loggers = []
    if cfg.get('logging') is not None:
        loggers.append(hydra.utils.instantiate(cfg.logging))

    print(f'Config:\n{OmegaConf.to_yaml(cfg, resolve=True)}')
    return cfg, module, loggers
