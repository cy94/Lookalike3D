'''
Train the Lookalike3D pair classifier.

    python train.py data.root=/path/to/3dtwins
    python train.py data.root=... general.experiment_name=my_run trainer.max_epochs=10
    python train.py data.root=... general.resume_from=outputs/my_run/last-epoch.ckpt
'''
import hydra
from omegaconf import DictConfig
from pytorch_lightning import Trainer

from lookalike3d.utils.callbacks import LastEpochCheckpoint, SymlinkBestCheckpoint
from lookalike3d.utils.setup import quiet_warnings, setup_experiment


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    quiet_warnings()
    cfg, module, loggers = setup_experiment(cfg, train_mode=True)

    if cfg.general.save_data_cache_only:
        # build the pairs from the annotations, write the caches and exit
        module.setup('fit')
        return

    callbacks = [
        # keeps the best checkpoint by val/iou and best.ckpt -> symlink to it
        SymlinkBestCheckpoint(
            monitor='val/iou', mode='max', save_top_k=1, save_last=False,
            dirpath=cfg.general.save_dir,
            filename='epoch={epoch}-step={step}-val_iou_{val/iou:.3f}',
            auto_insert_metric_name=False, every_n_epochs=1, verbose=True,
            enable_version_counter=False,
        ),
        LastEpochCheckpoint(cfg.general.save_dir),
    ]

    trainer = Trainer(
        logger=loggers if loggers else False,
        callbacks=callbacks,
        default_root_dir=cfg.general.save_dir,
        **cfg.trainer,
    )
    trainer.fit(module, ckpt_path=cfg.general.resume_from)


if __name__ == "__main__":
    main()
