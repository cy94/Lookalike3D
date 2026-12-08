'''
Evaluate a trained checkpoint on the val split, print the metrics and save them
(and the per-pair predictions) to <output_dir>/<experiment_name>/.

    python test.py data.root=/path/to/3dtwins general.checkpoint=/path/to/best.ckpt
'''
from pathlib import Path

import hydra
from omegaconf import DictConfig
from pytorch_lightning import Trainer

from lookalike3d.utils.io import write_json
from lookalike3d.utils.setup import quiet_warnings, setup_experiment


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    quiet_warnings()
    if cfg.general.checkpoint is None:
        raise ValueError('Set general.checkpoint=/path/to/checkpoint.ckpt')
    cfg, module, loggers = setup_experiment(cfg, train_mode=False)

    trainer = Trainer(
        logger=loggers if loggers else False,
        default_root_dir=cfg.general.save_dir,
        **cfg.trainer,
    )
    trainer.test(module)

    metrics = module.last_metrics['val']
    print('-' * 50)
    print(f'Checkpoint: {cfg.general.checkpoint}')
    print(f'Num pairs: {metrics["num_samples"]}')
    for k, v in metrics['metrics'].items():
        print(f'{k}: {v:.4f}')
    print(f'Confusion matrix (rows = GT, cols = pred, order {metrics["class_order"]}):')
    for row in metrics['confmat_rows_gt_cols_pred']:
        print(row)

    metrics['checkpoint'] = str(cfg.general.checkpoint)
    out_path = Path(cfg.general.save_dir) / 'metrics_val.json'
    write_json(out_path, metrics)
    print(f'Saved metrics to {out_path}')


if __name__ == "__main__":
    main()
