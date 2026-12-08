'''
LightningModule wrapping a pair classifier: datasets, losses, ternary predictions from
similarity thresholds, metrics and per-pair result saving.
'''
from collections import defaultdict
import gc
from pathlib import Path

import hydra
import numpy as np
import pytorch_lightning as pl
import torch

from lookalike3d.eval.evaluator import Evaluator
from lookalike3d.labels import LABEL_TO_TYPE, similarity_to_ternary_pred
from lookalike3d.utils.io import write_json


class LookalikeClassification(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_classes = 3  # identical / different / similar

        # dataloader index -> name (train_eval, val)
        self.val_loader_mapping = {}
        self.val_step_outputs = defaultdict(list)
        # metrics of the last evaluation, per dataset name
        self.last_metrics = {}

        self.save_hyperparameters(cfg)
        self.model = hydra.utils.instantiate(cfg.model)
        print(f'Created model: {type(self.model).__name__}')

        self.loss_funcs = {}
        for loss_cfg in cfg.loss:
            loss_name = loss_cfg._target_.split('.')[-1]
            self.loss_funcs[loss_name] = hydra.utils.instantiate(loss_cfg)
        print(f'Loss functions: {list(self.loss_funcs.keys())}')

        self.train_dataset, self.train_eval_dataset, self.val_dataset = None, None, None

    ############ data ############
    def setup(self, stage=None):
        if self.val_dataset is not None:
            return
        print('-' * 50)
        data_cfg = self.cfg.data
        save_cache_only = self.cfg.general.save_data_cache_only

        if self.cfg.general.train_mode:
            # save_data_cache_only: build the pairs from the annotations and write them to the cache path
            train_save_cache_path = None
            if save_cache_only and data_cfg.train_dataset.pairs_dataset_cache:
                train_save_cache_path = data_cfg.train_dataset.pairs_dataset_cache
                data_cfg.train_dataset.pairs_dataset_cache = None

            self.train_dataset = hydra.utils.instantiate(data_cfg.train_dataset)
            print(f'Created train dataset: {len(self.train_dataset)} samples')
            self.train_dataset.print_dataset_stats()
            print('-' * 50)

            if train_save_cache_path:
                print(f'Saving train pairs cache to {train_save_cache_path}')
                Path(train_save_cache_path).parent.mkdir(parents=True, exist_ok=True)
                write_json(train_save_cache_path, self.train_dataset.json_meta)

            # fixed subset of the train set used for evaluation, always loaded from a cache
            if not save_cache_only and data_cfg.train_eval_dataset.pairs_dataset_cache:
                self.train_eval_dataset = hydra.utils.instantiate(data_cfg.train_eval_dataset)
                print(f'Created train_eval dataset: {len(self.train_eval_dataset)} samples')
                self.train_eval_dataset.print_dataset_stats()
                print('-' * 50)

        val_save_cache_path = None
        if save_cache_only and data_cfg.val_dataset.pairs_dataset_cache:
            val_save_cache_path = data_cfg.val_dataset.pairs_dataset_cache
            data_cfg.val_dataset.pairs_dataset_cache = None

        self.val_dataset = hydra.utils.instantiate(data_cfg.val_dataset)
        print(f'Created val dataset: {len(self.val_dataset)} samples')
        self.val_dataset.print_dataset_stats()
        print('-' * 50)

        if val_save_cache_path:
            print(f'Saving val pairs cache to {val_save_cache_path}')
            Path(val_save_cache_path).parent.mkdir(parents=True, exist_ok=True)
            write_json(val_save_cache_path, self.val_dataset.json_meta)

    def train_dataloader(self):
        collate_fn = hydra.utils.instantiate(self.cfg.data.collate_fn)
        batch_sampler = hydra.utils.instantiate(self.cfg.sampler, dataset=self.train_dataset)
        return torch.utils.data.DataLoader(self.train_dataset, batch_sampler=batch_sampler, collate_fn=collate_fn,
                                           num_workers=self.cfg.data.num_workers, pin_memory=self.cfg.data.pin_memory)

    def _eval_loader(self, dataset):
        collate_fn = hydra.utils.instantiate(self.cfg.data.collate_fn)
        return torch.utils.data.DataLoader(dataset, batch_size=self.cfg.data.test_batch_size, shuffle=False,
                                           collate_fn=collate_fn, num_workers=self.cfg.data.num_workers,
                                           pin_memory=self.cfg.data.pin_memory, drop_last=False)

    def val_dataloader(self):
        val_loader = self._eval_loader(self.val_dataset)
        if self.train_eval_dataset:
            self.val_loader_mapping = {0: 'train_eval', 1: 'val'}
            return [self._eval_loader(self.train_eval_dataset), val_loader]
        self.val_loader_mapping = {0: 'val'}
        return [val_loader]

    def test_dataloader(self):
        return self.val_dataloader()

    def configure_optimizers(self):
        return hydra.utils.instantiate(self.cfg.optimizer, params=self.parameters())

    ############ predictions and losses ############
    def get_preds(self, outputs):
        '''
        ternary prediction by thresholding the similarity
        '''
        return similarity_to_ternary_pred(outputs['similarity'], self.cfg.general.ternary_thresholds)

    def compute_losses(self, outputs, batch):
        '''
        each loss (None if it can't be computed for this batch) and their sum as 'total'
        '''
        losses = {name: loss_func(outputs, batch) for name, loss_func in self.loss_funcs.items()}
        if any(losses.values()):
            losses['total'] = sum([v for v in losses.values() if v is not None])
        else:
            losses['total'] = None
        return losses

    def get_log_dict(self, evaluator, ds_name):
        '''
        overall and per-class precision / recall / accuracy / F1 / IoU
        '''
        log_dict = {
            f'{ds_name}/precision': evaluator.overall_precision_score,
            f'{ds_name}/recall': evaluator.overall_recall_score,
            f'{ds_name}/accuracy': evaluator.overall_accuracy_score,
            f'{ds_name}/f1': evaluator.overall_f1_score,
            f'{ds_name}/iou': evaluator.overall_iou_score,
        }
        prec, recall, f1, accuracy, iou = evaluator.per_class_precision_score, \
            evaluator.per_class_recall_score, evaluator.per_class_f1_score, \
            evaluator.per_class_accuracy_score, evaluator.per_class_iou_score
        for i in range(self.num_classes):
            name = LABEL_TO_TYPE[i][:3]
            log_dict[f'{ds_name}/precision_{name}'] = prec[i]
            log_dict[f'{ds_name}/recall_{name}'] = recall[i]
            log_dict[f'{ds_name}/accuracy_{name}'] = accuracy[i]
            log_dict[f'{ds_name}/f1_{name}'] = f1[i]
            log_dict[f'{ds_name}/iou_{name}'] = iou[i]
        return log_dict

    ############ training ############
    def training_step(self, batch, batch_idx):
        outputs = self.model(batch)
        losses = self.compute_losses(outputs, batch)
        # no valid anchor in this batch, skip it
        if not losses['total']:
            return None

        log_dict = {'train/loss': losses['total']}
        for loss_name, loss_value in losses.items():
            if loss_value is not None:
                log_dict[f'train/loss_{loss_name}'] = loss_value

        evaluator = Evaluator(self.num_classes)
        evaluator.update(self.get_preds(outputs), batch['gt'].long().detach().cpu().numpy())
        log_dict.update(self.get_log_dict(evaluator, 'train'))
        self.log_dict(log_dict, on_step=True, on_epoch=False, prog_bar=False, logger=True,
                      batch_size=len(batch['gt']))

        if batch_idx % 100 == 0:
            gc.collect()
            torch.cuda.empty_cache()

        return losses['total']

    ############ evaluation ############
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        return self.eval_step(batch, batch_idx, dataloader_idx)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        return self.eval_step(batch, batch_idx, dataloader_idx)

    def eval_step(self, batch, batch_idx, ds_ndx=0):
        '''
        keep only per-pair predictions, GT, similarity and metadata in memory
        '''
        outputs = self.model(batch)
        val_losses = self.compute_losses(outputs, batch)
        if val_losses['total'] is None:
            val_losses['total'] = torch.Tensor([0.0]).to(self.device)

        pred = self.get_preds(outputs)
        gt = batch['gt'].long().detach().cpu().numpy()
        similarity = outputs['similarity'].detach().float().cpu().numpy()

        meta_keys = ['obj_key1', 'obj_key2', 'img1_filepath', 'img2_filepath', 'class_name1', 'class_name2',
                     'gt_similarity_types', 'visibility1', 'visibility2', 'imgs1_filepaths', 'imgs2_filepaths']
        samples = []
        for b_ndx in range(len(gt)):
            sample = {k: batch[k][b_ndx] for k in meta_keys if k in batch}
            sample.update({'pred': int(pred[b_ndx]), 'gt': int(gt[b_ndx]), 'similarity': float(similarity[b_ndx])})
            samples.append(sample)

        self.val_step_outputs[ds_ndx].append({
            'pred': pred,
            'gt': gt,
            'val_loss': val_losses['total'].detach().cpu(),
            'val_losses': {k: v.detach().cpu() if v is not None else None for k, v in val_losses.items()},
            'samples': samples,
        })
        return val_losses['total']

    def on_validation_epoch_end(self):
        for ds_ndx, ds_name in self.val_loader_mapping.items():
            self.common_epoch_end(self.val_step_outputs[ds_ndx], ds_name)
            self.val_step_outputs[ds_ndx] = []
            gc.collect()
            torch.cuda.empty_cache()

    def on_test_epoch_end(self):
        self.on_validation_epoch_end()

    def common_epoch_end(self, outputs, ds_name):
        if not outputs:
            return
        log_dict = {f'{ds_name}/loss': torch.stack([x['val_loss'] for x in outputs]).mean()}

        loss_names = [name for name in outputs[0]['val_losses'].keys() if name != 'total']
        for loss_name in loss_names:
            loss_vals = [x['val_losses'][loss_name] for x in outputs if x['val_losses'][loss_name] is not None]
            if len(loss_vals) > 0:
                log_dict[f'{ds_name}/loss_{loss_name}'] = torch.stack(loss_vals).mean()

        pred = np.concatenate([x['pred'] for x in outputs], axis=0)
        gt = np.concatenate([x['gt'] for x in outputs], axis=0)
        evaluator = Evaluator(self.num_classes)
        evaluator.update(pred, gt)
        metrics = self.get_log_dict(evaluator, ds_name)
        log_dict.update(metrics)
        self.log_dict(log_dict, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        self.last_metrics[ds_name] = {
            'num_samples': int(len(gt)),
            'metrics': {k: float(v) for k, v in log_dict.items()},
            'confmat_rows_gt_cols_pred': evaluator.get_confmat().tolist(),
            'class_order': [LABEL_TO_TYPE[i] for i in range(self.num_classes)],
        }

        if self.cfg.general.save_results:
            self.save_results(outputs, ds_name)

    def results_dir(self):
        if self.cfg.general.train_mode:
            return Path(self.cfg.general.save_dir) / 'results' / f'epoch_{self.current_epoch}_step_{self.global_step}'
        return Path(self.cfg.general.save_dir) / 'results' / 'eval'

    def save_results(self, outputs, ds_name):
        '''
        save per-pair predictions to <save_dir>/results/<epoch_step or eval>/results_<ds_name>.json
        '''
        save_dir = self.results_dir()
        save_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for x in outputs:
            for sample in x['samples']:
                result = dict(sample)
                result['obj_key1'] = list(result['obj_key1'])
                result['obj_key2'] = list(result['obj_key2'])
                result['img1_filepath'] = str(result['img1_filepath'])
                result['img2_filepath'] = str(result['img2_filepath'])
                results.append(result)

        out_path = save_dir / f'results_{ds_name}.json'
        write_json(out_path, results)
        print(f'Saved {len(results)} results to {out_path}')
