import torch

from lookalike3d.labels import TYPE_TO_LABEL


class Collate2D:
    '''
    Collate pair samples: stack images (float, [0, 255]), keep metadata as lists, map type -> GT label.
    '''
    def __call__(self, batch):
        collated_batch = {}
        for i in (1, 2):
            collated_batch[f'obj_key{i}'] = [sample[f'obj_key{i}'] for sample in batch]
            collated_batch[f'img{i}_filename'] = [sample[f'img{i}_filename'] for sample in batch]
            collated_batch[f'img{i}_filepath'] = [sample[f'img{i}_filepath'] for sample in batch]
            # CHW uint8 -> B,C,H,W float32
            collated_batch[f'img{i}'] = torch.stack([sample[f'img{i}'] for sample in batch], dim=0).float()
            collated_batch[f'class_name{i}'] = [sample[f'class_name{i}'] for sample in batch]

        # multi-view: (B, K, C, H, W)
        if 'imgs1' in batch[0] and 'imgs2' in batch[0]:
            collated_batch['imgs1'] = torch.stack([sample['imgs1'] for sample in batch], dim=0).float()
            collated_batch['imgs2'] = torch.stack([sample['imgs2'] for sample in batch], dim=0).float()
        if 'imgs1_filepaths' in batch[0]:
            for key in ('imgs1_filepaths', 'imgs1_filenames', 'imgs2_filepaths', 'imgs2_filenames'):
                collated_batch[key] = [sample[key] for sample in batch]

        if 'visibility1' in batch[0] and 'visibility2' in batch[0]:
            collated_batch['visibility1'] = [sample['visibility1'] for sample in batch]
            collated_batch['visibility2'] = [sample['visibility2'] for sample in batch]

        # fine-grained similarity types (only for similar pairs)
        collated_batch['gt_similarity_types'] = [sample.get('gt_similarity_types', []) for sample in batch]
        collated_batch['idx'] = [sample['idx'] for sample in batch]

        gt = [TYPE_TO_LABEL[sample['type']] for sample in batch]
        collated_batch['gt'] = torch.tensor(gt, dtype=torch.int64)
        return collated_batch
