'''
Generic object-pairs dataset: subset selection, GT-type filtering/mapping,
image padding/resizing and stats.
'''
import random

import cv2
import torch
import torchvision


def pad_square(img, pad_value=255):
    '''
    img: CHW (or HW) tensor, pad equally on both sides of the shorter side
    '''
    if img.ndim == 2:
        h, w = img.shape
    elif img.ndim == 3:
        h, w = img.shape[1:]
    else:
        raise ValueError(f'Image must be 2D or 3D, got {img.ndim}')
    pad_h = max(0, (w - h) // 2)
    pad_w = max(0, (h - w) // 2)
    return torchvision.transforms.Pad((pad_w, pad_h), fill=pad_value)(img)


def resize(img, image_size, interp_type='bilinear'):
    '''
    CHW (or HW) -> CHW resized to image_size
    '''
    interp_map = {
        'bilinear': torchvision.transforms.InterpolationMode.BILINEAR,
        'nearest': torchvision.transforms.InterpolationMode.NEAREST,
    }
    if img.ndim == 2:
        img = img[None, :, :]
    return torchvision.transforms.Resize(image_size, interpolation=interp_map[interp_type])(img)


def load_crop(img_path, image_size=(224, 224), pad_img_square=True, transform=None):
    '''
    Load an object crop as an RGB CHW uint8 tensor, apply the (augmentation) transform,
    pad to a white square and resize to image_size. Used for training, testing and inference.
    '''
    img = torch.tensor(cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB), dtype=torch.uint8).permute(2, 0, 1)
    if transform is not None:
        img = transform(img)
    if image_size:
        if pad_img_square:
            img = pad_square(img)
        img = resize(img, image_size)
    return img


class BasePairsDataset:
    '''
    Base dataset for object pairs. Each sample in self.pairs_dataset is a dict with at least
    obj_key1, obj_key2, type (identical/similar/different), class_name1, class_name2.
    '''
    def __init__(self, subset=None, subset_type='first'):
        self.pairs_dataset = []
        self.subset = subset
        self.subset_type = subset_type

    def __len__(self):
        return len(self.pairs_dataset)

    @property
    def json_meta(self):
        return self.pairs_dataset

    def __getitem__(self, idx):
        raise NotImplementedError()

    def select_subset_dataset(self):
        print(f'Keeping subset of {self.subset} samples, method: {self.subset_type}')
        if self.subset_type == 'first':
            self.pairs_dataset = self.pairs_dataset[:self.subset]
        elif self.subset_type == 'random':
            self.pairs_dataset = random.sample(self.pairs_dataset, self.subset)
        elif self.subset_type == 'spaced':
            gap = len(self.pairs_dataset) // self.subset
            self.pairs_dataset = self.pairs_dataset[::gap]
        else:
            raise ValueError(f'Invalid subset type: {self.subset_type}')

    def map_types_with_mapping(self, dataset):
        '''
        map_types: dict of {type: new_type}
        '''
        for sample in dataset:
            if sample['type'] in self.map_types:
                sample['type'] = self.map_types[sample['type']]
        return dataset

    def filter_by_filter_types(self, dataset):
        '''
        keep only samples with these GT types
        '''
        return [sample for sample in dataset if sample['type'] in self.filter_types]

    def filter_by_ignore_types(self, dataset):
        '''
        drop samples with these GT types
        '''
        return [sample for sample in dataset if sample['type'] not in self.ignore_types]

    def print_sample_stats(self, sample):
        print(f'Obj1 key: {sample["obj_key1"]}')
        print(f'Obj2 key: {sample["obj_key2"]}')
        if 'img1_filename' in sample:
            print(f'Img1 filename: {sample["img1_filename"]}')
            print(f'Img2 filename: {sample["img2_filename"]}')
            print(f'Img1: {sample["img1"].shape}')
            print(f'Img2: {sample["img2"].shape}')
        print(f'Type: {sample["type"]}')

    def print_dataset_stats(self):
        unique_types = sorted(set([sample['type'] for sample in self.pairs_dataset]))
        for pair_type in unique_types:
            num_samples = len([sample for sample in self.pairs_dataset if sample['type'] == pair_type])
            print(f'Num {pair_type}: {num_samples}')

        unique_models = set([tuple(self.obj1_key(pair)) for pair in self.pairs_dataset]).union(
            set([tuple(self.obj2_key(pair)) for pair in self.pairs_dataset]))
        print(f'Num unique objects: {len(unique_models)}')
