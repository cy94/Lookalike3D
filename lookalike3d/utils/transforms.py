import random

import torchvision.transforms.functional as F


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for transform in self.transforms:
            sample = transform(sample)
        return sample


class PercentageRandomCrop:
    '''
    Random crop whose side lengths are a random fraction in [min_ratio, max_ratio] of the image size.
    '''
    def __init__(self, min_ratio=0.8, max_ratio=1.0):
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

    def __call__(self, img):
        # img can be PIL or Tensor
        width, height = F.get_image_size(img)
        ratio = random.uniform(self.min_ratio, self.max_ratio)
        crop_h = int(height * ratio)
        crop_w = int(width * ratio)
        i = random.randint(0, height - crop_h)
        j = random.randint(0, width - crop_w)
        return F.crop(img, i, j, crop_h, crop_w)
