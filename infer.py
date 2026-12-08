'''
Classify a pair of objects as identical / similar / different from image crops of each object.

    python infer.py --checkpoint best.ckpt \
        --obj1 chair_a_view1.jpg chair_a_view2.jpg \
        --obj2 chair_b_view1.jpg

Each object is given as 1..N crops (ideally the views with the highest visibility first).
The model uses general.num_views views per object (5 by default): extra crops are dropped,
missing ones are filled by repeating the last crop, as during training.
Config overrides (e.g. for a non-default model) can be passed with --overrides.
'''
import argparse
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
import hydra
import torch

from lookalike3d.dataset.base import load_crop
from lookalike3d.labels import LABEL_TO_TYPE, similarity_to_ternary_pred
from lookalike3d.utils.checkpoint import load_model_weights


def load_views(paths, num_views, image_size, pad_img_square):
    paths = list(paths)[:num_views]
    while len(paths) < num_views:
        paths.append(paths[-1])
    # (K, 3, H, W) float in [0, 255]
    return torch.stack([load_crop(p, image_size, pad_img_square) for p in paths], dim=0).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True, help='trained checkpoint (.ckpt)')
    parser.add_argument('--obj1', nargs='+', required=True, help='crop image(s) of object 1')
    parser.add_argument('--obj2', nargs='+', required=True, help='crop image(s) of object 2')
    parser.add_argument('--overrides', nargs='*', default=[], help='hydra config overrides, e.g. general.num_views=3')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    config_dir = str(Path(__file__).resolve().parent / 'configs')
    with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        cfg = compose(config_name="config", overrides=args.overrides)

    model = hydra.utils.instantiate(cfg.model)
    load_model_weights(model, args.checkpoint, prefix='model.', strict=True)
    model = model.to(args.device).eval()

    num_views = cfg.general.num_views
    image_size = list(cfg.data.image_size)
    pad_img_square = cfg.data.pad_img_square
    for name, paths in (('obj1', args.obj1), ('obj2', args.obj2)):
        if len(paths) > num_views:
            print(f'{name}: {len(paths)} crops given, using the first {num_views}')

    imgs1 = load_views(args.obj1, num_views, image_size, pad_img_square)
    imgs2 = load_views(args.obj2, num_views, image_size, pad_img_square)
    batch = {
        'imgs1': imgs1[None].to(args.device),  # (1, K, 3, H, W)
        'imgs2': imgs2[None].to(args.device),
        'img1': imgs1[0][None].to(args.device),  # first view, for single-view models
        'img2': imgs2[0][None].to(args.device),
    }

    with torch.no_grad():
        similarity = model(batch)['similarity']

    thresholds = list(cfg.general.ternary_thresholds)
    label = int(similarity_to_ternary_pred(similarity, thresholds)[0])
    result = {
        'similarity': float(similarity[0]),
        'label': LABEL_TO_TYPE[label],
        'thresholds': thresholds,
        'obj1': [str(p) for p in args.obj1[:num_views]],
        'obj2': [str(p) for p in args.obj2[:num_views]],
    }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
