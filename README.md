# Lookalike3D: Seeing Double in 3D

[<ins>Paper</ins>](https://arxiv.org/abs/2603.24713) | [<ins>Project Page</ins>](https://cy94.github.io/lookalike3d/) | [<ins>Video</ins>](https://www.youtube.com/watch?v=g6S7J0y_52U)

![teaser](img/teaser.jpg)

[<ins>Chandan Yeshwanth</ins>](https://cy94.github.io/), [<ins>Angela Dai</ins>](https://www.3dunderstanding.org/)

**NeurIPS 2026**

---

Joint 3D object reconstruction and part co-segmentation of identical and near-identical objects from multiview images. We introduce the **3DTwins** dataset of 76k manually annotated object pairs from ScanNet++, and a multiview image transformer that achieves a 104% IoU improvement over baselines.

---

## Code

This repository contains:

- `lookalike3d/`, `train.py`, `test.py`, `infer.py`: the multiview pair classifier (identical / similar / different), with training, evaluation and inference.
- `sam3d/`: single-view and joint (multi-instance / multi-view) 3D reconstruction with [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects). See [sam3d/README.md](sam3d/README.md).

The pretrained classifier is in `checkpoints/lookalike3d_3dtwins.ckpt` (the paper model: IoU 0.65 identical / 0.18 similar / 0.65 different, mean 0.49 on the 3DTwins val split). The 3DTwins annotations and pair lists are in [`data/3dtwins.zip`](data/3dtwins.zip); unzip it with `cd data && unzip 3dtwins.zip` (its `README.md` describes the format).

## Pair classifier (identical / similar / different)

The classifier takes several image crops of two objects and predicts whether they are
**identical**, **similar** or **different**. Frozen DINOv2-small features of each view
(blocks 1, 3, 5, 8, concatenated and projected) are processed by alternating
**frame / object / global** attention over the views of both objects (5 views per object).
The per-view features of each object are averaged and compared with cosine similarity, which is
mapped to a label with two thresholds:

| similarity | label |
|---|---|
| `< 0.33` | different |
| `[0.33, 0.66)` | similar |
| `>= 0.66` | identical |

The model is trained with a ternary triplet loss on 3DTwins pairs. Each batch holds all the
identical, similar and different pairs of a set of anchor objects.

### Installation

```bash
conda create -n lookalike3d python=3.10 -y
conda activate lookalike3d
# install torch / torchvision for your CUDA version first (https://pytorch.org), then
pip install -r requirements.txt
```

DINOv2 weights (`facebook/dinov2-small`) are downloaded from the Hugging Face Hub on first use.

### Data layout

All data paths come from one option, `data.root`. The unzipped `data/3dtwins/` already holds `annotations/`, `splits/` and `pairs_cache/`; build `crops/` and `visibility/` into it with `scripts/prep_crops.sh` (below) and use `data.root=data/3dtwins`.

```
<data.root>/
├── annotations/<scene_id>.json            # 3DTwins pair annotations per ScanNet++ scene
├── crops/img_crops/<scene_id>/<image>_<obj_id>.jpg   # object crops from the DSLR images
├── visibility/<scene_id>.json             # per-image object visibility, used to rank the views
├── splits/
│   ├── train.txt                          # ScanNet++ scene ids, one per line
│   └── val.txt
└── pairs_cache/
    ├── train.json                         # training pairs
    ├── train_eval.json                    # fixed subset of the train pairs, evaluated during training
    └── val.json                           # validation pairs
```

- **Annotation file** (`annotations/<scene_id>.json`): `templates` (groups of identical objects,
  each `{"class_name", "objects": [obj_id, ...]}`), `similar_pairs`
  (`{"pair": [id1, id2], "classification": [similarity types]}`) and `different_pairs` (`[id1, id2]`).
- **Visibility file** (`visibility/<scene_id>.json`):
  `{"images": {"<image>": {"objects": {"<obj_id>": {"visible_vertices_frac": float}}}}}`.
  For each object, the crops are ranked by this fraction and the top `general.num_views` are used.
  Objects with fewer crops repeat their last view.
- **Pairs cache** (`pairs_cache/*.json`): a list of pairs
  `{"scene_id1", "obj_id1", "scene_id2", "obj_id2", "obj_key1", "obj_key2", "type", "class_name1", "class_name2", ...}`.
  By default the views are picked again from `visibility/` when the dataset loads. If a cache
  already stores the chosen views (`imgs1_filepaths`, `imgs2_filepaths`, `img1_filepath`, ...),
  pass `data.use_cached_image_paths=true`. The `visibility/` caches are then not needed.

Every path can be overridden on its own, for example `data.crops_dir=...`,
`data.val_dataset.pairs_dataset_cache=...` or `data.val_dataset.scene_list_file=...`.

**Building the crops and visibility files from ScanNet++.** `scripts/prep_crops.sh` renders
every annotated object into the undistorted DSLR images of its scene, writes the visibility file
of each scene to `visibility/`, and saves crops from the 5 most visible views to `crops/img_crops/`.
It runs `semantic/prep/semantics_2d.py` from the [ScanNet++ toolkit](https://github.com/scannetpp/scannetpp)
with `configs/prep/crops_visibility.yaml`, on the objects listed in `pairs_cache/` (see
`prep/make_objkey_list.py`). It needs the ScanNet++ data, a GPU and these extra packages:

```bash
pip install open3d codetiming joblib loguru imageio munch lz4 scipy pyyaml ninja
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git
git clone https://github.com/scannetpp/scannetpp.git   # keep the directory name `scannetpp`

# all scenes in splits/{train,val}.txt
bash scripts/prep_crops.sh /path/to/scannetpp /path/to/scannetpp_data $DATA
# or a subset of scenes, e.g. one scene per cluster job
bash scripts/prep_crops.sh /path/to/scannetpp /path/to/scannetpp_data $DATA scenes_part0.txt
```

**Building the pairs caches from the annotations.** If you set a split's `pairs_dataset_cache`
to a new path and pass `general.save_data_cache_only=true`, the pairs are built from
`annotations/`, saved to that path, and the script exits:

```bash
python train.py data.root=$DATA general.save_data_cache_only=true \
    data.train_dataset.pairs_dataset_cache=$DATA/pairs_cache/train.json \
    data.train_dataset.add_extra_pairs=true data.scannetpp_data_dir=/path/to/scannetpp/data \
    data.train_eval_dataset.pairs_dataset_cache=null \
    data.val_dataset.pairs_dataset_cache=$DATA/pairs_cache/val.json
```

`add_extra_pairs` adds a different pair for every object that only appears in identical pairs.
It also adds an identical pair (two views of the same object) for every object that only appears
in similar or different pairs, so that more objects can serve as triplet anchors. This step needs
the ScanNet++ data and the [ScanNet++ toolkit](https://github.com/scannetpp/scannetpp) on the
`PYTHONPATH`. It was used for the training set only.

### Training

```bash
python train.py data.root=/path/to/3dtwins
# or: bash scripts/train.sh /path/to/3dtwins general.experiment_name=my_run
```

The defaults in `configs/` are the paper settings: DINOv2-small, layers `[1,3,5,8]` concatenated,
1 block of `[frame, object, global]` attention, 8 heads, dim 256, RoPE frequency 10000, 5 views
averaged, the triplet loss with margins `[0.4, 0.4, 0.8]`, Adam with lr 5e-5, batch size 128, and
rotation / flip / color-jitter / crop augmentation.

Outputs go to `<general.output_dir>/<general.experiment_name>/` (by default
`outputs/<date_time>/`):

- `epoch=..-step=..-val_iou_...ckpt`: the checkpoint with the best `val/iou`
- `best.ckpt`: a symlink to that checkpoint
- `last-epoch.ckpt`: the checkpoint from the end of the last epoch
- `csv/metrics.csv`: logged metrics
- `results/epoch_*_step_*/results_{train_eval,val}.json`: per-pair predictions

Useful options:

- Resume training: `general.resume_from=outputs/my_run/last-epoch.ckpt`
- Log to TensorBoard or Weights & Biases: `logging=tensorboard` or `logging=wandb`
- Add the threshold regularizer: `+loss@_loss_dict.loss2=ternary_thresh_reg`
- Train the single-view DINOv2 baseline: `+experiment=dinov2_baseline`
- Smaller runs: `data.train_dataset.subset=5000 trainer.max_epochs=2`

### Evaluation

```bash
python test.py data.root=/path/to/3dtwins general.checkpoint=checkpoints/lookalike3d_3dtwins.ckpt
# or: bash scripts/test.sh /path/to/3dtwins checkpoints/lookalike3d_3dtwins.ckpt
```

This prints overall and per-class precision, recall, accuracy, F1, IoU and the confusion matrix
(`val/iou` is the mean IoU over the three classes). It writes
`<output_dir>/<experiment_name>/metrics_val.json` and the per-pair predictions in
`results/eval/results_val.json`. Checkpoints trained with a non-default model need the same
overrides as in training, for example `+experiment=dinov2_baseline`.

### Inference on your own crops

```bash
python infer.py --checkpoint checkpoints/lookalike3d_3dtwins.ckpt \
    --obj1 obj1_view0.jpg obj1_view1.jpg obj1_view2.jpg \
    --obj2 obj2_view0.jpg obj2_view1.jpg
```

Give each object as 1 to N tight crops, best view first. The model uses the first 5 and repeats
the last crop if there are fewer. The crops are padded to a white square and resized to 224x224,
as in training. The script prints the similarity in [0, 1] and the label:

```json
{
  "similarity": 0.0201,
  "label": "different",
  "thresholds": [0.33, 0.66],
  "obj1": ["..."],
  "obj2": ["..."]
}
```

## Joint 3D reconstruction (SAM 3D Objects)

Reconstruct lookalike objects one by one, or as one shared shape from all instances or views. Setup and options are in [sam3d/README.md](sam3d/README.md).

```bash
export SAM3D_ROOT=/path/to/sam-3d-objects PYTHONPATH=$SAM3D_ROOT:$PYTHONPATH
python sam3d/run_sam3d.py --mode joint --image scene.jpg --masks obj1.png obj2.png --out out/joint
python sam3d/run_sam3d.py --mode joint --inputs view1.jpg:mask1.png view2.jpg:mask2.png --out out/multiview
```

## Citation
If you find our work useful, please consider citing
```
@inproceedings{yeshwanth2026lookalike3d,
  title={Lookalike3D: Seeing Double in 3D},
  author={Yeshwanth, Chandan and Dai, Angela},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```
