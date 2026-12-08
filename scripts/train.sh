#!/bin/bash
# Train the Lookalike3D pair classifier (paper settings) on 3DTwins.
# Usage: bash scripts/train.sh /path/to/3dtwins [extra hydra overrides]
set -e
DATA_ROOT=${1:?usage: train.sh DATA_ROOT [overrides]}
shift
python train.py \
    data.root=$DATA_ROOT \
    general.output_dir=outputs \
    general.experiment_name=lookalike3d \
    "$@"
