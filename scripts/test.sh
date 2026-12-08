#!/bin/bash
# Evaluate a checkpoint on the 3DTwins val split.
# Usage: bash scripts/test.sh /path/to/3dtwins /path/to/best.ckpt [extra hydra overrides]
set -e
DATA_ROOT=${1:?usage: test.sh DATA_ROOT CHECKPOINT [overrides]}
CKPT=${2:?usage: test.sh DATA_ROOT CHECKPOINT [overrides]}
shift 2
python test.py \
    data.root=$DATA_ROOT \
    general.checkpoint=$CKPT \
    general.output_dir=outputs \
    general.experiment_name=eval \
    "$@"
