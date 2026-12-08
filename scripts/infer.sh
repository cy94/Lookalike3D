#!/bin/bash
# Classify one object pair from image crops (1..N views per object, best view first).
# Usage: bash scripts/infer.sh CHECKPOINT "obj1_view0.jpg obj1_view1.jpg" "obj2_view0.jpg obj2_view1.jpg"
set -e
CKPT=${1:?usage: infer.sh CHECKPOINT "OBJ1_CROPS" "OBJ2_CROPS"}
OBJ1=${2:?usage: infer.sh CHECKPOINT "OBJ1_CROPS" "OBJ2_CROPS"}
OBJ2=${3:?usage: infer.sh CHECKPOINT "OBJ1_CROPS" "OBJ2_CROPS"}
python infer.py --checkpoint $CKPT --obj1 $OBJ1 --obj2 $OBJ2
