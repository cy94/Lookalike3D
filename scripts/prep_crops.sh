#!/bin/bash
# Build the object crops and visibility files of 3DTwins from ScanNet++.
#   <DATA_ROOT>/crops/img_crops/<scene_id>/<image>_<obj_id>.jpg   top-5 views of every annotated object
#   <DATA_ROOT>/visibility/<scene_id>.json                         per-image object visibility
# Needs the ScanNet++ data, the ScanNet++ toolkit (https://github.com/scannetpp/scannetpp)
# and nvdiffrast (see README). Scenes are processed one by one; pass a subset of
# scene ids with SCENES_FILE to parallelize across jobs.
# Usage: bash scripts/prep_crops.sh SCANNETPP_TOOLKIT SCANNETPP_DATA DATA_ROOT [SCENES_FILE]
set -e
TOOLKIT=$(realpath ${1:?usage: prep_crops.sh SCANNETPP_TOOLKIT SCANNETPP_DATA DATA_ROOT [SCENES_FILE]})
SPP_DATA=$(realpath ${2:?missing SCANNETPP_DATA})
DATA_ROOT=$(realpath ${3:?missing DATA_ROOT})
REPO=$(realpath $(dirname $0)/..)

if [ -n "$4" ]; then
    SCENES=$(realpath $4)
else
    SCENES=$DATA_ROOT/splits/all.txt
    cat $DATA_ROOT/splits/train.txt $DATA_ROOT/splits/val.txt | sort -u > $SCENES
fi

OBJKEYS=$DATA_ROOT/objkeys.json
[ -f $OBJKEYS ] || python $REPO/prep/make_objkey_list.py --pairs $DATA_ROOT/pairs_cache/*.json --out $OBJKEYS

# the toolkit imports both `common.*` and `scannetpp.common.*`
export PYTHONPATH=$TOOLKIT:$(dirname $TOOLKIT):$PYTHONPATH
cd $TOOLKIT
python semantic/prep/semantics_2d.py \
    --config-path $REPO/configs/prep --config-name crops_visibility \
    data_root=$SPP_DATA \
    scene_list_file=$SCENES \
    filter_objkeys_list_file=$OBJKEYS \
    visiblity_cache_dir=$DATA_ROOT/visibility \
    save_dir_root=$DATA_ROOT \
    hydra.run.dir=$DATA_ROOT/logs/prep_crops/\${now:%Y-%m-%d_%H-%M-%S}
