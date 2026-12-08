#!/bin/bash
# Single-view and joint SAM 3D Objects reconstruction of lookalike objects.
# Requires SAM 3D Objects (see sam3d/README.md); set SAM3D_ROOT to its repo root.
set -e
: "${SAM3D_ROOT:?set SAM3D_ROOT to the sam-3d-objects repo root}"
export PYTHONPATH=$SAM3D_ROOT:$PYTHONPATH

IMAGE=path/to/image.jpg            # one image showing several identical objects
MASKS="path/to/obj1.png path/to/obj2.png"

# each instance reconstructed independently
python sam3d/run_sam3d.py --mode single --image $IMAGE --masks $MASKS --out outputs/sam3d/single

# one shared shape from all instances, placed at every instance
python sam3d/run_sam3d.py --mode joint --image $IMAGE --masks $MASKS --out outputs/sam3d/joint

# the same object seen in several images (multi-view)
# python sam3d/run_sam3d.py --mode joint --inputs view1.jpg:mask1.png view2.jpg:mask2.png --out outputs/sam3d/multiview
