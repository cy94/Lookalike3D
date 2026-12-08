# Joint reconstruction with SAM 3D Objects

`run_sam3d.py` reconstructs lookalike objects with [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects):

- **single**: every (image, mask) input is reconstructed on its own (plain SAM 3D Objects).
- **joint**: one shape is generated from all inputs together. At every flow-matching step of both SAM3D stages, the velocity is predicted once per input and averaged (`--joint_mode multidiffusion`, default), or the conditioning input is cycled over the steps (`--joint_mode stochastic`). The inputs can be identical instances in one image, or one object seen in several images (multi-view). The joint shape is then placed at every instance with that instance's single-view pose. By default it uses the median scale over all instances (`--joint_scale median`).

The joint sampler (`joint.py`) works on an unmodified SAM 3D Objects install. It only wraps the generators' dynamics function for the duration of a call.

## Setup

Install SAM 3D Objects and download its checkpoints by following its [setup guide](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md). We tested with commit `81a8237`.

```bash
git clone https://github.com/facebookresearch/sam-3d-objects.git
cd sam-3d-objects && git checkout 81a8237   # then follow doc/setup.md
export SAM3D_ROOT=$PWD                      # checkpoints in $SAM3D_ROOT/checkpoints/hf/
```

## Usage

Masks are binary images with the same size as their image (non-zero = object).

```bash
# single-view: each instance on its own
python sam3d/run_sam3d.py --mode single --image scene.jpg --masks obj1.png obj2.png --out out/single

# joint: identical instances in one image
python sam3d/run_sam3d.py --mode joint --image scene.jpg --masks obj1.png obj2.png obj3.png --out out/joint

# joint: one object in several images (multi-view)
python sam3d/run_sam3d.py --mode joint --inputs view1.jpg:mask1.png view2.jpg:mask2.png --out out/multiview
```

See `scripts/run_sam3d.sh` for a complete example.

| Output | Content |
|---|---|
| `<name>.ply` | single-view mesh, canonical object frame |
| `<name>_pose.pt` | single-view pose: `rotation` (quaternion), `translation`, `scale` |
| `<name>_posed.ply` | single-view mesh in the OpenCV camera frame of its image |
| `joint.ply` | joint mesh, canonical object frame (joint mode) |
| `<name>_joint_posed.ply` | joint mesh placed at `<name>`'s pose, camera frame (joint mode) |

Instance names default to the mask file stems (`--names` overrides them). Other options: `--seed` (default 42), `--no_layout_postprocess` (skip SAM3D's pose refinement), `--config` (a different `pipeline.yaml`).
