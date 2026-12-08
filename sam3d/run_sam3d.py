"""SAM 3D Objects inference for lookalike objects: single-view or joint.

  single  each (image, mask) input is reconstructed independently.
  joint   additionally reconstructs ONE shape conditioned on all inputs
          (identical instances in one image, or one object in several views),
          then places it at every instance using its single-view pose.

Examples:
  # two identical chairs in one image
  python sam3d/run_sam3d.py --mode joint --image img.jpg --masks chair1.png chair2.png --out out/
  # the same object seen in two images (multi-view)
  python sam3d/run_sam3d.py --mode joint --inputs a.jpg:a_mask.png b.jpg:b_mask.png --out out/

Outputs in --out (instance names default to the mask file stems):
  <name>.ply              single-view mesh, canonical object frame
  <name>_pose.pt          single-view pose {rotation (quat wxyz), translation, scale}
  <name>_posed.ply        single-view mesh in the OpenCV camera frame of its image
  joint.ply               joint mesh, canonical object frame            (joint mode)
  <name>_joint_posed.ply  joint mesh placed at <name>'s pose, camera frame (joint mode)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["single", "joint"], default="joint")
    p.add_argument("--image", help="input image shared by all --masks")
    p.add_argument("--masks", nargs="+", help="binary instance masks for --image")
    p.add_argument("--inputs", nargs="+", metavar="IMAGE:MASK",
                   help="(image, mask) pairs; images may differ (multi-view)")
    p.add_argument("--names", nargs="+", help="instance names (default: mask file stems)")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--sam3d_root", default=os.environ.get("SAM3D_ROOT"),
                   help="sam-3d-objects repo root (default: $SAM3D_ROOT)")
    p.add_argument("--config", default=None,
                   help="pipeline.yaml (default: <sam3d_root>/checkpoints/hf/pipeline.yaml)")
    p.add_argument("--joint_mode", choices=["multidiffusion", "stochastic"], default="multidiffusion")
    p.add_argument("--joint_scale", choices=["median", "instance"], default="median",
                   help="scale of the placed joint mesh: median over instances or per instance")
    p.add_argument("--no_layout_postprocess", action="store_true",
                   help="skip SAM3D's layout (pose) post-optimization in single-view runs")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.inputs:
        pairs = [s.rsplit(":", 1) for s in args.inputs]
    elif args.image and args.masks:
        pairs = [(args.image, m) for m in args.masks]
    else:
        p.error("give --image with --masks, or --inputs IMAGE:MASK ...")
    args.pairs = pairs
    args.names = args.names or [Path(m).stem for _, m in pairs]
    if len(args.names) != len(pairs) or len(set(args.names)) != len(pairs):
        p.error("--names must be unique, one per input")
    if args.mode == "joint" and len(pairs) < 2:
        p.error("joint mode needs at least two inputs")
    if not args.sam3d_root:
        p.error("set --sam3d_root or $SAM3D_ROOT")
    args.config = args.config or str(Path(args.sam3d_root) / "checkpoints/hf/pipeline.yaml")
    return args


# SAM3D canonical mesh (as exported by `glb`, y-up) -> OpenCV camera frame.
# Mirrors the fixed rotations SAM3D applies when posing objects.
_R_IN = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=torch.float32) @ torch.tensor(
    [[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.float32)
_R_OUT = torch.tensor([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.float32) @ torch.tensor(
    [[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=torch.float32)


def pose_mesh(mesh: trimesh.Trimesh, pose: dict, scale=None) -> trimesh.Trimesh:
    """Place a canonical SAM3D mesh in the camera frame (OpenCV: x right, y down, z forward)."""
    from pytorch3d.transforms import Transform3d, quaternion_to_matrix

    rotation = pose["rotation"].reshape(4).float().cpu()
    translation = pose["translation"].reshape(3).float().cpu()
    scale = pose["scale"].reshape(3).float().cpu() if scale is None else torch.as_tensor(scale).float()
    tfm = (Transform3d().scale(scale[None]).rotate(quaternion_to_matrix(rotation)[None])
           .translate(translation[None]))
    v = torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32)[None] @ _R_IN
    v = tfm.transform_points(v)[0] @ _R_OUT
    out = mesh.copy()
    out.vertices = v.numpy()
    return out


def main():
    args = parse_args()
    sys.path.insert(0, str(Path(args.sam3d_root) / "notebook"))
    from inference import Inference, load_image, load_mask
    from joint import run_joint

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    inference = Inference(args.config, compile=False)
    pipeline = inference._pipeline

    images = {path: load_image(path) for path in dict.fromkeys(img for img, _ in args.pairs)}
    rgbas = [inference.merge_mask_to_rgba(images[img], load_mask(mask)) for img, mask in args.pairs]

    # single-view reconstruction + pose of every instance
    poses = {}
    for name, rgba in zip(args.names, rgbas):
        print(f"[single] {name}")
        output = pipeline.run(
            rgba, None, args.seed,
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            with_layout_postprocess=not args.no_layout_postprocess,
            use_vertex_color=True,
        )
        pose = {k: output[k].detach().cpu() for k in ("rotation", "translation", "scale")}
        poses[name] = pose
        torch.save(pose, out_dir / f"{name}_pose.pt")
        output["glb"].export(out_dir / f"{name}.ply")
        pose_mesh(output["glb"], pose).export(out_dir / f"{name}_posed.ply")

    if args.mode == "joint":
        print(f"[joint] {len(rgbas)} inputs, {args.joint_mode}")
        output = run_joint(pipeline, rgbas, seed=args.seed, mode=args.joint_mode)
        joint_mesh = output["glb"]
        joint_mesh.export(out_dir / "joint.ply")
        median_scale = None
        if args.joint_scale == "median":
            median_scale = np.median(np.stack([p["scale"].reshape(3).numpy() for p in poses.values()]), axis=0)
        for name in args.names:
            pose_mesh(joint_mesh, poses[name], scale=median_scale).export(out_dir / f"{name}_joint_posed.ply")

    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
