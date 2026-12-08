"""Joint (multi-instance / multi-view) inference for SAM 3D Objects.

A single SAM 3D Objects generation is conditioned on several (image, mask)
inputs, e.g. several instances of an identical object in one image, or the same
object seen in several images. At every flow-matching step of both stages
(sparse structure and structured latent) the velocity is predicted once per
input and averaged ("multidiffusion"), or the conditioning input is cycled
across steps ("stochastic").

This works on top of an unmodified upstream ``sam-3d-objects`` install: the
generators' ``_generate_dynamics`` is wrapped only for the duration of a call.
"""
from contextlib import contextmanager
from typing import List, Literal, Optional

import numpy as np
import torch
from loguru import logger
from sam3d_objects.data.utils import tree_tensor_map

Mode = Literal["multidiffusion", "stochastic"]
MODES = ("multidiffusion", "stochastic")


@contextmanager
def multi_condition(generator, conds, mode: Mode):
    """Make ``generator`` use every condition in ``conds`` at each sampling step.

    ``conds`` is a list of ``(args, kwargs)`` condition inputs, as returned by
    ``InferencePipeline.get_condition_input``. The generator is called by the
    pipeline with the first condition; the wrapper replaces it at every step.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    original = generator._generate_dynamics
    n_cond_args = len(conds[0][0])
    step = [0]

    def wrapped(x_t, t, *args, **kwargs):
        # args = (<solver args, e.g. shortcut step size d>, *condition args)
        lead = args[: len(args) - n_cond_args]
        if mode == "stochastic":
            cond_args, cond_kwargs = conds[step[0] % len(conds)]
            step[0] += 1
            return original(x_t, t, *lead, *cond_args, **{**kwargs, **cond_kwargs})
        preds = [
            original(x_t, t, *lead, *cond_args, **{**kwargs, **cond_kwargs})
            for cond_args, cond_kwargs in conds
        ]
        return tree_tensor_map(lambda *xs: sum(xs) / len(xs), *preds)

    generator._generate_dynamics = wrapped
    try:
        yield
    finally:
        del generator._generate_dynamics  # back to the class method
        assert generator._generate_dynamics == original


def run_joint(
    pipeline,
    rgba_images: List[np.ndarray],
    seed: Optional[int] = 42,
    mode: Mode = "multidiffusion",
    decode_formats=None,
) -> dict:
    """Reconstruct one shared shape from several RGBA inputs (mask in alpha).

    Args:
        pipeline: ``InferencePipelinePointMap`` (``Inference(...)._pipeline``).
        rgba_images: HxWx4 uint8 arrays, one per instance / view. Inputs may
            come from the same image (different masks) or different images.
        seed: random seed.
        mode: ``multidiffusion`` (average all conditions every step) or
            ``stochastic`` (cycle through conditions over steps).

    Returns:
        dict with the canonical shape (``glb`` mesh, ``gaussian``), ``coords``
        and ``slat``. The shape is in SAM3D's canonical object frame; place it
        in each image with that instance's single-view pose (see run_sam3d.py).
    """
    with pipeline.device:
        # pointmaps are computed once per distinct RGB image
        pointmaps = {}
        ss_inputs, slat_inputs = [], []
        for rgba in rgba_images:
            key = hash(rgba[..., :3].tobytes())
            if key not in pointmaps:
                pointmaps[key] = pipeline.compute_pointmap(rgba)["pointmap"]
            ss_inputs.append(
                pipeline.preprocess_image(rgba, pipeline.ss_preprocessor, pointmap=pointmaps[key])
            )
            slat_inputs.append(pipeline.preprocess_image(rgba, pipeline.slat_preprocessor))

        if seed is not None:
            torch.manual_seed(seed)

        # stage 1: sparse structure
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=pipeline.shape_model_dtype):
            ss_conds = [
                pipeline.get_condition_input(
                    pipeline.condition_embedders["ss_condition_embedder"],
                    d,
                    pipeline.ss_condition_input_mapping,
                )
                for d in ss_inputs
            ]
        logger.info(f"Joint stage 1 with {len(ss_conds)} conditions, mode={mode}")
        with multi_condition(pipeline.models["ss_generator"], ss_conds, mode):
            ss_return_dict = pipeline.sample_sparse_structure(ss_inputs[0])
        coords = ss_return_dict["coords"]

        # stage 2: structured latent on the shared sparse structure
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=pipeline.dtype):
            slat_conds = []
            for d in slat_inputs:
                cond_args, cond_kwargs = pipeline.get_condition_input(
                    pipeline.condition_embedders["slat_condition_embedder"],
                    d,
                    pipeline.slat_condition_input_mapping,
                )
                slat_conds.append((tuple(cond_args) + (coords.cpu().numpy(),), cond_kwargs))
        logger.info(f"Joint stage 2 with {len(slat_conds)} conditions, mode={mode}")
        with multi_condition(pipeline.models["slat_generator"], slat_conds, mode):
            slat = pipeline.sample_slat(slat_inputs[0], coords, inference_steps=None)

        outputs = pipeline.decode_slat(
            slat, pipeline.decode_formats if decode_formats is None else decode_formats
        )
        outputs = pipeline.postprocess_slat_output(
            outputs,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            use_vertex_color=True,
        )
        return {**outputs, "coords": coords.detach().cpu(), "slat": slat}
