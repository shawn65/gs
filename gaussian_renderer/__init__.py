#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from scene.gaussian_model import GaussianModel

from .backend_cuda import render_cuda
from .backend_pytorch import render_pytorch


def render(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color,
    scaling_modifier=1.0,
    separate_sh=False,
    override_color=None,
    use_trained_exp=False,
):
    backend = getattr(pipe, "rasterizer_backend", "cuda")

    if backend == "cuda":
        return render_cuda(
            viewpoint_camera,
            pc,
            pipe,
            bg_color,
            scaling_modifier=scaling_modifier,
            separate_sh=separate_sh,
            override_color=override_color,
            use_trained_exp=use_trained_exp,
        )

    if backend == "pytorch":
        return render_pytorch(
            viewpoint_camera,
            pc,
            pipe,
            bg_color,
            scaling_modifier=scaling_modifier,
            separate_sh=separate_sh,
            override_color=override_color,
            use_trained_exp=use_trained_exp,
        )

    raise ValueError(
        f"Unknown rasterizer backend '{backend}'. Supported values are 'cuda' and 'pytorch'."
    )
