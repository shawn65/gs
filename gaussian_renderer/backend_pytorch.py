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

import math

import torch

from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh


BLOCK_X = 16
BLOCK_Y = 16
H_VAR = 0.3
MIN_ALPHA = 1.0 / 255.0
CHUNK_SIZE = 128


def _ndc_to_pix(v: torch.Tensor, size: int) -> torch.Tensor:
    return ((v + 1.0) * size - 1.0) * 0.5


def _transform_point4x3(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    m = matrix.reshape(-1)
    x = m[0] * points[:, 0] + m[4] * points[:, 1] + m[8] * points[:, 2] + m[12]
    y = m[1] * points[:, 0] + m[5] * points[:, 1] + m[9] * points[:, 2] + m[13]
    z = m[2] * points[:, 0] + m[6] * points[:, 1] + m[10] * points[:, 2] + m[14]
    return torch.stack((x, y, z), dim=1)


def _transform_point4x4(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    m = matrix.reshape(-1)
    x = m[0] * points[:, 0] + m[4] * points[:, 1] + m[8] * points[:, 2] + m[12]
    y = m[1] * points[:, 0] + m[5] * points[:, 1] + m[9] * points[:, 2] + m[13]
    z = m[2] * points[:, 0] + m[6] * points[:, 1] + m[10] * points[:, 2] + m[14]
    w = m[3] * points[:, 0] + m[7] * points[:, 1] + m[11] * points[:, 2] + m[15]
    return torch.stack((x, y, z, w), dim=1)


def _compute_cov3d(scales: torch.Tensor, scale_modifier: float, rotations: torch.Tensor) -> torch.Tensor:
    s = scale_modifier * scales

    r = rotations[:, 0]
    x = rotations[:, 1]
    y = rotations[:, 2]
    z = rotations[:, 3]

    R = torch.stack(
        (
            torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - r * z), 2.0 * (x * z + r * y)), dim=1),
            torch.stack((2.0 * (x * y + r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - r * x)), dim=1),
            torch.stack((2.0 * (x * z - r * y), 2.0 * (y * z + r * x), 1.0 - 2.0 * (x * x + y * y)), dim=1),
        ),
        dim=1,
    )

    S = torch.diag_embed(s)
    M = torch.bmm(S, R)
    Sigma = torch.bmm(M.transpose(1, 2), M)

    cov3d = torch.stack(
        (
            Sigma[:, 0, 0],
            Sigma[:, 0, 1],
            Sigma[:, 0, 2],
            Sigma[:, 1, 1],
            Sigma[:, 1, 2],
            Sigma[:, 2, 2],
        ),
        dim=1,
    )
    return cov3d


def _cov3d_to_matrix(cov3d: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((cov3d.shape[0], 3, 3), dtype=cov3d.dtype, device=cov3d.device)
    out[:, 0, 0] = cov3d[:, 0]
    out[:, 0, 1] = cov3d[:, 1]
    out[:, 0, 2] = cov3d[:, 2]
    out[:, 1, 0] = cov3d[:, 1]
    out[:, 1, 1] = cov3d[:, 3]
    out[:, 1, 2] = cov3d[:, 4]
    out[:, 2, 0] = cov3d[:, 2]
    out[:, 2, 1] = cov3d[:, 4]
    out[:, 2, 2] = cov3d[:, 5]
    return out


def _compute_cov2d(
    means3d: torch.Tensor,
    cov3d: torch.Tensor,
    viewmatrix: torch.Tensor,
    focal_x: float,
    focal_y: float,
    tan_fovx: float,
    tan_fovy: float,
):
    t = _transform_point4x3(means3d, viewmatrix)

    limx = 1.3 * tan_fovx
    limy = 1.3 * tan_fovy
    txtz = t[:, 0] / t[:, 2]
    tytz = t[:, 1] / t[:, 2]
    tx = torch.clamp(txtz, -limx, limx) * t[:, 2]
    ty = torch.clamp(tytz, -limy, limy) * t[:, 2]

    tz = t[:, 2]
    tz2 = tz * tz

    J = torch.zeros((means3d.shape[0], 3, 3), dtype=means3d.dtype, device=means3d.device)
    J[:, 0, 0] = focal_x / tz
    J[:, 0, 2] = -(focal_x * tx) / tz2
    J[:, 1, 1] = focal_y / tz
    J[:, 1, 2] = -(focal_y * ty) / tz2

    m = viewmatrix.reshape(-1)
    W = torch.tensor(
        [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]],
        dtype=means3d.dtype,
        device=means3d.device,
    )

    T = torch.matmul(W.unsqueeze(0), J)
    Vrk = _cov3d_to_matrix(cov3d)
    cov = torch.matmul(torch.matmul(T.transpose(1, 2), Vrk.transpose(1, 2)), T)

    return cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]


def _compute_colors_from_sh(pc: GaussianModel, viewpoint_camera, features: torch.Tensor) -> torch.Tensor:
    shs_view = features.transpose(1, 2).contiguous().view(-1, 3, (pc.max_sh_degree + 1) ** 2)
    dir_pp = pc.get_xyz - viewpoint_camera.camera_center.unsqueeze(0)
    dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp_min(1e-8)
    sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
    return torch.clamp_min(sh2rgb + 0.5, 0.0)


def _rasterize_tiles(
    image_height: int,
    image_width: int,
    bg_color: torch.Tensor,
    points_xy: torch.Tensor,
    conic_opacity: torch.Tensor,
    depths: torch.Tensor,
    colors: torch.Tensor,
    rect_min: torch.Tensor,
    rect_max: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = points_xy.device
    dtype = points_xy.dtype

    out_color = bg_color.view(3, 1, 1).expand(3, image_height, image_width).clone()
    out_invdepth = torch.zeros((1, image_height, image_width), dtype=dtype, device=device)

    tile_grid_x = (image_width + BLOCK_X - 1) // BLOCK_X
    tile_grid_y = (image_height + BLOCK_Y - 1) // BLOCK_Y

    for ty in range(tile_grid_y):
        y0 = ty * BLOCK_Y
        y1 = min(y0 + BLOCK_Y, image_height)

        for tx in range(tile_grid_x):
            x0 = tx * BLOCK_X
            x1 = min(x0 + BLOCK_X, image_width)

            in_tile = (
                (rect_min[:, 0] <= tx)
                & (rect_max[:, 0] > tx)
                & (rect_min[:, 1] <= ty)
                & (rect_max[:, 1] > ty)
            )
            if not in_tile.any().item():
                continue

            gaussian_ids = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
            depth_order = torch.argsort(depths[gaussian_ids])
            gaussian_ids = gaussian_ids[depth_order]

            tile_xy = points_xy[gaussian_ids]
            tile_conic_opacity = conic_opacity[gaussian_ids]
            tile_depths = depths[gaussian_ids]
            tile_colors = colors[gaussian_ids]

            xs = torch.arange(x0, x1, device=device, dtype=dtype)
            ys = torch.arange(y0, y1, device=device, dtype=dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            pix = torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=1)

            num_pixels = pix.shape[0]
            tile_T = torch.ones((num_pixels,), dtype=dtype, device=device)
            tile_color = torch.zeros((num_pixels, 3), dtype=dtype, device=device)
            tile_invdepth = torch.zeros((num_pixels,), dtype=dtype, device=device)

            for chunk_start in range(0, gaussian_ids.shape[0], CHUNK_SIZE):
                chunk_end = min(chunk_start + CHUNK_SIZE, gaussian_ids.shape[0])
                xy_chunk = tile_xy[chunk_start:chunk_end]
                conic_opacity_chunk = tile_conic_opacity[chunk_start:chunk_end]
                colors_chunk = tile_colors[chunk_start:chunk_end]
                invdepth_chunk = (1.0 / tile_depths[chunk_start:chunk_end])[:, None]

                d = xy_chunk[:, None, :] - pix[None, :, :]
                dx = d[:, :, 0]
                dy = d[:, :, 1]

                power = (
                    -0.5
                    * (
                        conic_opacity_chunk[:, 0:1] * dx * dx
                        + conic_opacity_chunk[:, 2:3] * dy * dy
                    )
                    - conic_opacity_chunk[:, 1:2] * dx * dy
                )

                alpha_chunk = conic_opacity_chunk[:, 3:4] * torch.exp(power)
                alpha_chunk = torch.where(power > 0.0, torch.zeros_like(alpha_chunk), alpha_chunk)
                alpha_chunk = torch.clamp(alpha_chunk, max=0.99)
                alpha_chunk = torch.where(alpha_chunk < MIN_ALPHA, torch.zeros_like(alpha_chunk), alpha_chunk)

                cumprod = torch.cumprod(1.0 - alpha_chunk, dim=0)
                T_before = torch.cat(
                    (
                        torch.ones((1, num_pixels), dtype=dtype, device=device),
                        cumprod[:-1],
                    ),
                    dim=0,
                )
                T_before = T_before * tile_T[None, :]
                contrib = alpha_chunk * T_before

                tile_color = tile_color + (contrib[:, :, None] * colors_chunk[:, None, :]).sum(dim=0)
                tile_invdepth = tile_invdepth + (contrib * invdepth_chunk).sum(dim=0)
                tile_T = tile_T * cumprod[-1]

                if (tile_T < 1e-4).all().item():
                    break

            tile_color = tile_color + tile_T[:, None] * bg_color[None, :]

            tile_h = y1 - y0
            tile_w = x1 - x0
            out_color[:, y0:y1, x0:x1] = tile_color.transpose(0, 1).reshape(3, tile_h, tile_w)
            out_invdepth[0, y0:y1, x0:x1] = tile_invdepth.reshape(tile_h, tile_w)

    return out_color, out_invdepth


def render_pytorch(
    viewpoint_camera,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    separate_sh=False,
    override_color=None,
    use_trained_exp=False,
):
    """Render the scene with a pure PyTorch rasterizer (no custom CUDA extension)."""

    output_dtype = pc.get_xyz.dtype
    device = pc.get_xyz.device
    work_dtype = output_dtype

    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=work_dtype, device=device, requires_grad=True)
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass

    image_height = int(viewpoint_camera.image_height)
    image_width = int(viewpoint_camera.image_width)

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    focal_y = image_height / (2.0 * tanfovy)
    focal_x = image_width / (2.0 * tanfovx)

    means3d = pc.get_xyz.to(work_dtype)
    opacities = pc.get_opacity.squeeze(-1).to(work_dtype)

    if pipe.compute_cov3D_python:
        cov3d = pc.get_covariance(scaling_modifier).to(work_dtype)
    else:
        cov3d = _compute_cov3d(pc.get_scaling.to(work_dtype), scaling_modifier, pc.get_rotation.to(work_dtype))

    if override_color is not None:
        colors = override_color.to(work_dtype)
    else:
        if pipe.convert_SHs_python:
            colors = _compute_colors_from_sh(pc, viewpoint_camera, pc.get_features).to(work_dtype)
        else:
            if separate_sh:
                sh_features = torch.cat((pc.get_features_dc, pc.get_features_rest), dim=1)
            else:
                sh_features = pc.get_features
            colors = _compute_colors_from_sh(pc, viewpoint_camera, sh_features).to(work_dtype)

    viewmatrix = viewpoint_camera.world_view_transform.to(work_dtype)
    projmatrix = viewpoint_camera.full_proj_transform.to(work_dtype)

    p_view = _transform_point4x3(means3d, viewmatrix)
    p_hom = _transform_point4x4(means3d, projmatrix)
    p_w = 1.0 / (p_hom[:, 3] + 1e-7)
    p_proj = p_hom[:, :3] * p_w[:, None]

    means2d_projected = torch.stack(
        (_ndc_to_pix(p_proj[:, 0], image_width), _ndc_to_pix(p_proj[:, 1], image_height)),
        dim=1,
    )
    means2d = means2d_projected + screenspace_points[:, :2]

    cov_xx, cov_xy, cov_yy = _compute_cov2d(
        means3d,
        cov3d,
        viewmatrix,
        focal_x,
        focal_y,
        tanfovx,
        tanfovy,
    )

    det_cov = cov_xx * cov_yy - cov_xy * cov_xy
    cov_xx_h = cov_xx + H_VAR
    cov_yy_h = cov_yy + H_VAR
    det = cov_xx_h * cov_yy_h - cov_xy * cov_xy

    h_convolution_scaling = torch.ones_like(det)
    if pipe.antialiasing:
        h_convolution_scaling = torch.sqrt(torch.clamp(det_cov / det, min=0.000025))

    safe_det = torch.where(det != 0.0, det, torch.ones_like(det))
    conic_x = cov_yy_h / safe_det
    conic_y = -cov_xy / safe_det
    conic_z = cov_xx_h / safe_det

    mid = 0.5 * (cov_xx_h + cov_yy_h)
    discr = torch.sqrt(torch.clamp(mid * mid - det, min=0.1))
    lambda1 = mid + discr
    lambda2 = mid - discr
    my_radius = torch.ceil(3.0 * torch.sqrt(torch.clamp(torch.maximum(lambda1, lambda2), min=0.0)))

    tile_grid_x = (image_width + BLOCK_X - 1) // BLOCK_X
    tile_grid_y = (image_height + BLOCK_Y - 1) // BLOCK_Y

    rect_min_x = torch.clamp(((means2d[:, 0] - my_radius) / BLOCK_X).to(torch.int64), min=0, max=tile_grid_x)
    rect_min_y = torch.clamp(((means2d[:, 1] - my_radius) / BLOCK_Y).to(torch.int64), min=0, max=tile_grid_y)
    rect_max_x = torch.clamp(
        ((means2d[:, 0] + my_radius + BLOCK_X - 1) / BLOCK_X).to(torch.int64),
        min=0,
        max=tile_grid_x,
    )
    rect_max_y = torch.clamp(
        ((means2d[:, 1] + my_radius + BLOCK_Y - 1) / BLOCK_Y).to(torch.int64),
        min=0,
        max=tile_grid_y,
    )

    tiles_touched = (rect_max_x - rect_min_x) * (rect_max_y - rect_min_y)
    valid = (p_view[:, 2] > 0.2) & (det != 0.0) & (tiles_touched > 0)

    radii = torch.zeros((means3d.shape[0],), dtype=torch.int32, device=device)
    radii[valid] = my_radius[valid].to(torch.int32)

    if valid.any().item():
        valid_ids = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        conic_opacity = torch.stack(
            (
                conic_x[valid_ids],
                conic_y[valid_ids],
                conic_z[valid_ids],
                opacities[valid_ids] * h_convolution_scaling[valid_ids],
            ),
            dim=1,
        )

        rendered_image, depth_image = _rasterize_tiles(
            image_height=image_height,
            image_width=image_width,
            bg_color=bg_color.to(device=device, dtype=work_dtype),
            points_xy=means2d[valid_ids],
            conic_opacity=conic_opacity,
            depths=p_view[valid_ids, 2],
            colors=colors[valid_ids],
            rect_min=torch.stack((rect_min_x[valid_ids], rect_min_y[valid_ids]), dim=1),
            rect_max=torch.stack((rect_max_x[valid_ids], rect_max_y[valid_ids]), dim=1),
        )
    else:
        rendered_image = (
            bg_color.to(device=device, dtype=work_dtype).view(3, 1, 1).expand(3, image_height, image_width).clone()
        )
        depth_image = torch.zeros((1, image_height, image_width), dtype=work_dtype, device=device)

    rendered_image = rendered_image.to(output_dtype)
    depth_image = depth_image.to(output_dtype)

    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = (
            torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1)
            + exposure[:3, 3, None, None]
        )

    rendered_image = rendered_image.clamp(0, 1)
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": (radii > 0).nonzero(),
        "radii": radii,
        "depth": depth_image,
    }
