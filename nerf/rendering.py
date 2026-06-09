"""
Differentiable volume rendering for NeRF, in flat ray-batch form.

This is the same alpha-compositing integral used in `renderers/volume_rendering.py`
for the analytic scenes, written here to operate on a flat batch of rays
[R, ...] (rather than an [H, W, ...] grid) so we can train on randomly sampled
rays, and with stratified sampling along each ray.
"""

import torch
from torch import Tensor

from .dataset import get_rays


def render_rays(
    field,
    rays_o: Tensor,       # [R, 3]
    rays_d: Tensor,       # [R, 3] (unnormalised, Blender convention)
    near: float,
    far: float,
    n_samples: int = 64,
    perturb: bool = True,
    white_background: bool = True,
):
    """Render a batch of rays to RGB by sampling and alpha-compositing.

    Returns a dict with `rgb` [R, 3], `depth` [R], and `acc` [R] (the total
    accumulated opacity along each ray).
    """
    device = rays_o.device
    R = rays_o.shape[0]

    # Sample depths, shared structure across rays.
    t_vals = torch.linspace(0.0, 1.0, n_samples, device=device)
    z_vals = near * (1.0 - t_vals) + far * t_vals          # [n_samples]
    z_vals = z_vals.expand(R, n_samples).clone()           # [R, n_samples]

    if perturb:
        # Stratified sampling: jitter each sample within its bin.
        mids = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
        upper = torch.cat([mids, z_vals[:, -1:]], dim=-1)
        lower = torch.cat([z_vals[:, :1], mids], dim=-1)
        z_vals = lower + (upper - lower) * torch.rand_like(z_vals)

    # Points along each ray: [R, n_samples, 3].
    points = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., None]

    density, color = field(points.reshape(-1, 3))
    density = density.view(R, n_samples)                   # [R, n_samples]
    color = color.view(R, n_samples, 3)                    # [R, n_samples, 3]

    # Distance between adjacent samples, scaled into world units by |rays_d|.
    dists = z_vals[:, 1:] - z_vals[:, :-1]
    dists = torch.cat([dists, torch.full_like(dists[:, :1], 1e10)], dim=-1)
    dists = dists * torch.norm(rays_d[:, None, :], dim=-1)

    alpha = 1.0 - torch.exp(-density * dists)              # [R, n_samples]
    # Transmittance T_i = product of (1 - alpha_j) for j < i (exclusive cumprod).
    ones = torch.ones_like(alpha[:, :1])
    transmittance = torch.cumprod(torch.cat([ones, 1.0 - alpha + 1e-10], dim=-1), dim=-1)[:, :-1]
    weights = alpha * transmittance                        # [R, n_samples]

    rgb = torch.sum(weights[..., None] * color, dim=-2)    # [R, 3]
    depth = torch.sum(weights * z_vals, dim=-1)            # [R]
    acc = torch.sum(weights, dim=-1)                       # [R]

    if white_background:
        rgb = rgb + (1.0 - acc[..., None])

    return {"rgb": rgb, "depth": depth, "acc": acc}


@torch.no_grad()
def render_image(field, c2w, H, W, focal, near, far, n_samples=64, chunk=4096, white_background=True):
    """Render a full image from a camera pose, in chunks to bound memory."""
    rays_o, rays_d = get_rays(H, W, focal, c2w)
    rays_o = rays_o.reshape(-1, 3)
    rays_d = rays_d.reshape(-1, 3)

    rgb_chunks = []
    for start in range(0, rays_o.shape[0], chunk):
        out = render_rays(
            field,
            rays_o[start:start + chunk],
            rays_d[start:start + chunk],
            near, far, n_samples,
            perturb=False,
            white_background=white_background,
        )
        rgb_chunks.append(out["rgb"])
    return torch.cat(rgb_chunks, dim=0).view(H, W, 3)
