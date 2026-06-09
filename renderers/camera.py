"""
Camera-ray generation shared by the sphere tracer and the volume renderer.

Given a camera-to-world matrix and pinhole intrinsics, this produces one ray
(origin + unit direction) per pixel. The convention here matches the implicit
demo scenes: +z points into the scene, +x right, +y down.
"""

import torch


def camera_param_to_rays(c2w, intrinsics, H=128, W=128):
    """Generate per-pixel rays for a pinhole camera.

    Args:
        c2w: [4, 4] camera-to-world transform.
        intrinsics: [fx, fy, cx, cy].
        H, W: image height and width.

    Returns:
        ray_origins: [H, W, 3]
        ray_directions: [H, W, 3]  (unit length)
    """
    device = c2w.device
    fx, fy, cx, cy = intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3]

    # Pixel-center grid; j indexes rows (y), i indexes columns (x).
    j, i = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )

    x_cam = (i + 0.5 - cx) / fx
    y_cam = (j + 0.5 - cy) / fy
    z_cam = torch.ones_like(x_cam)
    dirs_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)  # [H, W, 3]

    # Rotate directions into world space with the rotation block of c2w.
    R = c2w[:3, :3].to(device)
    ray_directions = dirs_cam @ R.T
    ray_directions = ray_directions / torch.norm(ray_directions, dim=-1, keepdim=True)

    # All rays share the camera's world position as their origin.
    origin = c2w[:3, 3]
    ray_origins = origin.expand(H, W, 3)

    return ray_origins, ray_directions
