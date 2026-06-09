"""
Loader for the NeRF-synthetic ("Blender") dataset layout.

A scene directory looks like:

    <scene>/
        transforms_train.json
        transforms_val.json
        transforms_test.json
        train/r_0.png, r_1.png, ...
        ...

Each `transforms_*.json` holds a `camera_angle_x` (horizontal field of view) and
a list of frames, each with a 4x4 `transform_matrix` (camera-to-world) and a
`file_path`. Images are RGBA with a transparent background; we composite them
over white, which is the standard convention for this dataset.
"""

import json
import os
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


def get_rays(H: int, W: int, focal: float, c2w: Tensor):
    """Per-pixel ray origins and directions for one Blender camera.

    Uses the OpenGL/Blender camera convention: the camera looks down its local
    -z axis, with +x right and +y up. Returns origins and directions, both
    [H, W, 3]; directions are NOT normalised (NeRF integrates in world units of
    the ray parameter t, which assumes the -1 z-component below).
    """
    device = c2w.device
    j, i = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )
    dirs = torch.stack(
        [(i - W * 0.5) / focal, -(j - H * 0.5) / focal, -torch.ones_like(i)],
        dim=-1,
    )  # [H, W, 3] in camera space

    rays_d = dirs @ c2w[:3, :3].T          # rotate to world space
    rays_o = c2w[:3, 3].expand(rays_d.shape)
    return rays_o, rays_d


@dataclass
class NeRFScene:
    images: Tensor   # [N, H, W, 3] in [0, 1]
    poses: Tensor    # [N, 4, 4] camera-to-world
    focal: float
    H: int
    W: int

    def to(self, device):
        self.images = self.images.to(device)
        self.poses = self.poses.to(device)
        return self


def load_blender_scene(root: str, split: str = "train", downsample: int = 1, white_background: bool = True) -> NeRFScene:
    """Load one split of a NeRF-synthetic scene into a `NeRFScene`."""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Pillow is required to load images: pip install pillow") from exc

    with open(os.path.join(root, f"transforms_{split}.json")) as f:
        meta = json.load(f)

    images = []
    poses = []
    H = W = None
    for frame in meta["frames"]:
        path = os.path.join(root, frame["file_path"] + ".png")
        img = Image.open(path).convert("RGBA")
        if downsample > 1:
            img = img.resize((img.width // downsample, img.height // downsample), Image.LANCZOS)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 4]

        rgb, alpha = arr[..., :3], arr[..., 3:4]
        if white_background:
            rgb = rgb * alpha + (1.0 - alpha)  # composite over white

        if H is None:
            H, W = rgb.shape[:2]
        images.append(torch.from_numpy(rgb))
        poses.append(torch.tensor(frame["transform_matrix"], dtype=torch.float32))

    focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
    return NeRFScene(
        images=torch.stack(images),
        poses=torch.stack(poses),
        focal=float(focal),
        H=H,
        W=W,
    )
