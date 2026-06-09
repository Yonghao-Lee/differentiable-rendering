"""
Train a NeRF on a single Blender-synthetic scene.

The loop is plain stochastic ray training: each step samples a batch of random
rays from random training images, renders them with `render_rays`, and minimises
the MSE against the ground-truth pixel colours. Every so often it renders a
held-out view to disk; at the end it renders a 360-degree orbit and (if imageio
is available) writes it as a GIF.
"""

import math
import os

import numpy as np
import torch

from .dataset import get_rays, load_blender_scene
from .field import NeRFField
from .rendering import render_image, render_rays


def pose_spherical(theta_deg: float, phi_deg: float, radius: float) -> torch.Tensor:
    """Camera-to-world matrix looking at the origin from spherical coordinates."""
    def trans_t(t):
        return torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, t], [0, 0, 0, 1]], dtype=torch.float32)

    def rot_phi(phi):
        return torch.tensor(
            [[1, 0, 0, 0],
             [0, math.cos(phi), -math.sin(phi), 0],
             [0, math.sin(phi), math.cos(phi), 0],
             [0, 0, 0, 1]], dtype=torch.float32)

    def rot_theta(th):
        return torch.tensor(
            [[math.cos(th), 0, -math.sin(th), 0],
             [0, 1, 0, 0],
             [math.sin(th), 0, math.cos(th), 0],
             [0, 0, 0, 1]], dtype=torch.float32)

    c2w = trans_t(radius)
    c2w = rot_phi(math.radians(phi_deg)) @ c2w
    c2w = rot_theta(math.radians(theta_deg)) @ c2w
    # Flip to match the Blender world axes.
    flip = torch.tensor([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=torch.float32)
    return flip @ c2w


def train_nerf(
    data_root: str,
    out_dir: str = "outputs",
    downsample: int = 2,
    near: float = 2.0,
    far: float = 6.0,
    n_samples: int = 64,
    rays_per_batch: int = 1024,
    iters: int = 20000,
    lr: float = 5e-4,
    log_every: int = 500,
    device: str | None = None,
    seed: int = 0,
):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    scene = load_blender_scene(data_root, "train", downsample=downsample).to(device)
    H, W, focal = scene.H, scene.W, scene.focal
    print(f"Loaded {scene.images.shape[0]} images at {H}x{W}, focal {focal:.2f}")

    # Precompute rays for every training pixel: [N, H, W, 3].
    all_o, all_d = [], []
    for pose in scene.poses:
        o, d = get_rays(H, W, focal, pose)
        all_o.append(o)
        all_d.append(d)
    rays_o = torch.stack(all_o).reshape(-1, 3)   # [N*H*W, 3]
    rays_d = torch.stack(all_d).reshape(-1, 3)
    target_rgb = scene.images.reshape(-1, 3)      # [N*H*W, 3]
    n_rays_total = rays_o.shape[0]

    field = NeRFField().to(device)
    optimizer = torch.optim.Adam(field.parameters(), lr=lr)

    for it in range(iters + 1):
        idx = torch.randint(0, n_rays_total, (rays_per_batch,), device=device)
        out = render_rays(field, rays_o[idx], rays_d[idx], near, far, n_samples, perturb=True)
        loss = torch.nn.functional.mse_loss(out["rgb"], target_rgb[idx])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if it % log_every == 0:
            psnr = -10.0 * math.log10(loss.item())
            print(f"iter {it:6d} | loss {loss.item():.5f} | psnr {psnr:.2f} dB")
            img = render_image(field, scene.poses[0], H, W, focal, near, far, n_samples)
            _save_png(img, os.path.join(out_dir, f"render_{it:06d}.png"))

    render_orbit(field, out_dir, H, W, focal, near, far, n_samples, device)
    return field


def _save_png(img: torch.Tensor, path: str):
    arr = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except ImportError:
        np.save(path.replace(".png", ".npy"), arr)


def render_orbit(field, out_dir, H, W, focal, near, far, n_samples, device, n_frames=40, radius=4.0):
    """Render a full 360-degree orbit and save it as spin.gif (if imageio is available)."""
    os.makedirs(os.path.join(out_dir, "spin"), exist_ok=True)
    frames = []
    for k, theta in enumerate(np.linspace(-180, 180, n_frames, endpoint=False)):
        c2w = pose_spherical(theta, -30.0, radius).to(device)
        img = render_image(field, c2w, H, W, focal, near, far, n_samples)
        arr = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        frames.append(arr)
        _save_png(img, os.path.join(out_dir, "spin", f"frame_{k:03d}.png"))

    try:
        import imageio.v2 as imageio
        imageio.mimsave(os.path.join(out_dir, "spin.gif"), frames, fps=12)
        print(f"wrote {os.path.join(out_dir, 'spin.gif')}")
    except ImportError:
        print("imageio not installed; saved orbit frames only (pip install imageio for the GIF)")
