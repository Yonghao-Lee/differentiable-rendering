"""
Volume rendering of an implicit scene.

Instead of finding a hard surface (as in sphere tracing), each ray is sampled at
many depths; every sample contributes a colour weighted by how much light
reaches it and how opaque it is. This is the same alpha-compositing integral a
NeRF uses -- here the density/colour field is a fixed analytic scene rather than
a network.
"""

import math

import torch
import torch.nn as nn

from .camera import camera_param_to_rays


class FourShapes(nn.Module):
    """A density+colour field: two spheres and two cubes in the unit cube.

    Density is 100 inside any shape and 0 outside; colour is the shape's colour.
    """

    def forward(self, points_xyz):
        """points_xyz: [B, 3] -> (density [B, 1], color [B, 3])."""
        device = points_xyz.device
        batch_size = points_xyz.shape[0]
        color = torch.zeros(batch_size, 3, device=device)

        # 1. Blue sphere.
        sphere1_center = torch.tensor([0.5, 0.5, 0.5], device=device)
        sphere1_dist = torch.norm(points_xyz - sphere1_center, dim=1, keepdim=True) - 0.2
        sphere1_density = (sphere1_dist <= 0).float()
        sphere1_color = torch.tensor([0.1, 0.4, 0.8], device=device)

        # 2. Red cube.
        cube1_min = torch.tensor([0.3, 0.3, 0.3], device=device)
        cube1_max = torch.tensor([0.4, 0.4, 0.7], device=device)
        inside_cube1 = torch.all((points_xyz >= cube1_min) & (points_xyz <= cube1_max), dim=1, keepdim=True).float()
        cube1_color = torch.tensor([0.9, 0.2, 0.2], device=device)

        # 3. Green sphere.
        sphere2_center = torch.tensor([0.2, 0.7, 0.3], device=device)
        sphere2_dist = torch.norm(points_xyz - sphere2_center, dim=1, keepdim=True) - 0.2
        sphere2_density = (sphere2_dist <= 0).float()
        sphere2_color = torch.tensor([0.2, 0.7, 0.3], device=device)

        # 4. Yellow cube.
        cube2_min = torch.tensor([0.6, 0.1, 0.1], device=device)
        cube2_max = torch.tensor([0.8, 0.3, 0.3], device=device)
        inside_cube2 = torch.all((points_xyz >= cube2_min) & (points_xyz <= cube2_max), dim=1, keepdim=True).float()
        cube2_color = torch.tensor([0.9, 0.8, 0.2], device=device)

        density = torch.maximum(
            torch.maximum(sphere1_density, inside_cube1),
            torch.maximum(sphere2_density, inside_cube2),
        ) * 100.0

        # Paint colours; earlier shapes win on overlap.
        color_mask = torch.zeros(batch_size, 1, device=device, dtype=torch.bool)
        for mask, obj_color in [
            (sphere1_density > 0, sphere1_color),
            (inside_cube1 > 0, cube1_color),
            (sphere2_density > 0, sphere2_color),
            (inside_cube2 > 0, cube2_color),
        ]:
            update_mask = mask & ~color_mask
            if update_mask.any():
                color[update_mask.squeeze(-1)] = obj_color
                color_mask = color_mask | update_mask

        return density, color


def sample_points_on_rays(ray_origins, ray_directions, num_samples=64, t_near=0.0, t_far=3.0):
    """Uniformly sample depths along each ray.

    Returns points [H, W, num_samples, 3] and the shared depths ts [num_samples].
    """
    device = ray_origins.device
    ts = torch.linspace(t_near, t_far, num_samples, device=device)

    origins = ray_origins.unsqueeze(2)          # [H, W, 1, 3]
    directions = ray_directions.unsqueeze(2)    # [H, W, 1, 3]
    ts_b = ts.view(1, 1, num_samples, 1)        # [1, 1, N, 1]
    points = origins + ts_b * directions        # [H, W, N, 3]
    return points, ts


def volume_rendering(densities, colors, deltas):
    """Alpha-composite samples along each ray into a pixel colour.

    Args:
        densities: [H, W, N, 1]
        colors:    [H, W, N, 3]
        deltas:    [N] spacing between adjacent samples.

    Returns:
        image: [H, W, 3]
    """
    device = densities.device
    H, W, N, _ = densities.shape

    accumulated_color = torch.zeros(H, W, 3, device=device)
    transmittance = torch.ones(H, W, 1, device=device)

    for i in range(N):
        sigma_i = densities[:, :, i, :]
        color_i = colors[:, :, i, :]
        delta_i = deltas[i]

        alpha_i = 1.0 - torch.exp(-sigma_i * delta_i)   # [H, W, 1]
        weight_i = transmittance * alpha_i               # T_i * alpha_i
        accumulated_color = accumulated_color + weight_i * color_i
        transmittance = transmittance * (1.0 - alpha_i)

    return accumulated_color


def render_implicit(model, c2w, intrinsics, H=128, W=128, num_samples=64, t_near=0.0, t_far=3.0):
    """Render a density/colour field with volume rendering."""
    ray_origins, ray_directions = camera_param_to_rays(c2w, intrinsics, H, W)
    points, _ = sample_points_on_rays(ray_origins, ray_directions, num_samples, t_near, t_far)

    H_, W_, N, _ = points.shape
    densities_flat, colors_flat = model(points.reshape(-1, 3))
    densities = densities_flat.view(H_, W_, N, 1)
    colors = colors_flat.view(H_, W_, N, 3)

    delta = (t_far - t_near) / num_samples
    deltas = delta * torch.ones(N, device=points.device)
    return volume_rendering(densities, colors, deltas)


def demo(save_path="volume_rendering.png", num_samples=256):
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FourShapes().to(device)
    intrinsics = torch.tensor([75.0, 75.0, 64.0, 64.0], device=device)

    c2w_1 = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0],
         [0.0, 1.0, 0.0, 0.0],
         [0.0, 0.0, -1.0, 2.0],
         [0.0, 0.0, 0.0, 1.0]],
        device=device,
    )
    theta = math.radians(30)
    c2w_2 = torch.tensor(
        [[math.cos(theta), 0.0, math.sin(theta), 0.0],
         [0.0, 1.0, 0.0, 0.0],
         [-math.sin(theta), 0.0, math.cos(theta), -1.5],
         [0.0, 0.0, 0.0, 1.0]],
        device=device,
    )

    img_1 = render_implicit(model, c2w_1, intrinsics, num_samples=num_samples).detach().cpu().numpy()
    img_2 = render_implicit(model, c2w_2, intrinsics, num_samples=num_samples).detach().cpu().numpy()

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1); plt.imshow(img_1); plt.title(f"View 1 ({num_samples} samples)"); plt.axis("off")
    plt.subplot(1, 2, 2); plt.imshow(img_2); plt.title(f"View 2 ({num_samples} samples)"); plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"saved {save_path}")


if __name__ == "__main__":
    demo()
