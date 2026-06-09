"""
Sphere tracing: rendering an implicit surface defined by a signed distance
function. Each ray is marched forward by the current SDF value until it lands on
a surface (SDF ~ 0), then the surface colour is read out.
"""

import math

import torch
import torch.nn as nn

from .camera import camera_param_to_rays


class TwoSpheres(nn.Module):
    """A toy SDF scene: two coloured spheres inside the unit cube.

    - Sphere 1: centre (0.5, 0.5, 0.5), radius 0.2, blue.
    - Sphere 2: centre (0.2, 0.7, 0.3), radius 0.2, green.
    """

    def forward(self, points_xyz):
        """points_xyz: [B, 3] -> (sdf [B, 1], color [B, 3])."""
        device = points_xyz.device

        sphere1_center = torch.tensor([0.5, 0.5, 0.5], device=device)
        sphere1_radius = 0.2
        sphere1_dist = torch.norm(points_xyz - sphere1_center, dim=1, keepdim=True) - sphere1_radius
        sphere1_color = torch.tensor([0.1, 0.4, 0.8], device=device)

        sphere2_center = torch.tensor([0.2, 0.7, 0.3], device=device)
        sphere2_radius = 0.2
        sphere2_dist = torch.norm(points_xyz - sphere2_center, dim=1, keepdim=True) - sphere2_radius
        sphere2_color = torch.tensor([0.2, 0.7, 0.3], device=device)

        sdf = torch.minimum(sphere1_dist, sphere2_dist)
        color = torch.where(sphere1_dist <= sphere2_dist, sphere1_color, sphere2_color)
        return sdf, color


def sphere_tracing(
    ray_origins,
    ray_directions,
    model,
    t_near=0.0,
    t_far=3.0,
    max_iter=256,
    epsilon=1e-4,
):
    """March each ray by its SDF value until it hits a surface.

    Returns an [H, W, 3] image; pixels whose rays never hit stay black.
    """
    device = ray_origins.device
    H, W, _ = ray_origins.shape

    origins = ray_origins.reshape(-1, 3)
    directions = ray_directions.reshape(-1, 3)
    B = origins.shape[0]

    t = torch.full((B, 1), float(t_near), device=device)
    hit = torch.zeros(B, dtype=torch.bool, device=device)
    image_flat = torch.zeros(B, 3, device=device)

    for _ in range(max_iter):
        points = origins + t * directions
        sdf, color = model(points)
        sdf = sdf.squeeze(-1)

        # Rays that reach the surface this iteration.
        newly_hit = (sdf < epsilon) & ~hit & (t.squeeze(-1) < t_far)
        image_flat[newly_hit] = color[newly_hit]
        hit = hit | newly_hit

        # Advance only rays that are still marching (conservative half-step).
        step = 0.5 * sdf.unsqueeze(-1)
        still_marching = (~hit).unsqueeze(-1)
        t = t + step * still_marching

        if hit.all() or (t > t_far).all():
            break

    return image_flat.reshape(H, W, 3)


def render_sdf(model, c2w, intrinsics, H=128, W=128, max_iter=256):
    """Generate rays for a view and sphere-trace the SDF scene."""
    ray_origins, ray_directions = camera_param_to_rays(c2w, intrinsics, H, W)
    return sphere_tracing(ray_origins, ray_directions, model, max_iter=max_iter)


def demo(save_path="sphere_tracing.png"):
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwoSpheres().to(device)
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

    img_1 = render_sdf(model, c2w_1, intrinsics).detach().cpu().numpy()
    img_2 = render_sdf(model, c2w_2, intrinsics).detach().cpu().numpy()

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1); plt.imshow(img_1); plt.title("View 1"); plt.axis("off")
    plt.subplot(1, 2, 2); plt.imshow(img_2); plt.title("View 2"); plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"saved {save_path}")


if __name__ == "__main__":
    demo()
