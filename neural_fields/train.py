"""
Training loop shared by the MLP and SIREN neural fields.
"""

from typing import Any, Dict

import torch

from .data import CoordinateImage, plot_field, psnr
from .mlp import MLP
from .operators import gradient, laplace
from .siren import SIREN


def train(
    model: str,                  # "MLP" or "SIREN"
    dataset: CoordinateImage,    # coordinates and pixel values for one image
    lr: float,
    total_steps: int,
    steps_til_summary: int,
    device: torch.device,
    plot: bool = True,
    save_dir: str | None = None,
    **kwargs: Dict[str, Any],    # model-specific arguments
):
    """Full-batch training over a single image.

    Builds the requested model (MLP or SIREN) from `**kwargs` and an Adam
    optimizer, then takes `total_steps` gradient steps against an MSE
    reconstruction loss. Every `steps_til_summary` steps it logs MSE/PSNR and
    (optionally) plots the reconstruction together with its gradient and
    Laplacian. Returns the loss and PSNR histories.
    """
    if model == "MLP":
        net = MLP(**kwargs)
    elif model == "SIREN":
        net = SIREN(**kwargs)
    else:
        raise ValueError(f"Model {model!r} not recognized.")
    net = net.to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    coords, pixels = dataset[0]
    coords = coords.to(device)
    pixels = pixels.to(device)

    loss_history = []
    psnr_history = []

    for step in range(total_steps):
        # Forward returns (prediction, gradient-enabled input coords).
        output, coords_grad = net(coords)

        loss = torch.nn.functional.mse_loss(output, pixels)
        current_psnr = psnr(output, pixels)

        loss_history.append(loss.item())
        psnr_history.append(current_psnr.item())

        # NOTE: do this BEFORE loss.backward(), which frees the autograd graph
        # that gradient()/laplace() need to differentiate `output` w.r.t.
        # `coords_grad`.
        if step % steps_til_summary == 0:
            print(f"Step {step:5d} | MSE {loss.item():.6f} | PSNR {current_psnr.item():.2f} dB")
            if plot:
                img_grad = gradient(output, coords_grad)
                img_laplacian = laplace(output, coords_grad)
                save_path = None if save_dir is None else f"{save_dir}/{model.lower()}_step_{step:05d}.png"
                plot_field(dataset, output, img_grad, img_laplacian, save_path=save_path)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return loss_history, psnr_history
