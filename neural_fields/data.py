"""
Data utilities for fitting a neural field to a single image.

A neural field is trained as a regression problem: the input is a pixel
coordinate in [-1, 1]^2 and the target is that pixel's value. `CoordinateImage`
turns any image into this (coords, values) form, and `psnr` / `plot_field`
provide the metric and visualization used during training.
"""

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def set_seed(seed: int = 0) -> None:
    """Seed Python, NumPy and torch for reproducible runs."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def coordinate_grid(height: int, width: int, dim: int = 2) -> torch.Tensor:
    """Flattened grid of (x, y) coordinates spanning [-1, 1] on each axis.

    Returns a tensor of shape [height * width, dim], row-major, matching the
    layout of a flattened image.
    """
    axes = [torch.linspace(-1.0, 1.0, steps=s) for s in (height, width)[:dim]]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    return grid.reshape(-1, dim)


def _default_image(height: int, width: int) -> torch.Tensor:
    """A grayscale test image in [-1, 1], shape [height * width, 1].

    Uses skimage's `astronaut` photograph if available (a standard high-frequency
    test image), and otherwise falls back to a synthetic radial chirp so the
    module has no hard dependency on skimage.
    """
    try:
        from skimage.color import rgb2gray
        from skimage.data import astronaut
        from skimage.transform import resize

        img = rgb2gray(astronaut())
        img = resize(img, (height, width), anti_aliasing=True)
    except Exception:
        ys, xs = np.meshgrid(
            np.linspace(-1.0, 1.0, height),
            np.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        r = np.sqrt(xs**2 + ys**2)
        img = 0.5 + 0.5 * np.cos(40.0 * r**2)

    img = torch.from_numpy(np.asarray(img, dtype=np.float32))
    img = img * 2.0 - 1.0  # [0, 1] -> [-1, 1]
    return img.reshape(-1, 1)


class CoordinateImage(Dataset):
    """A single image presented as one (coords, values) training example.

    The whole image is one item, so a "batch" is the full-resolution coordinate
    grid -- neural-field fitting is full-batch gradient descent on one image.
    """

    def __init__(self, height: int = 256, width: int | None = None, image: torch.Tensor | None = None):
        super().__init__()
        self.height = height
        self.width = width if width is not None else height
        if image is None:
            self.values = _default_image(self.height, self.width)
        else:
            self.values = image.reshape(-1, image.shape[-1] if image.ndim > 1 else 1)
        self.coords = coordinate_grid(self.height, self.width, dim=2)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if index != 0:
            raise IndexError("CoordinateImage holds a single image")
        return self.coords, self.values

    def as_image(self, flat: torch.Tensor) -> torch.Tensor:
        """Reshape a flat [H*W, C] tensor back to an [H, W] or [H, W, C] image."""
        flat = flat.detach().cpu()
        channels = flat.shape[-1]
        if channels == 1:
            return flat.view(self.height, self.width)
        return flat.view(self.height, self.width, channels)


def psnr(prediction: torch.Tensor, target: torch.Tensor, value_range: float = 2.0) -> torch.Tensor:
    """Peak signal-to-noise ratio in dB. `value_range` is the peak-to-peak span."""
    mse = torch.nn.functional.mse_loss(prediction, target)
    return 10.0 * torch.log10(value_range**2 / mse)


def plot_field(dataset: CoordinateImage, prediction, img_grad, img_laplacian, save_path: str | None = None):
    """Show the target, the field's reconstruction, and its gradient/Laplacian."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(ncols=4, figsize=(18, 6))
    axs[0].imshow(dataset.as_image(dataset.values), cmap="gray")
    axs[0].set_title("Target")
    axs[1].imshow(dataset.as_image(prediction), cmap="gray")
    axs[1].set_title("Reconstruction")
    axs[2].imshow(dataset.as_image(img_grad.norm(dim=-1, keepdim=True)), cmap="turbo")
    axs[2].set_title("Gradient magnitude")
    axs[3].imshow(dataset.as_image(img_laplacian), cmap="turbo")
    axs[3].set_title("Laplacian")
    for ax in axs:
        ax.axis("off")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
