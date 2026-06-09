"""
The NeRF field: a coordinate MLP that maps a 3D point to a colour and a density.

A position is Fourier-encoded (see `positional_encoding.py`) and passed through
an MLP with a skip connection that re-injects the encoding partway through --
the same trunk shape used in the original NeRF. The head emits an RGB colour
(sigmoid, in [0, 1]) and a non-negative density (softplus).

This implementation is position-only (no view-dependent effects), which keeps
the model small enough to train on a single scene quickly.
"""

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from .positional_encoding import PositionalEncoding


class NeRFField(nn.Module):
    def __init__(
        self,
        num_octaves: int = 10,
        hidden_features: int = 256,
        hidden_layers: int = 4,
        skip_layer: int = 2,
    ):
        super().__init__()
        self.encoding = PositionalEncoding(num_octaves)
        d_in = self.encoding.d_out(3)
        self.skip_layer = skip_layer

        layers = []
        in_dim = d_in
        for i in range(hidden_layers):
            # Re-inject the encoded position at the skip layer.
            if i == skip_layer:
                in_dim = hidden_features + d_in
            layers.append(nn.Linear(in_dim, hidden_features))
            in_dim = hidden_features
        self.layers = nn.ModuleList(layers)

        self.density_head = nn.Linear(hidden_features, 1)
        self.color_head = nn.Linear(hidden_features, 3)
        self.activation = nn.ReLU()

    def forward(
        self,
        points: Float[Tensor, "*batch 3"],
    ) -> tuple[Float[Tensor, "*batch 1"], Float[Tensor, "*batch 3"]]:
        """Return (density, color) for each input point."""
        encoded = self.encoding(points)

        x = encoded
        for i, layer in enumerate(self.layers):
            if i == self.skip_layer:
                x = torch.cat([x, encoded], dim=-1)
            x = self.activation(layer(x))

        # Softplus keeps density non-negative and differentiable everywhere.
        density = torch.nn.functional.softplus(self.density_head(x))
        color = torch.sigmoid(self.color_head(x))
        return density, color
