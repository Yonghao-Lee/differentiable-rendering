"""
A plain MLP neural field, used as a baseline against the SIREN.

The network maps `in_features`-dimensional coordinates to `out_features`-dimensional
values with a configurable activation. Layout: a linear + activation block from
`in_features` to `hidden_features`, then `hidden_layers - 1` linear + activation
blocks at `hidden_features`, then a final linear layer to `out_features`. All
layers carry a bias iff `bias` is True; the last layer is always linear.
"""

import torch
import torch.nn as nn
from typing import Tuple
import jaxtyping


class MLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int,
        hidden_layers: int,
        bias: bool = True,
        activation: str = "ReLU",  # any activation in torch.nn, e.g. ReLU/Tanh/GELU
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.out_features = out_features
        self.bias = bias
        self.activation = activation

        self.net = self.initialize_net()

    def initialize_net(self):
        """Assemble the MLP as a Sequential, resolving the activation by name."""
        activation_cls = getattr(nn, self.activation)
        layers = []

        # First block: in_features -> hidden_features, then activation.
        layers.append(nn.Linear(self.in_features, self.hidden_features, bias=self.bias))
        layers.append(activation_cls())

        # Hidden blocks: hidden_features -> hidden_features, then activation.
        for _ in range(self.hidden_layers - 1):
            layers.append(nn.Linear(self.hidden_features, self.hidden_features, bias=self.bias))
            layers.append(activation_cls())

        # Final layer is linear: hidden_features -> out_features.
        layers.append(nn.Linear(self.hidden_features, self.out_features, bias=self.bias))

        return nn.Sequential(*layers)

    def forward(self, coords: jaxtyping.Float[torch.Tensor, "N D"]) -> Tuple[
        jaxtyping.Float[torch.Tensor, "N out_features"],
        jaxtyping.Float[torch.Tensor, "N D"],
    ]:
        """Forward pass that also returns gradient-enabled input coordinates.

        Coordinates follow the [-1, 1] convention from `data.py`. The input is
        cloned with gradients enabled so the output can be differentiated with
        respect to the coordinates.
        """
        coords = coords.clone().requires_grad_(True)
        outputs = self.net(coords)
        return outputs, coords
