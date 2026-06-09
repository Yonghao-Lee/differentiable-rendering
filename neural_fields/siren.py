"""
A SIREN neural field (Sitzmann et al., 2020).

The network maps `in_features`-dimensional coordinates (e.g. 2D xy positions) to
`out_features`-dimensional values (e.g. RGB), using sine activations so that it
can represent high-frequency detail and have well-behaved derivatives.

Layout: one layer from `in_features` to `hidden_features`, then `hidden_layers`
layers of `hidden_features` to `hidden_features`, then a final layer to
`out_features` (linear or sine). A linear final layer always carries a bias.
"""

import torch
import torch.nn as nn
import jaxtyping
from typing import Tuple


class SineLayer(nn.Module):
    """Linear layer followed by sin(omega_0 * .), with SIREN initialization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        is_first_layer: bool,
        omega_0: float,
    ):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights(is_first_layer, in_features)

    @torch.no_grad()
    def init_weights(self, is_first_layer: bool, in_features: int):
        """Weight init from the SIREN paper.

        The first layer sees raw coordinates and uses Uniform(-1/n, 1/n); deeper
        layers see sine activations and use Uniform(+/- sqrt(6/n) / omega_0), which
        keeps the pre-activation distribution stable across depth.
        """
        if is_first_layer:
            bound = 1.0 / in_features
        else:
            bound = (6.0 / in_features) ** 0.5 / self.omega_0
        self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: int,
        hidden_layers: int,
        bias: bool = True,
        last_layer_linear: bool = False,
        first_omega_0: float = 20.0,
        hidden_omega_0: float = 20.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_features = hidden_features
        self.hidden_layers = hidden_layers
        self.bias = bias
        self.last_layer_linear = last_layer_linear
        self.first_omega_0 = first_omega_0
        self.hidden_omega_0 = hidden_omega_0

        self.net = self.initialize_net()

    def initialize_net(self):
        """Assemble the SIREN as a Sequential of sine layers (+ optional linear head)."""
        layers = []
        # First layer: in_features -> hidden_features, sees raw [-1, 1] coords.
        layers.append(
            SineLayer(
                in_features=self.in_features,
                out_features=self.hidden_features,
                bias=self.bias,
                is_first_layer=True,
                omega_0=self.first_omega_0,
            )
        )

        # Hidden layers: hidden_features -> hidden_features, see sine activations.
        for _ in range(self.hidden_layers):
            layers.append(
                SineLayer(
                    in_features=self.hidden_features,
                    out_features=self.hidden_features,
                    bias=self.bias,
                    is_first_layer=False,
                    omega_0=self.hidden_omega_0,
                )
            )

        if self.last_layer_linear:
            # A linear head always carries a bias; init it like a hidden sine layer.
            final = nn.Linear(self.hidden_features, self.out_features, bias=True)
            with torch.no_grad():
                bound = (6.0 / self.hidden_features) ** 0.5 / self.hidden_omega_0
                final.weight.uniform_(-bound, bound)
            layers.append(final)
        else:
            layers.append(
                SineLayer(
                    in_features=self.hidden_features,
                    out_features=self.out_features,
                    bias=self.bias,
                    is_first_layer=False,
                    omega_0=self.hidden_omega_0,
                )
            )

        return nn.Sequential(*layers)

    def forward(self, coords: jaxtyping.Float[torch.Tensor, "N D"]) -> Tuple[
        jaxtyping.Float[torch.Tensor, "N out_features"],
        jaxtyping.Float[torch.Tensor, "N D"],
    ]:
        """Forward pass that also returns gradient-enabled input coordinates.

        Coordinates follow the [-1, 1] convention from `data.py`. We clone the
        input and enable gradients on the copy so that downstream code can take
        derivatives of the output with respect to the coordinates.
        """
        coords = coords.clone().requires_grad_(True)
        outputs = self.net(coords)
        return outputs, coords
