import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor


class PositionalEncoding(nn.Module):
    """Fourier positional encoding (Mildenhall et al., 2020, Eq. 4).

    Each input channel is encoded with `num_octaves` sine/cosine pairs whose
    frequencies start at 2*pi and double each octave, letting a coordinate MLP
    represent high-frequency detail it otherwise could not.
    """

    def __init__(self, num_octaves: int):
        super().__init__()
        self.num_octaves = num_octaves

    def forward(
        self,
        samples: Float[Tensor, "*batch dim"],
    ) -> Float[Tensor, "*batch embedded_dim"]:
        # Frequency bands: lowest is 2*pi, each subsequent one doubles.
        freq_bands = 2.0 * torch.pi * (2.0 ** torch.arange(
            self.num_octaves, device=samples.device, dtype=samples.dtype
        ))

        # Allocate the encoded output, whose last dim is d_out(input_dim).
        embedded_dim = list(samples.size())
        embedded_dim[-1] = self.d_out(samples.size()[-1])
        embedded_samples = torch.empty(embedded_dim, device=samples.device, dtype=samples.dtype)

        # Interleave sin and cos per frequency. Within each group of
        # 2 * num_octaves channels, the first num_octaves hold sines and the
        # next num_octaves hold the matching cosines.
        for i, freq in enumerate(freq_bands):
            embedded_samples[..., i:: 2 * self.num_octaves] = torch.sin(samples * freq)
            embedded_samples[..., i + self.num_octaves:: 2 * self.num_octaves] = torch.cos(samples * freq)

        return embedded_samples

    def d_out(self, dimensionality: int) -> int:
        return dimensionality * 2 * self.num_octaves
