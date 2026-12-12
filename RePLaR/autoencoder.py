from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(channels, max_groups)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _group_norm(in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            _group_norm(out_channels),
            nn.SiLU(),
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.skip(image) + self.block(image)


@dataclass
class AutoencoderOutput:
    reconstruction: torch.Tensor
    mean: torch.Tensor
    log_variance: torch.Tensor
    latent: torch.Tensor


class PETAutoencoderKL3D(nn.Module):
    """PET-only 3D variational autoencoder with 4x spatial downsampling.

    Interpolation uses explicit target shapes, so odd full-volume geometry is
    reconstructed exactly instead of being forced to a fixed cube.
    """

    downsample_factor = 4

    def __init__(self, latent_channels: int = 16, base_channels: int = 32) -> None:
        super().__init__()
        channels = (base_channels, base_channels * 2, base_channels * 4)
        self.encoder_input = nn.Conv3d(1, channels[0], 3, padding=1)
        self.encoder_block1 = ResidualBlock3D(channels[0], channels[0])
        self.encoder_down1 = nn.Conv3d(channels[0], channels[1], 3, stride=2, padding=1)
        self.encoder_block2 = ResidualBlock3D(channels[1], channels[1])
        self.encoder_down2 = nn.Conv3d(channels[1], channels[2], 3, stride=2, padding=1)
        self.encoder_middle = nn.Sequential(
            ResidualBlock3D(channels[2], channels[2]),
            ResidualBlock3D(channels[2], channels[2]),
        )
        self.to_mean = nn.Conv3d(channels[2], latent_channels, 1)
        self.to_log_variance = nn.Conv3d(channels[2], latent_channels, 1)

        self.decoder_input = nn.Conv3d(latent_channels, channels[2], 3, padding=1)
        self.decoder_middle = nn.Sequential(
            ResidualBlock3D(channels[2], channels[2]),
            ResidualBlock3D(channels[2], channels[2]),
        )
        self.decoder_up1 = ResidualBlock3D(channels[2], channels[1])
        self.decoder_up2 = ResidualBlock3D(channels[1], channels[0])
        self.decoder_output = nn.Sequential(
            _group_norm(channels[0]),
            nn.SiLU(),
            nn.Conv3d(channels[0], 1, 3, padding=1),
        )

    def encode_distribution(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder_block1(self.encoder_input(image))
        hidden = self.encoder_block2(self.encoder_down1(hidden))
        hidden = self.encoder_middle(self.encoder_down2(hidden))
        mean = self.to_mean(hidden)
        log_variance = self.to_log_variance(hidden).clamp(-20.0, 10.0)
        return mean, log_variance

    @staticmethod
    def reparameterize(mean: torch.Tensor, log_variance: torch.Tensor) -> torch.Tensor:
        return mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)

    def encode(self, image: torch.Tensor, sample: bool = False) -> torch.Tensor:
        mean, log_variance = self.encode_distribution(image)
        return self.reparameterize(mean, log_variance) if sample else mean

    def decode(self, latent: torch.Tensor, output_shape: Sequence[int]) -> torch.Tensor:
        output_shape = tuple(int(value) for value in output_shape)
        if len(output_shape) != 3:
            raise ValueError("output_shape must contain D,H,W")
        half_shape = tuple((value + 1) // 2 for value in output_shape)
        hidden = self.decoder_middle(self.decoder_input(latent))
        hidden = F.interpolate(hidden, size=half_shape, mode="trilinear", align_corners=False)
        hidden = self.decoder_up1(hidden)
        hidden = F.interpolate(hidden, size=output_shape, mode="trilinear", align_corners=False)
        hidden = self.decoder_up2(hidden)
        return torch.sigmoid(self.decoder_output(hidden))

    def forward(self, image: torch.Tensor, sample: bool = True) -> AutoencoderOutput:
        mean, log_variance = self.encode_distribution(image)
        latent = self.reparameterize(mean, log_variance) if sample else mean
        reconstruction = self.decode(latent, image.shape[-3:])
        return AutoencoderOutput(reconstruction, mean, log_variance, latent)


def kl_divergence(mean: torch.Tensor, log_variance: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.mean(torch.exp(log_variance) + mean.square() - 1.0 - log_variance)
