from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(channels, max_groups)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class FourierScalarEmbedding(nn.Module):
    def __init__(self, output_dim: int, max_frequency: float = 32.0) -> None:
        super().__init__()
        if output_dim % 2:
            raise ValueError("output_dim must be even")
        half_dim = output_dim // 2
        frequencies = torch.exp(torch.linspace(0.0, torch.log(torch.tensor(max_frequency)), half_dim))
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        angle = value.float().reshape(-1, 1) * self.frequencies.reshape(1, -1)
        return torch.cat((torch.sin(angle), torch.cos(angle)), dim=-1)


class CoreConditionEncoder(nn.Module):
    """MVP condition encoder: age, prediction interval, sex and diagnosis."""

    def __init__(self, output_dim: int = 128, num_sex: int = 2, num_diagnoses: int = 6) -> None:
        super().__init__()
        self.age = FourierScalarEmbedding(32)
        self.delta = FourierScalarEmbedding(32)
        self.sex = nn.Embedding(num_sex, 16)
        self.diagnosis = nn.Embedding(num_diagnoses, 16)
        self.projection = nn.Sequential(
            nn.Linear(96, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )
        self.output_dim = output_dim

    def forward(
        self,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        features = torch.cat(
            (
                self.age(baseline_age / 100.0),
                self.delta(delta_years / 10.0),
                self.sex(sex.long()),
                self.diagnosis(baseline_diagnosis.long()),
            ),
            dim=-1,
        )
        return self.projection(features)


class FiLMResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, condition_dim: int) -> None:
        super().__init__()
        self.norm1 = _group_norm(in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = _group_norm(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.condition = nn.Linear(condition_dim, out_channels * 2)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)

    def forward(self, image: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(image)))
        scale, shift = self.condition(condition).chunk(2, dim=-1)
        hidden = self.norm2(hidden)
        hidden = hidden * (1.0 + scale[..., None, None, None]) + shift[..., None, None, None]
        hidden = self.conv2(F.silu(hidden))
        return self.skip(image) + hidden


class FiLMResidualStage3D(nn.Module):
    """A stack of conditional residual blocks at one spatial resolution."""

    def __init__(self, channels: int, condition_dim: int, blocks: int) -> None:
        super().__init__()
        if blocks <= 0:
            raise ValueError("blocks must be positive")
        self.blocks = nn.ModuleList(
            [FiLMResidualBlock3D(channels, channels, condition_dim) for _ in range(blocks)]
        )

    def forward(self, image: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            image = block(image, condition)
        return image


class ConditionalUNet3D(nn.Module):
    """Compact 3D U-Net that preserves input geometry and accepts odd shapes."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        condition_dim: int,
        base_channels: int = 24,
        channel_mults: Sequence[int] = (1, 2, 4),
        blocks_per_level: int = 1,
    ) -> None:
        super().__init__()
        if blocks_per_level <= 0:
            raise ValueError("blocks_per_level must be positive")
        self.blocks_per_level = blocks_per_level
        channels = [base_channels * multiplier for multiplier in channel_mults]
        self.input = nn.Conv3d(in_channels, channels[0], kernel_size=3, padding=1)
        if blocks_per_level == 1:
            # Preserve the exact v1 module/state-dict layout for locked checkpoints.
            self.encoder = nn.ModuleList(
                [FiLMResidualBlock3D(ch, ch, condition_dim) for ch in channels]
            )
            self.middle = FiLMResidualBlock3D(channels[-1], channels[-1], condition_dim)
        else:
            self.encoder = nn.ModuleList(
                [FiLMResidualStage3D(ch, condition_dim, blocks_per_level) for ch in channels]
            )
            self.middle = FiLMResidualStage3D(channels[-1], condition_dim, blocks_per_level)
        self.downsample = nn.ModuleList(
            [nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=2, padding=1) for in_ch, out_ch in zip(channels[:-1], channels[1:])]
        )
        self.merge = nn.ModuleList()
        self.decoder = nn.ModuleList()
        current = channels[-1]
        for skip_channels in reversed(channels[:-1]):
            self.merge.append(nn.Conv3d(current + skip_channels, skip_channels, kernel_size=1))
            if blocks_per_level == 1:
                self.decoder.append(
                    FiLMResidualBlock3D(skip_channels, skip_channels, condition_dim)
                )
            else:
                self.decoder.append(
                    FiLMResidualStage3D(skip_channels, condition_dim, blocks_per_level)
                )
            current = skip_channels
        self.output = nn.Sequential(_group_norm(channels[0]), nn.SiLU(), nn.Conv3d(channels[0], out_channels, 3, padding=1))

    def forward(self, image: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        hidden = self.input(image)
        skips = []
        for level, block in enumerate(self.encoder):
            hidden = block(hidden, condition)
            skips.append(hidden)
            if level < len(self.downsample):
                hidden = self.downsample[level](hidden)
        hidden = self.middle(hidden, condition)
        for merge, block, skip in zip(self.merge, self.decoder, reversed(skips[:-1])):
            hidden = F.interpolate(hidden, size=skip.shape[-3:], mode="trilinear", align_corners=False)
            hidden = merge(torch.cat((hidden, skip), dim=1))
            hidden = block(hidden, condition)
        return self.output(hidden)


class NonlinearTimeBasis(nn.Module):
    """Fixed smooth time functions that are all exactly zero at zero years."""

    output_dim = 4

    def __init__(self, scale_years: float = 5.0) -> None:
        super().__init__()
        if scale_years <= 0:
            raise ValueError("scale_years must be positive")
        self.scale_years = float(scale_years)

    def forward(self, delta_years: torch.Tensor) -> torch.Tensor:
        scaled = delta_years.float().clamp_min(0.0) / self.scale_years
        return torch.stack(
            (
                scaled,
                scaled.square(),
                -torch.expm1(-scaled),
                torch.log1p(scaled),
            ),
            dim=-1,
        )


class BoundedSaturatingTimeBasis(nn.Module):
    """Smooth bounded bases for stable interpolation and long-horizon extrapolation."""

    output_dim = 4

    def __init__(self, scale_years: float = 5.0) -> None:
        super().__init__()
        if scale_years <= 0:
            raise ValueError("scale_years must be positive")
        self.scale_years = float(scale_years)
        self.register_buffer(
            "time_constants", torch.tensor((0.25, 0.5, 1.0, 2.0)), persistent=False
        )

    def forward(self, delta_years: torch.Tensor) -> torch.Tensor:
        scaled = delta_years.float().clamp_min(0.0).reshape(-1, 1) / self.scale_years
        constants = self.time_constants.to(device=scaled.device, dtype=scaled.dtype).reshape(1, -1)
        return -torch.expm1(-scaled / constants)


class MRIConditionEncoder3D(nn.Module):
    """Encode aligned 1 mm MRI directly onto the PET latent grid.

    The first convolution performs the complete 4x spatial reduction.  This
    avoids retaining large full-resolution feature maps while still allowing
    the MRI conditioning branch to be trained jointly with the longitudinal
    flow.  It is intentionally independent of the frozen PET autoencoder.
    """

    downsample_factor = 4

    def __init__(self, latent_channels: int = 16, base_channels: int = 24) -> None:
        super().__init__()
        self.input = nn.Conv3d(1, base_channels, kernel_size=7, stride=4, padding=3)
        self.blocks = nn.Sequential(
            FiLMFreeResidualBlock3D(base_channels, base_channels),
            FiLMFreeResidualBlock3D(base_channels, base_channels),
        )
        self.output = nn.Sequential(
            _group_norm(base_channels),
            nn.SiLU(),
            nn.Conv3d(base_channels, latent_channels, kernel_size=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(image)))


class FiLMFreeResidualBlock3D(nn.Module):
    """Small residual block used by the standalone MRI encoder."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _group_norm(in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            _group_norm(out_channels),
            nn.SiLU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.skip(image) + self.block(image)


class DeterministicPETResidualBaseline(nn.Module):
    """Predict future PET as baseline PET plus a conditional image residual."""

    def __init__(self, condition_dim: int = 128, base_channels: int = 24) -> None:
        super().__init__()
        self.condition_encoder = CoreConditionEncoder(condition_dim)
        self.network = ConditionalUNet3D(2, 1, condition_dim, base_channels=base_channels)

    def forward(
        self,
        baseline_pet: torch.Tensor,
        baseline_mri: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.condition_encoder(baseline_age, delta_years, sex, baseline_diagnosis)
        residual = self.network(torch.cat((baseline_pet, baseline_mri), dim=1), condition)
        return baseline_pet + residual


class BraakCompositeHead(nn.Module):
    """Predict mean and log variance for one or more fixed PET ROI changes."""

    def __init__(self, condition_dim: int, latent_channels: int, num_regions: int = 3) -> None:
        super().__init__()
        if num_regions <= 0:
            raise ValueError("num_regions must be positive")
        self.network = nn.Sequential(
            nn.Linear(condition_dim + latent_channels * 2, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, num_regions * 2),
        )

    def forward(
        self, condition: torch.Tensor, baseline_pet_latent: torch.Tensor, baseline_mri_latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pet_summary = baseline_pet_latent.mean(dim=(-3, -2, -1))
        mri_summary = baseline_mri_latent.mean(dim=(-3, -2, -1))
        mean, log_variance = self.network(torch.cat((condition, pet_summary, mri_summary), dim=-1)).chunk(2, dim=-1)
        return mean, log_variance.clamp(-8.0, 5.0)


@dataclass
class FlowMatchingOutput:
    loss: torch.Tensor
    velocity: torch.Tensor
    target_velocity: torch.Tensor
    flow_time: torch.Tensor
    noised_residual: torch.Tensor
    braak_delta_mean: torch.Tensor
    braak_delta_log_variance: torch.Tensor


class LatentResidualRectifiedFlow(nn.Module):
    """Rectified flow from Gaussian noise to longitudinal PET latent residual."""

    def __init__(
        self,
        latent_channels: int,
        condition_dim: int = 128,
        base_channels: int = 24,
        channel_mults: Sequence[int] = (1, 2, 4),
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.condition_encoder = CoreConditionEncoder(condition_dim)
        self.flow_time_encoder = FourierScalarEmbedding(32)
        self.flow_time_projection = nn.Sequential(nn.Linear(32, condition_dim), nn.SiLU(), nn.Linear(condition_dim, condition_dim))
        self.velocity = ConditionalUNet3D(
            in_channels=latent_channels * 3,
            out_channels=latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
        )
        self.braak_head = BraakCompositeHead(condition_dim, latent_channels)

    def predict_braak_delta(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clinical = self.condition_encoder(baseline_age, delta_years, sex, baseline_diagnosis)
        return self.braak_head(clinical, baseline_pet_latent, baseline_mri_latent)

    def _condition(
        self,
        flow_time: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        clinical = self.condition_encoder(baseline_age, delta_years, sex, baseline_diagnosis)
        return clinical + self.flow_time_projection(self.flow_time_encoder(flow_time))

    def predict_velocity(
        self,
        noised_residual: torch.Tensor,
        flow_time: torch.Tensor,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        condition = self._condition(flow_time, baseline_age, delta_years, sex, baseline_diagnosis)
        inputs = torch.cat((noised_residual, baseline_pet_latent, baseline_mri_latent), dim=1)
        return self.velocity(inputs, condition)

    def flow_matching_loss(
        self,
        baseline_pet_latent: torch.Tensor,
        followup_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        flow_time: Optional[torch.Tensor] = None,
        residual_mean: Optional[torch.Tensor] = None,
        residual_std: Optional[torch.Tensor] = None,
    ) -> FlowMatchingOutput:
        if not (baseline_pet_latent.shape == followup_pet_latent.shape == baseline_mri_latent.shape):
            raise ValueError("PET and MRI latents must have identical B,C,D,H,W geometry")
        batch_size = baseline_pet_latent.shape[0]
        noise = torch.randn_like(baseline_pet_latent) if noise is None else noise
        flow_time = torch.rand(batch_size, device=baseline_pet_latent.device) if flow_time is None else flow_time
        residual = followup_pet_latent - baseline_pet_latent
        if (residual_mean is None) != (residual_std is None):
            raise ValueError("residual_mean and residual_std must be provided together")
        if residual_mean is not None and residual_std is not None:
            if not torch.all(residual_std > 0):
                raise ValueError("residual_std must be positive")
            residual = (residual - residual_mean) / residual_std
        interpolation = flow_time[:, None, None, None, None]
        noised_residual = (1.0 - interpolation) * noise + interpolation * residual
        target_velocity = residual - noise
        velocity = self.predict_velocity(
            noised_residual,
            flow_time,
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
        )
        braak_mean, braak_log_variance = self.predict_braak_delta(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
        )
        return FlowMatchingOutput(
            loss=F.mse_loss(velocity, target_velocity),
            velocity=velocity,
            target_velocity=target_velocity,
            flow_time=flow_time,
            noised_residual=noised_residual,
            braak_delta_mean=braak_mean,
            braak_delta_log_variance=braak_log_variance,
        )

    @torch.no_grad()
    def sample_residual(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        steps: int = 8,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if steps <= 0:
            raise ValueError("steps must be positive")
        residual = torch.randn_like(baseline_pet_latent) if noise is None else noise.clone()
        batch_size = residual.shape[0]
        step_size = 1.0 / steps
        for step in range(steps):
            flow_time = torch.full((batch_size,), step / steps, device=residual.device, dtype=residual.dtype)
            residual = residual + step_size * self.predict_velocity(
                residual,
                flow_time,
                baseline_pet_latent,
                baseline_mri_latent,
                baseline_age,
                delta_years,
                sex,
                baseline_diagnosis,
            )
        return residual


@dataclass
class HybridFlowMatchingOutput:
    deterministic_normalized_residual: torch.Tensor
    target_normalized_residual: torch.Tensor
    innovation: torch.Tensor
    velocity: torch.Tensor
    target_velocity: torch.Tensor
    flow_time: torch.Tensor
    noised_innovation: torch.Tensor
    braak_delta_mean: torch.Tensor
    braak_delta_log_variance: torch.Tensor


class HybridLatentResidualFlow(nn.Module):
    """Deterministic longitudinal mean plus a rectified-flow innovation.

    Residual statistics are defined in the already standardized PET latent
    space.  The deterministic branch predicts the conditional mean trajectory,
    while the flow only models the remaining innovation.  Its final
    convolution is zero-initialized, so the deterministic image starts at the
    no-change baseline and remains exactly no-change when ``delta_years=0``.
    """

    def __init__(
        self,
        latent_channels: int,
        condition_dim: int = 128,
        base_channels: int = 24,
        channel_mults: Sequence[int] = (1, 2, 4),
        num_regions: int = 3,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.num_regions = int(num_regions)
        self.deterministic_condition_encoder = CoreConditionEncoder(condition_dim)
        self.flow_condition_encoder = CoreConditionEncoder(condition_dim)
        self.flow_time_encoder = FourierScalarEmbedding(32)
        self.flow_time_projection = nn.Sequential(
            nn.Linear(32, condition_dim), nn.SiLU(), nn.Linear(condition_dim, condition_dim)
        )
        self.deterministic_rate = ConditionalUNet3D(
            in_channels=latent_channels * 2,
            out_channels=latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
        )
        deterministic_output = self.deterministic_rate.output[-1]
        if not isinstance(deterministic_output, nn.Conv3d):
            raise TypeError("Unexpected deterministic output layer")
        nn.init.zeros_(deterministic_output.weight)
        nn.init.zeros_(deterministic_output.bias)
        self.velocity = ConditionalUNet3D(
            in_channels=latent_channels * 4,
            out_channels=latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
        )
        self.braak_head = BraakCompositeHead(condition_dim, latent_channels, self.num_regions)

    @staticmethod
    def _validate_residual_statistics(
        residual_mean: torch.Tensor, residual_std: torch.Tensor, latent_channels: int
    ) -> None:
        if residual_mean.shape[1] != latent_channels or residual_std.shape[1] != latent_channels:
            raise ValueError("Residual statistics do not match latent channels")
        if not torch.isfinite(residual_mean).all() or not torch.isfinite(residual_std).all():
            raise ValueError("Residual statistics must be finite")
        if not torch.all(residual_std > 0):
            raise ValueError("Residual standard deviations must be positive")

    def predict_deterministic_normalized_residual(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        residual_mean: torch.Tensor,
        residual_std: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_residual_statistics(residual_mean, residual_std, self.latent_channels)
        condition = self.deterministic_condition_encoder(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        rate = self.deterministic_rate(
            torch.cat((baseline_pet_latent, baseline_mri_latent), dim=1), condition
        )
        no_change = -residual_mean / residual_std
        interval = delta_years.float().clamp_min(0.0)[:, None, None, None, None]
        return no_change + interval * rate

    def predict_braak_delta(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        condition = self.deterministic_condition_encoder(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        return self.braak_head(condition, baseline_pet_latent, baseline_mri_latent)

    def _flow_condition(
        self,
        flow_time: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        clinical = self.flow_condition_encoder(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        return clinical + self.flow_time_projection(self.flow_time_encoder(flow_time))

    def predict_velocity(
        self,
        noised_innovation: torch.Tensor,
        flow_time: torch.Tensor,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        deterministic_normalized_residual: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        condition = self._flow_condition(
            flow_time, baseline_age, delta_years, sex, baseline_diagnosis
        )
        inputs = torch.cat(
            (
                noised_innovation,
                baseline_pet_latent,
                baseline_mri_latent,
                deterministic_normalized_residual,
            ),
            dim=1,
        )
        return self.velocity(inputs, condition)

    def flow_matching_loss(
        self,
        baseline_pet_latent: torch.Tensor,
        followup_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        residual_mean: torch.Tensor,
        residual_std: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        flow_time: Optional[torch.Tensor] = None,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> HybridFlowMatchingOutput:
        if not (baseline_pet_latent.shape == followup_pet_latent.shape == baseline_mri_latent.shape):
            raise ValueError("PET and MRI latents must have identical B,C,D,H,W geometry")
        deterministic = self.predict_deterministic_normalized_residual(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
            residual_mean,
            residual_std,
            baseline_braak_suvr,
        )
        target = (followup_pet_latent - baseline_pet_latent - residual_mean) / residual_std
        innovation = target - deterministic.detach()
        batch_size = baseline_pet_latent.shape[0]
        noise = torch.randn_like(baseline_pet_latent) if noise is None else noise
        flow_time = torch.rand(batch_size, device=baseline_pet_latent.device) if flow_time is None else flow_time
        interpolation = flow_time[:, None, None, None, None]
        noised = (1.0 - interpolation) * noise + interpolation * innovation
        target_velocity = innovation - noise
        velocity = self.predict_velocity(
            noised,
            flow_time,
            baseline_pet_latent,
            baseline_mri_latent.detach(),
            deterministic.detach(),
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
        )
        braak_mean, braak_log_variance = self.predict_braak_delta(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
        )
        return HybridFlowMatchingOutput(
            deterministic_normalized_residual=deterministic,
            target_normalized_residual=target,
            innovation=innovation,
            velocity=velocity,
            target_velocity=target_velocity,
            flow_time=flow_time,
            noised_innovation=noised,
            braak_delta_mean=braak_mean,
            braak_delta_log_variance=braak_log_variance,
        )

    @torch.no_grad()
    def sample_innovation(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        deterministic_normalized_residual: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        steps: int = 8,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if steps <= 0:
            raise ValueError("steps must be positive")
        innovation = torch.randn_like(baseline_pet_latent) if noise is None else noise.clone()
        batch_size = innovation.shape[0]
        step_size = 1.0 / steps
        for step in range(steps):
            flow_time = torch.full(
                (batch_size,), step / steps, device=innovation.device, dtype=innovation.dtype
            )
            innovation = innovation + step_size * self.predict_velocity(
                innovation,
                flow_time,
                baseline_pet_latent,
                baseline_mri_latent,
                deterministic_normalized_residual,
                baseline_age,
                delta_years,
                sex,
                baseline_diagnosis,
            )
        return innovation


class ProgressionScaledHybridLatentResidualFlow(HybridLatentResidualFlow):
    """Core Hybrid v1 with a lightweight progression-aware scale/bias head.

    The v1 deterministic branch predicts a normalized latent residual around a
    no-change anchor. This subclass keeps that branch intact and applies a
    small channel-wise correction to the predicted latent change:

        change_final = change_v1 * scale + bias

    The final head is zero-initialized, making ``scale=1`` and ``bias=0`` at
    initialization. Therefore the model starts exactly equivalent to the
    locked v1 backbone and can only learn bounded corrections during training.
    The bias is multiplied by the requested prediction interval, preserving
    exact no-change behavior at ``delta_years=0``.
    """

    def __init__(
        self,
        latent_channels: int,
        condition_dim: int = 128,
        base_channels: int = 24,
        channel_mults: Sequence[int] = (1, 2, 4),
        max_scale_delta: float = 0.5,
        max_normalized_bias_per_year: float = 0.25,
        num_regions: int = 3,
    ) -> None:
        if max_scale_delta < 0:
            raise ValueError("max_scale_delta must be non-negative")
        if max_normalized_bias_per_year < 0:
            raise ValueError("max_normalized_bias_per_year must be non-negative")
        super().__init__(
            latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
            num_regions=num_regions,
        )
        self.max_scale_delta = float(max_scale_delta)
        self.max_normalized_bias_per_year = float(max_normalized_bias_per_year)
        braak_feature_dim = 32
        self.braak_scale_encoder = nn.Sequential(
            nn.Linear(self.num_regions, braak_feature_dim),
            nn.SiLU(),
            nn.Linear(braak_feature_dim, braak_feature_dim),
        )
        self.scale_bias_head = nn.Sequential(
            nn.Linear(condition_dim + latent_channels * 2 + braak_feature_dim, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, latent_channels * 2),
        )
        output = self.scale_bias_head[-1]
        if not isinstance(output, nn.Linear):
            raise TypeError("Unexpected progression scale/bias output layer")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def _progression_scale_bias(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if baseline_braak_suvr is None:
            raise ValueError("Progression-scaled Core Hybrid requires baseline Braak SUVR values")
        if baseline_braak_suvr.shape != (baseline_pet_latent.shape[0], self.num_regions):
            raise ValueError(f"baseline ROI SUVR must have shape [B, {self.num_regions}]")
        condition = self.deterministic_condition_encoder(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        pet_summary = baseline_pet_latent.mean(dim=(-3, -2, -1))
        mri_summary = baseline_mri_latent.mean(dim=(-3, -2, -1))
        normalized_braak = torch.nan_to_num(
            baseline_braak_suvr.float(), nan=0.0, posinf=5.0, neginf=0.0
        ).clamp(0.0, 5.0) / 5.0
        braak_features = self.braak_scale_encoder(normalized_braak)
        raw_scale, raw_bias = self.scale_bias_head(
            torch.cat((condition, pet_summary, mri_summary, braak_features), dim=-1)
        ).chunk(2, dim=-1)
        scale = 1.0 + self.max_scale_delta * torch.tanh(raw_scale)
        interval = delta_years.float().clamp_min(0.0).reshape(-1, 1)
        bias = interval * self.max_normalized_bias_per_year * torch.tanh(raw_bias)
        return scale[..., None, None, None], bias[..., None, None, None]

    def predict_deterministic_normalized_residual(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        residual_mean: torch.Tensor,
        residual_std: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_q = super().predict_deterministic_normalized_residual(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
            residual_mean,
            residual_std,
            baseline_braak_suvr,
        )
        no_change = -residual_mean / residual_std
        scale, bias = self._progression_scale_bias(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
            baseline_braak_suvr,
        )
        return no_change + (base_q - no_change) * scale + bias


class GatedTrajectoryCorrectionHybridLatentResidualFlow(ProgressionScaledHybridLatentResidualFlow):
    """Progression-scaled Core Hybrid with a bounded trajectory correction head.

    The correction head is intentionally small and global-feature based.  It
    learns when to adjust the already strong deterministic trajectory instead
    of replacing the spatial backbone:

        q_final = q_progression_scaled + gate * channelwise_correction

    The correction output is zero-initialized, so warm-starting from a locked
    progression-scaled checkpoint begins exactly at the source model.
    """

    def __init__(
        self,
        latent_channels: int,
        condition_dim: int = 128,
        base_channels: int = 24,
        channel_mults: Sequence[int] = (1, 2, 4),
        max_scale_delta: float = 0.5,
        max_normalized_bias_per_year: float = 0.25,
        max_correction_gate: float = 0.35,
        max_correction_scale_delta: float = 0.25,
        max_correction_normalized_bias_per_year: float = 0.12,
        num_regions: int = 3,
    ) -> None:
        if max_correction_gate < 0:
            raise ValueError("max_correction_gate must be non-negative")
        if max_correction_scale_delta < 0:
            raise ValueError("max_correction_scale_delta must be non-negative")
        if max_correction_normalized_bias_per_year < 0:
            raise ValueError("max_correction_normalized_bias_per_year must be non-negative")
        super().__init__(
            latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
            max_scale_delta=max_scale_delta,
            max_normalized_bias_per_year=max_normalized_bias_per_year,
            num_regions=num_regions,
        )
        self.max_correction_gate = float(max_correction_gate)
        self.max_correction_scale_delta = float(max_correction_scale_delta)
        self.max_correction_normalized_bias_per_year = float(
            max_correction_normalized_bias_per_year
        )
        trajectory_feature_dim = 32
        self.trajectory_feature_encoder = nn.Sequential(
            nn.Linear(self.num_regions * 3, trajectory_feature_dim),
            nn.SiLU(),
            nn.Linear(trajectory_feature_dim, trajectory_feature_dim),
        )
        self.trajectory_correction_head = nn.Sequential(
            nn.Linear(condition_dim + latent_channels * 2 + trajectory_feature_dim, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, latent_channels * 2 + 1),
        )
        output = self.trajectory_correction_head[-1]
        if not isinstance(output, nn.Linear):
            raise TypeError("Unexpected trajectory correction output layer")
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        with torch.no_grad():
            output.bias[-1].fill_(-2.0)

    def trajectory_correction_components(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor],
        predicted_braak_delta_suvr: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if baseline_braak_suvr is None:
            raise ValueError("Gated trajectory correction requires baseline Braak SUVR values")
        if baseline_braak_suvr.shape != (baseline_pet_latent.shape[0], self.num_regions):
            raise ValueError(f"baseline ROI SUVR must have shape [B, {self.num_regions}]")
        if predicted_braak_delta_suvr is None:
            predicted_braak_delta_suvr, _ = self.predict_braak_delta(
                baseline_pet_latent,
                baseline_mri_latent,
                baseline_age,
                delta_years,
                sex,
                baseline_diagnosis,
            )
        if predicted_braak_delta_suvr.shape != (baseline_pet_latent.shape[0], self.num_regions):
            raise ValueError(f"predicted ROI delta must have shape [B, {self.num_regions}]")
        condition = self.deterministic_condition_encoder(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        pet_summary = baseline_pet_latent.mean(dim=(-3, -2, -1))
        mri_summary = baseline_mri_latent.mean(dim=(-3, -2, -1))
        normalized_braak = torch.nan_to_num(
            baseline_braak_suvr.float(), nan=0.0, posinf=5.0, neginf=0.0
        ).clamp(0.0, 5.0) / 5.0
        interval = delta_years.float().clamp_min(0.5).reshape(-1, 1)
        predicted_rate = predicted_braak_delta_suvr.float() / interval
        trajectory_features = self.trajectory_feature_encoder(
            torch.cat(
                (
                    normalized_braak,
                    predicted_braak_delta_suvr.float().clamp(-5.0, 5.0) / 5.0,
                    predicted_rate.clamp(-1.0, 1.0),
                ),
                dim=-1,
            )
        )
        raw_scale, raw_bias, raw_gate = self.trajectory_correction_head(
            torch.cat((condition, pet_summary, mri_summary, trajectory_features), dim=-1)
        ).split((self.latent_channels, self.latent_channels, 1), dim=-1)
        gate = self.max_correction_gate * torch.sigmoid(raw_gate)
        scale_delta = self.max_correction_scale_delta * torch.tanh(raw_scale)
        bias = (
            delta_years.float().clamp_min(0.0).reshape(-1, 1)
            * self.max_correction_normalized_bias_per_year
            * torch.tanh(raw_bias)
        )
        return gate.reshape(-1, 1, 1, 1, 1), scale_delta[..., None, None, None], bias[..., None, None, None]

    def predict_deterministic_normalized_residual(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        residual_mean: torch.Tensor,
        residual_std: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_q = super().predict_deterministic_normalized_residual(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
            residual_mean,
            residual_std,
            baseline_braak_suvr,
        )
        no_change = -residual_mean / residual_std
        gate, scale_delta, bias = self.trajectory_correction_components(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
            baseline_braak_suvr,
        )
        return base_q + gate * ((base_q - no_change) * scale_delta + bias)


class BoundedHybridLatentResidualFlow(HybridLatentResidualFlow):
    """Core Hybrid v2.2: v1 backbone with a bounded continuous-time residual."""

    def __init__(
        self,
        latent_channels: int,
        condition_dim: int = 128,
        base_channels: int = 24,
        channel_mults: Sequence[int] = (1, 2, 4),
        blocks_per_level: int = 1,
        time_scale_years: float = 5.0,
    ) -> None:
        super().__init__(
            latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
        )
        del self.deterministic_rate
        self.time_basis = BoundedSaturatingTimeBasis(time_scale_years)
        self.trajectory_network = ConditionalUNet3D(
            in_channels=latent_channels * 2,
            out_channels=latent_channels * self.time_basis.output_dim,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
            blocks_per_level=blocks_per_level,
        )
        trajectory_output = self.trajectory_network.output[-1]
        if not isinstance(trajectory_output, nn.Conv3d):
            raise TypeError("Unexpected trajectory output layer")
        nn.init.zeros_(trajectory_output.weight)
        nn.init.zeros_(trajectory_output.bias)

    def _baseline_condition(
        self,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        return self.deterministic_condition_encoder(
            baseline_age, torch.zeros_like(delta_years), sex, baseline_diagnosis
        )

    def predict_deterministic_normalized_residual(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        residual_mean: torch.Tensor,
        residual_std: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_residual_statistics(residual_mean, residual_std, self.latent_channels)
        condition = self._baseline_condition(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        coefficients = self.trajectory_network(
            torch.cat((baseline_pet_latent, baseline_mri_latent), dim=1), condition
        )
        batch_size = coefficients.shape[0]
        spatial_shape = coefficients.shape[-3:]
        coefficients = coefficients.reshape(
            batch_size,
            self.time_basis.output_dim,
            self.latent_channels,
            *spatial_shape,
        )
        basis = self.time_basis(delta_years).to(coefficients.dtype)
        normalized_change = torch.einsum("bk,bkcdhw->bcdhw", basis, coefficients)
        no_change = -residual_mean / residual_std
        return no_change + normalized_change


@dataclass
class TrajectoryMixtureOutput:
    normalized_change: torch.Tensor
    gate_logits: torch.Tensor
    gate_probabilities: torch.Tensor
    time_basis: torch.Tensor


class NonlinearMoEHybridLatentResidualFlow(HybridLatentResidualFlow):
    """Core Hybrid v2 with nonlinear time bases and baseline-gated trajectory experts.

    The three experts share one moderately deeper 3D U-Net trunk.  The trunk
    predicts one spatial coefficient field per expert and time basis.  A gate
    using baseline-only information mixes the stable, typical and rapid
    trajectories.  Every time basis is zero at ``delta_years=0``, preserving
    the exact no-change anchor.
    """

    expert_names = ("stable", "typical", "rapid")

    def __init__(
        self,
        latent_channels: int,
        condition_dim: int = 128,
        base_channels: int = 32,
        channel_mults: Sequence[int] = (1, 2, 4),
        blocks_per_level: int = 2,
        num_experts: int = 3,
        time_scale_years: float = 5.0,
        gate_temperature: float = 1.0,
        flow_blocks_per_level: Optional[int] = None,
    ) -> None:
        if num_experts != len(self.expert_names):
            raise ValueError("Core Hybrid v2 requires exactly three trajectory experts")
        if gate_temperature <= 0:
            raise ValueError("gate_temperature must be positive")
        super().__init__(
            latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
        )
        # Replace the v1 linear-rate branch and shallow flow network. Deleting
        # them first ensures there are no unused trainable parameters.
        del self.deterministic_rate
        self.num_experts = num_experts
        self.gate_temperature = float(gate_temperature)
        self.time_basis = NonlinearTimeBasis(time_scale_years)
        trajectory_channels = latent_channels * num_experts * self.time_basis.output_dim
        self.trajectory_network = ConditionalUNet3D(
            in_channels=latent_channels * 2,
            out_channels=trajectory_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
            blocks_per_level=blocks_per_level,
        )
        trajectory_output = self.trajectory_network.output[-1]
        if not isinstance(trajectory_output, nn.Conv3d):
            raise TypeError("Unexpected trajectory output layer")
        nn.init.zeros_(trajectory_output.weight)
        nn.init.zeros_(trajectory_output.bias)
        self.trajectory_gate = nn.Sequential(
            nn.Linear(condition_dim + latent_channels * 2, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, num_experts),
        )
        gate_output = self.trajectory_gate[-1]
        if not isinstance(gate_output, nn.Linear):
            raise TypeError("Unexpected trajectory gate output layer")
        nn.init.zeros_(gate_output.weight)
        nn.init.zeros_(gate_output.bias)
        self.velocity = ConditionalUNet3D(
            in_channels=latent_channels * 4,
            out_channels=latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
            blocks_per_level=(
                blocks_per_level if flow_blocks_per_level is None else flow_blocks_per_level
            ),
        )

    def _baseline_condition(
        self,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
    ) -> torch.Tensor:
        # Expert identity and spatial coefficients must depend only on baseline
        # information. Requested time enters exclusively through the smooth
        # basis below, preventing horizon-dependent expert switching.
        return self.deterministic_condition_encoder(
            baseline_age, torch.zeros_like(delta_years), sex, baseline_diagnosis
        )

    def trajectory_gate_logits(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        condition = self._baseline_condition(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        pet_summary = baseline_pet_latent.mean(dim=(-3, -2, -1))
        mri_summary = baseline_mri_latent.mean(dim=(-3, -2, -1))
        return self.trajectory_gate(torch.cat((condition, pet_summary, mri_summary), dim=-1))

    def predict_trajectory_mixture(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> TrajectoryMixtureOutput:
        condition = self._baseline_condition(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        inputs = torch.cat((baseline_pet_latent, baseline_mri_latent), dim=1)
        coefficients = self.trajectory_network(inputs, condition)
        batch_size = coefficients.shape[0]
        spatial_shape = coefficients.shape[-3:]
        coefficients = coefficients.reshape(
            batch_size,
            self.num_experts,
            self.time_basis.output_dim,
            self.latent_channels,
            *spatial_shape,
        )
        gate_logits = self.trajectory_gate_logits(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
            baseline_braak_suvr,
        )
        probabilities = torch.softmax(gate_logits / self.gate_temperature, dim=-1)
        basis = self.time_basis(delta_years).to(coefficients.dtype)
        normalized_change = torch.einsum(
            "be,bekcdhw,bk->bcdhw", probabilities, coefficients, basis
        )
        return TrajectoryMixtureOutput(
            normalized_change=normalized_change,
            gate_logits=gate_logits,
            gate_probabilities=probabilities,
            time_basis=basis,
        )

    def predict_deterministic_normalized_residual(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        residual_mean: torch.Tensor,
        residual_std: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_residual_statistics(residual_mean, residual_std, self.latent_channels)
        mixture = self.predict_trajectory_mixture(
            baseline_pet_latent,
            baseline_mri_latent,
            baseline_age,
            delta_years,
            sex,
            baseline_diagnosis,
            baseline_braak_suvr,
        )
        no_change = -residual_mean / residual_std
        return no_change + mixture.normalized_change


class BoundedMoEHybridLatentResidualFlow(NonlinearMoEHybridLatentResidualFlow):
    """Core Hybrid v2.1: bounded time extrapolation and Braak-aware routing."""

    def __init__(
        self,
        latent_channels: int,
        condition_dim: int = 128,
        base_channels: int = 28,
        channel_mults: Sequence[int] = (1, 2, 4),
        blocks_per_level: int = 2,
        flow_blocks_per_level: int = 1,
        num_experts: int = 3,
        time_scale_years: float = 5.0,
        gate_temperature: float = 1.0,
        gate_dropout: float = 0.1,
    ) -> None:
        if not 0.0 <= gate_dropout < 1.0:
            raise ValueError("gate_dropout must be in [0, 1)")
        super().__init__(
            latent_channels,
            condition_dim=condition_dim,
            base_channels=base_channels,
            channel_mults=channel_mults,
            blocks_per_level=blocks_per_level,
            flow_blocks_per_level=flow_blocks_per_level,
            num_experts=num_experts,
            time_scale_years=time_scale_years,
            gate_temperature=gate_temperature,
        )
        # The output dimension remains four, so the already-created shared
        # trajectory trunk remains valid while all extrapolation bases become
        # bounded in [0, 1].
        self.time_basis = BoundedSaturatingTimeBasis(time_scale_years)
        braak_feature_dim = 32
        self.braak_gate_encoder = nn.Sequential(
            nn.Linear(3, braak_feature_dim),
            nn.SiLU(),
            nn.Linear(braak_feature_dim, braak_feature_dim),
        )
        self.trajectory_gate = nn.Sequential(
            nn.Linear(
                condition_dim + latent_channels * 2 + braak_feature_dim, condition_dim
            ),
            nn.SiLU(),
            nn.Dropout(gate_dropout),
            nn.Linear(condition_dim, num_experts),
        )
        gate_output = self.trajectory_gate[-1]
        if not isinstance(gate_output, nn.Linear):
            raise TypeError("Unexpected trajectory gate output layer")
        nn.init.zeros_(gate_output.weight)
        nn.init.zeros_(gate_output.bias)

    def trajectory_gate_logits(
        self,
        baseline_pet_latent: torch.Tensor,
        baseline_mri_latent: torch.Tensor,
        baseline_age: torch.Tensor,
        delta_years: torch.Tensor,
        sex: torch.Tensor,
        baseline_diagnosis: torch.Tensor,
        baseline_braak_suvr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if baseline_braak_suvr is None:
            raise ValueError("Core Hybrid v2.1 requires baseline Braak SUVR values")
        if baseline_braak_suvr.shape != (baseline_pet_latent.shape[0], 3):
            raise ValueError("baseline_braak_suvr must have shape [B, 3]")
        condition = self._baseline_condition(
            baseline_age, delta_years, sex, baseline_diagnosis
        )
        pet_summary = baseline_pet_latent.mean(dim=(-3, -2, -1))
        mri_summary = baseline_mri_latent.mean(dim=(-3, -2, -1))
        normalized_braak = torch.nan_to_num(
            baseline_braak_suvr.float(), nan=0.0, posinf=5.0, neginf=0.0
        ).clamp(0.0, 5.0) / 5.0
        braak_features = self.braak_gate_encoder(normalized_braak)
        return self.trajectory_gate(
            torch.cat((condition, pet_summary, mri_summary, braak_features), dim=-1)
        )
