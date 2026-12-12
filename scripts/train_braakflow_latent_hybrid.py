#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_braakflow_latent_flow import (
    SubjectBalancedSampler,
    braak_losses,
    count_parameters,
    encode_pet,
    learning_rate_for_epoch,
    load_braak_masks,
    load_latent_statistics,
    load_mask,
    load_residual_statistics,
    masked_flow_loss,
    parse_folds,
    region_means,
    set_seed,
    sha256,
)
from tautrajdiff.autoencoder import PETAutoencoderKL3D
from tautrajdiff.braakflow import (
    BoundedHybridLatentResidualFlow,
    BoundedMoEHybridLatentResidualFlow,
    HybridLatentResidualFlow,
    MRIConditionEncoder3D,
    GatedTrajectoryCorrectionHybridLatentResidualFlow,
    NonlinearMoEHybridLatentResidualFlow,
    ProgressionScaledHybridLatentResidualFlow,
)
from tautrajdiff.data import ADNIStrictLongitudinalDataset
from tautrajdiff.metrics import masked_longitudinal_metrics_numpy


def parse_args() -> argparse.Namespace:
    manifest_root = PROJECT_ROOT / "prepared_data/ADNI_593/manifests/cv5_strict_pass_v1"
    parser = argparse.ArgumentParser(
        description="Train a no-change-anchored deterministic latent mean plus stochastic innovation flow."
    )
    parser.add_argument("--train-pairs", type=Path, default=manifest_root / "pairs_adjacent.csv")
    parser.add_argument("--test-pairs", type=Path, default=manifest_root / "pairs_all_forward.csv")
    parser.add_argument(
        "--autoencoder-checkpoint", type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/final.pt",
    )
    parser.add_argument(
        "--latent-stats", type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/latent_stats_fold0.json",
    )
    parser.add_argument(
        "--residual-stats", type=Path,
        default=PROJECT_ROOT
        / "outputs/braakflow/adni_latent_flow_fold0_train4_test1/latent_residual_audit_train_adjacent.json",
    )
    parser.add_argument(
        "--brain-mask", type=Path,
        default=PROJECT_ROOT
        / "prepared_data/ADNI_593/preprocessed_full_1mm_v1/qc_internal_holes/derived_filled_template_brain_mask.nii.gz",
    )
    parser.add_argument(
        "--braak-mask-dir", type=Path,
        default=PROJECT_ROOT / "resources/braak_av1451_mni152nlin6asym_res01",
    )
    parser.add_argument(
        "--region-names",
        default="braak12,braak34,braak56",
        help="Ordered ROI names matching baseline_<name>_mean_suvr columns.",
    )
    parser.add_argument(
        "--region-mask",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Explicit fixed MNI ROI mask. Repeat once per --region-names entry.",
    )
    parser.add_argument(
        "--baseline-summary", type=Path,
        default=PROJECT_ROOT / "outputs/baselines/adni_cv5_baseline_copy/summary.json",
    )
    parser.add_argument("--test-fold", type=int, default=0)
    parser.add_argument("--train-folds", type=parse_folds, default=(1, 2, 3, 4))
    parser.add_argument("--pet-clip-suvr", type=float, default=5.0)
    parser.add_argument("--latent-channels", type=int, default=16)
    parser.add_argument("--ae-base-channels", type=int, default=32)
    parser.add_argument("--mri-base-channels", type=int, default=24)
    parser.add_argument("--hybrid-base-channels", type=int, default=24)
    parser.add_argument(
        "--architecture-version",
        choices=(
            "core_hybrid_v1",
            "core_hybrid_v1_world_lite",
            "core_hybrid_v1_progression_scaled",
            "core_hybrid_v3_gated_correction",
            "core_hybrid_v2_nonlinear_moe",
            "core_hybrid_v2_1_bounded_moe",
            "core_hybrid_v2_2_bounded",
        ),
        default="core_hybrid_v1",
    )
    parser.add_argument("--hybrid-blocks-per-level", type=int, default=1)
    parser.add_argument("--flow-blocks-per-level", type=int, default=1)
    parser.add_argument("--num-trajectory-experts", type=int, default=3)
    parser.add_argument("--time-scale-years", type=float, default=5.0)
    parser.add_argument("--moe-gate-temperature", type=float, default=1.0)
    parser.add_argument("--moe-gate-dropout", type=float, default=0.1)
    parser.add_argument("--moe-gate-weight", type=float, default=0.1)
    parser.add_argument("--moe-stable-threshold-suvr-per-year", type=float, default=0.01)
    parser.add_argument("--moe-rapid-threshold-suvr-per-year", type=float, default=0.05)
    parser.add_argument("--ldl-weight", type=float, default=0.0)
    parser.add_argument("--ldl-start-epoch", type=int, default=-1)
    parser.add_argument("--ldl-time-fractions", default="0.3333333333333333,0.6666666666666666")
    parser.add_argument("--ldl-rapid-gain-suvr-per-year", type=float, default=0.08)
    parser.add_argument("--ldl-min-sample-weight", type=float, default=0.25)
    parser.add_argument("--progression-max-scale-delta", type=float, default=0.5)
    parser.add_argument("--progression-max-normalized-bias-per-year", type=float, default=0.25)
    parser.add_argument("--trajectory-correction-max-gate", type=float, default=0.35)
    parser.add_argument("--trajectory-correction-max-scale-delta", type=float, default=0.25)
    parser.add_argument("--trajectory-correction-max-normalized-bias-per-year", type=float, default=0.12)
    parser.add_argument("--trajectory-correction-regularization-weight", type=float, default=0.0)
    parser.add_argument("--trajectory-correction-stable-threshold-suvr-per-year", type=float, default=0.01)
    parser.add_argument("--trajectory-correction-gate-weight", type=float, default=0.05)
    parser.add_argument("--trajectory-correction-stable-weight", type=float, default=0.25)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0)
    parser.add_argument("--condition-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--deterministic-warmup-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--minimum-learning-rate", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--outside-mask-weight", type=float, default=0.05)
    parser.add_argument("--flow-weight", type=float, default=1.0)
    parser.add_argument("--deterministic-latent-weight", type=float, default=1.0)
    parser.add_argument("--image-weight", type=float, default=1.0)
    parser.add_argument("--braak-image-weight", type=float, default=0.5)
    parser.add_argument(
        "--image-loss-every", type=int, default=8,
        help="Decode one batch every N steps and importance-weight its image/Braak loss.",
    )
    parser.add_argument("--braak-head-weight", type=float, default=0.5)
    parser.add_argument("--uncertainty-weight", type=float, default=0.05)
    parser.add_argument("--braak-calibration-weight", type=float, default=0.0)
    parser.add_argument("--braak-calibration-direction-weight", type=float, default=0.5)
    parser.add_argument("--braak-calibration-magnitude-weight", type=float, default=0.5)
    parser.add_argument("--braak-calibration-stable-weight", type=float, default=0.25)
    parser.add_argument("--braak-calibration-min-abs-rate-suvr-per-year", type=float, default=0.02)
    parser.add_argument("--braak-calibration-direction-softness-suvr-per-year", type=float, default=0.02)
    parser.add_argument("--braak-calibration-rate-beta-suvr-per-year", type=float, default=0.03)
    parser.add_argument("--fast-gain-loss-alpha", type=float, default=0.0)
    parser.add_argument("--fast-gain-loss-threshold-suvr-per-year", type=float, default=0.05)
    parser.add_argument("--fast-gain-loss-softness-suvr-per-year", type=float, default=0.02)
    parser.add_argument("--fast-gain-loss-max-weight", type=float, default=2.5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--integration-steps", type=int, default=8)
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-test-batches", type=int, default=0)
    parser.add_argument("--skip-test-at-end", action="store_true")
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--warm-start-checkpoint", type=Path, default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "outputs/braakflow/adni_latent_hybrid_fold0_train4_test1",
    )
    return parser.parse_args()


def parse_float_list(value: str) -> tuple[float, ...]:
    output = tuple(float(token) for token in value.split(",") if token.strip())
    if not output:
        raise ValueError("Expected at least one float")
    return output


def parse_region_names(value: str) -> tuple[str, ...]:
    names = tuple(token.strip() for token in value.split(",") if token.strip())
    if not names or len(set(names)) != len(names):
        raise ValueError("region names must be non-empty and unique")
    return names


def load_region_masks(args: argparse.Namespace) -> dict[str, torch.Tensor]:
    if not args.region_mask:
        if args.region_names != ("braak12", "braak34", "braak56"):
            raise ValueError("Non-Braak ROI names require explicit --region-mask NAME=PATH entries")
        return load_braak_masks(args.braak_mask_dir)
    parsed: dict[str, torch.Tensor] = {}
    for specification in args.region_mask:
        if "=" not in specification:
            raise ValueError(f"Invalid --region-mask value: {specification!r}")
        name, raw_path = specification.split("=", 1)
        name = name.strip()
        path = Path(raw_path).expanduser().resolve()
        if name in parsed:
            raise ValueError(f"Duplicate region mask: {name}")
        if not path.is_file():
            raise FileNotFoundError(path)
        parsed[name] = load_mask(path)
    if tuple(parsed) != args.region_names:
        raise ValueError(
            f"Region mask order/names {tuple(parsed)} do not match --region-names {args.region_names}"
        )
    return parsed


def masked_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    outside_weight: float,
    beta: float = 0.1,
) -> torch.Tensor:
    error = F.smooth_l1_loss(prediction.float(), target.float(), beta=beta, reduction="none")
    expanded = mask.float().expand(error.shape[0], error.shape[1], -1, -1, -1)
    inside = (error * expanded).sum() / expanded.sum().clamp_min(1.0)
    outside = 1.0 - expanded
    outside_loss = (error * outside).sum() / outside.sum().clamp_min(1.0)
    return inside + outside_weight * outside_loss


def masked_image_l1_suvr(
    prediction: torch.Tensor, target: torch.Tensor, brain_mask: torch.Tensor, pet_clip_suvr: float
) -> torch.Tensor:
    error = (prediction.float() - target.float()).abs() * pet_clip_suvr
    mask = brain_mask.float().expand(error.shape[0], 1, -1, -1, -1)
    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def image_braak_change_loss(
    prediction: torch.Tensor,
    baseline: torch.Tensor,
    target_delta: torch.Tensor,
    masks: dict[str, torch.Tensor],
    pet_clip_suvr: float,
) -> torch.Tensor:
    prediction_suvr = prediction.float() * pet_clip_suvr
    baseline_suvr = baseline.float() * pet_clip_suvr
    predicted_delta = region_means(prediction_suvr, masks) - region_means(baseline_suvr, masks)
    return F.smooth_l1_loss(predicted_delta, target_delta.float().reshape(-1), beta=0.05)


def masked_temporal_second_difference_loss(
    z0: torch.Tensor,
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: torch.Tensor,
    mask: torch.Tensor,
    outside_weight: float,
    sample_weight: torch.Tensor,
) -> torch.Tensor:
    if not (z0.shape == z1.shape == z2.shape == z3.shape):
        raise ValueError("LDL states must have identical B,C,D,H,W geometry")
    error = (z0 - 2.0 * z1 + z2).abs() + (z1 - 2.0 * z2 + z3).abs()
    expanded = mask.float().expand(error.shape[0], error.shape[1], -1, -1, -1)
    weights = sample_weight.float().reshape(-1, 1, 1, 1, 1)
    inside = (error * expanded * weights).sum() / (expanded * weights).sum().clamp_min(1.0)
    outside = 1.0 - expanded
    outside_loss = (
        (error * outside * weights).sum() / (outside * weights).sum().clamp_min(1.0)
    )
    return inside + outside_weight * outside_loss


def ldl_sample_weight(
    target_braak_delta: torch.Tensor,
    delta_years: torch.Tensor,
    rapid_gain_suvr_per_year: float,
    min_weight: float,
) -> torch.Tensor:
    if rapid_gain_suvr_per_year <= 0:
        raise ValueError("ldl rapid gain threshold must be positive")
    if not 0.0 <= min_weight <= 1.0:
        raise ValueError("ldl min sample weight must be in [0, 1]")
    annualized_gain = (
        target_braak_delta.float().clamp_min(0.0).mean(dim=-1)
        / delta_years.float().clamp_min(0.5)
    )
    return (1.0 - annualized_gain / rapid_gain_suvr_per_year).clamp(min_weight, 1.0)


def fast_gain_sample_weight(
    target_braak_delta: torch.Tensor,
    delta_years: torch.Tensor,
    alpha: float,
    threshold_suvr_per_year: float,
    softness_suvr_per_year: float,
    max_weight: float,
) -> torch.Tensor:
    """Return smooth supervised weights for fast Braak gain training cases."""
    if alpha < 0:
        raise ValueError("fast gain loss alpha must be non-negative")
    if threshold_suvr_per_year < 0:
        raise ValueError("fast gain threshold must be non-negative")
    if softness_suvr_per_year <= 0:
        raise ValueError("fast gain softness must be positive")
    if max_weight < 1.0:
        raise ValueError("fast gain max weight must be at least 1")
    annualized_gain = (
        target_braak_delta.float().clamp_min(0.0).mean(dim=-1)
        / delta_years.float().clamp_min(0.5)
    )
    soft_indicator = torch.sigmoid(
        (annualized_gain - threshold_suvr_per_year) / softness_suvr_per_year
    )
    return (1.0 + alpha * soft_indicator).clamp(1.0, max_weight)


def signed_braak_calibration_losses(
    predicted_braak_delta: torch.Tensor,
    target_braak_delta: torch.Tensor,
    delta_years: torch.Tensor,
    sample_weight: torch.Tensor,
    min_abs_rate_suvr_per_year: float,
    direction_softness_suvr_per_year: float,
    rate_beta_suvr_per_year: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calibrate Braak change direction and annualized magnitude without upweighting stable noise."""
    if min_abs_rate_suvr_per_year < 0:
        raise ValueError("Braak calibration minimum absolute rate must be non-negative")
    if direction_softness_suvr_per_year <= 0:
        raise ValueError("Braak calibration direction softness must be positive")
    if rate_beta_suvr_per_year <= 0:
        raise ValueError("Braak calibration rate beta must be positive")
    denominator = delta_years.float().clamp_min(0.5).reshape(-1, 1)
    predicted_rate = predicted_braak_delta.float() / denominator
    target_rate = target_braak_delta.float() / denominator
    sample_weight = sample_weight.float().reshape(-1, 1)
    active = target_rate.abs() >= min_abs_rate_suvr_per_year
    stable = ~active

    def weighted_masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = sample_weight.expand_as(values) * mask.float()
        return (values * weights).sum() / weights.sum().clamp_min(1.0)

    target_sign = target_rate.sign()
    direction_values = F.softplus(
        -target_sign * predicted_rate / direction_softness_suvr_per_year
    ) * direction_softness_suvr_per_year
    magnitude_values = F.smooth_l1_loss(
        predicted_rate, target_rate, beta=rate_beta_suvr_per_year, reduction="none"
    )
    stable_values = F.smooth_l1_loss(
        predicted_rate, torch.zeros_like(predicted_rate),
        beta=rate_beta_suvr_per_year, reduction="none",
    )
    direction_loss = weighted_masked_mean(direction_values, active)
    magnitude_loss = weighted_masked_mean(magnitude_values, active)
    stable_loss = weighted_masked_mean(stable_values, stable)
    return direction_loss + magnitude_loss + stable_loss, direction_loss, magnitude_loss, stable_loss


def trajectory_correction_regularization_loss(
    gate: torch.Tensor,
    scale_delta: torch.Tensor,
    bias: torch.Tensor,
    target_braak_delta: torch.Tensor,
    delta_years: torch.Tensor,
    stable_threshold_suvr_per_year: float,
    gate_weight: float,
    stable_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if stable_threshold_suvr_per_year < 0:
        raise ValueError("trajectory correction stable threshold must be non-negative")
    if gate_weight < 0 or stable_weight < 0:
        raise ValueError("trajectory correction regularization weights must be non-negative")
    target_rate = (
        target_braak_delta.float().mean(dim=-1).abs()
        / delta_years.float().clamp_min(0.5)
    )
    stable = (target_rate < stable_threshold_suvr_per_year).float().reshape(-1, 1, 1, 1, 1)
    gate_loss = gate.float().mean()
    correction_size = scale_delta.float().abs().mean(dim=1, keepdim=True) + bias.float().abs().mean(
        dim=1, keepdim=True
    )
    stable_loss = (correction_size * gate.float() * stable).sum() / stable.sum().clamp_min(1.0)
    total = gate_weight * gate_loss + stable_weight * stable_loss
    return total, gate_loss, stable_loss


def set_gated_correction_trainability(
    mri_encoder: MRIConditionEncoder3D,
    hybrid: HybridLatentResidualFlow,
    correction_only: bool,
) -> int:
    for parameter in mri_encoder.parameters():
        parameter.requires_grad_(not correction_only)
    trainable = 0
    for name, parameter in hybrid.named_parameters():
        if correction_only:
            enabled = name.startswith("trajectory_feature_encoder.") or name.startswith(
                "trajectory_correction_head."
            )
        else:
            enabled = True
        parameter.requires_grad_(enabled)
        if enabled:
            trainable += parameter.numel()
    if not correction_only:
        trainable += sum(parameter.numel() for parameter in mri_encoder.parameters())
    return trainable


def trajectory_progression_targets(
    target_braak_delta: torch.Tensor,
    delta_years: torch.Tensor,
    stable_threshold: float,
    rapid_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create stable/typical/rapid auxiliary labels from observed annualized Braak gain."""
    if not 0 <= stable_threshold < rapid_threshold:
        raise ValueError("MoE thresholds must satisfy 0 <= stable < rapid")
    braak = target_braak_delta.float().reshape(delta_years.shape[0], -1)
    annualized_gain = braak.clamp_min(0.0).mean(dim=-1) / delta_years.float().clamp_min(0.5)
    targets = torch.ones_like(annualized_gain, dtype=torch.long)
    targets[annualized_gain <= stable_threshold] = 0
    targets[annualized_gain >= rapid_threshold] = 2
    return targets, annualized_gain


def run_train_epoch(
    autoencoder: PETAutoencoderKL3D,
    mri_encoder: MRIConditionEncoder3D,
    hybrid: HybridLatentResidualFlow,
    loader: DataLoader,
    sampler: SubjectBalancedSampler,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    residual_mean: torch.Tensor,
    residual_std: torch.Tensor,
    brain_mask: torch.Tensor,
    braak_masks: dict[str, torch.Tensor],
    moe_class_weights: torch.Tensor,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float | str]:
    mri_encoder.train()
    hybrid.train()
    sampler.set_epoch(epoch)
    optimizer.zero_grad(set_to_none=True)
    flow_enabled = epoch >= args.deterministic_warmup_epochs
    phase = "joint" if flow_enabled else "deterministic_warmup"
    names = (
        "loss", "det_latent", "image", "braak_image", "flow", "braak_head",
        "braak_calibration", "braak_calibration_direction",
        "braak_calibration_magnitude", "braak_calibration_stable",
        "trajectory_correction", "trajectory_correction_gate",
        "trajectory_correction_stable",
        "uncertainty_nll", "ldl", "ldl_sample_weight", "fast_gain_sample_weight",
        "moe_gate", "moe_gate_accuracy", "moe_p_stable",
        "moe_p_typical", "moe_p_rapid",
    )
    totals = {name: 0.0 for name in names}
    count = 0
    image_supervision_count = 0
    started = time.monotonic()
    amp_dtype = torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
    latent_mask = None

    for step, batch in enumerate(loader):
        if args.max_train_batches > 0 and step >= args.max_train_batches:
            break
        baseline_pet = batch["baseline_pet"].to(device, non_blocking=True)
        followup_pet = batch["followup_pet"].to(device, non_blocking=True)
        baseline_mri = batch["baseline_mri"].to(device, non_blocking=True)
        baseline_z = encode_pet(autoencoder, baseline_pet, latent_mean, latent_std, amp_dtype)
        followup_z = encode_pet(autoencoder, followup_pet, latent_mean, latent_std, amp_dtype)
        if latent_mask is None:
            latent_mask = F.interpolate(brain_mask.float(), size=baseline_z.shape[-3:], mode="nearest").bool()
        age = batch["baseline_age"].to(device, non_blocking=True)
        delta = batch["delta_years"].to(device, non_blocking=True)
        sex = batch["sex"].to(device, non_blocking=True)
        diagnosis = batch["baseline_diagnosis"].to(device, non_blocking=True)
        baseline_braak = batch["baseline_braak_suvr"].to(device, non_blocking=True)
        target_braak_delta = batch["delta_braak_suvr"].to(device, non_blocking=True)
        fast_gain_weights = fast_gain_sample_weight(
            target_braak_delta,
            delta,
            args.fast_gain_loss_alpha,
            args.fast_gain_loss_threshold_suvr_per_year,
            args.fast_gain_loss_softness_suvr_per_year,
            args.fast_gain_loss_max_weight,
        )

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            mri_z = mri_encoder(baseline_mri)
            if flow_enabled:
                output = hybrid.flow_matching_loss(
                    baseline_z, followup_z, mri_z, age, delta, sex, diagnosis,
                    residual_mean, residual_std, baseline_braak_suvr=baseline_braak,
                )
                deterministic_q = output.deterministic_normalized_residual
                target_q = output.target_normalized_residual
                flow_loss = masked_flow_loss(
                    output.velocity, output.target_velocity, latent_mask, args.outside_mask_weight
                )
                head_mean = output.braak_delta_mean
                head_log_variance = output.braak_delta_log_variance
            else:
                deterministic_q = hybrid.predict_deterministic_normalized_residual(
                    baseline_z, mri_z, age, delta, sex, diagnosis, residual_mean, residual_std,
                    baseline_braak,
                )
                target_q = (followup_z - baseline_z - residual_mean) / residual_std
                flow_loss = deterministic_q.new_zeros(())
                head_mean, head_log_variance = hybrid.predict_braak_delta(
                    baseline_z, mri_z, age, delta, sex, diagnosis
                )

            det_latent_loss = masked_smooth_l1(
                deterministic_q, target_q, latent_mask, args.outside_mask_weight
            )
            use_image_supervision = (step + 1) % args.image_loss_every == 0
            if use_image_supervision:
                deterministic_residual = residual_mean + residual_std * deterministic_q
                predicted_z_raw = (baseline_z + deterministic_residual) * latent_std + latent_mean
                prediction = autoencoder.decode(predicted_z_raw, baseline_pet.shape[-3:])
                image_loss = masked_image_l1_suvr(
                    prediction, followup_pet, brain_mask, args.pet_clip_suvr
                )
                braak_image_loss = image_braak_change_loss(
                    prediction, baseline_pet, target_braak_delta, braak_masks, args.pet_clip_suvr
                )
                image_multiplier = float(args.image_loss_every)
            else:
                image_loss = deterministic_q.new_zeros(())
                braak_image_loss = deterministic_q.new_zeros(())
                image_multiplier = 0.0
            braak_head_loss, uncertainty_nll = braak_losses(
                head_mean, head_log_variance, target_braak_delta
            )
            if args.braak_calibration_weight > 0.0:
                _, braak_calibration_direction, braak_calibration_magnitude, braak_calibration_stable = (
                    signed_braak_calibration_losses(
                        head_mean,
                        target_braak_delta,
                        delta,
                        fast_gain_weights,
                        args.braak_calibration_min_abs_rate_suvr_per_year,
                        args.braak_calibration_direction_softness_suvr_per_year,
                        args.braak_calibration_rate_beta_suvr_per_year,
                    )
                )
                braak_calibration_loss = (
                    args.braak_calibration_direction_weight * braak_calibration_direction
                    + args.braak_calibration_magnitude_weight * braak_calibration_magnitude
                    + args.braak_calibration_stable_weight * braak_calibration_stable
                )
            else:
                braak_calibration_loss = deterministic_q.new_zeros(())
                braak_calibration_direction = deterministic_q.new_zeros(())
                braak_calibration_magnitude = deterministic_q.new_zeros(())
                braak_calibration_stable = deterministic_q.new_zeros(())
            if (
                args.trajectory_correction_regularization_weight > 0.0
                and isinstance(hybrid, GatedTrajectoryCorrectionHybridLatentResidualFlow)
            ):
                correction_gate, correction_scale, correction_bias = hybrid.trajectory_correction_components(
                    baseline_z,
                    mri_z,
                    age,
                    delta,
                    sex,
                    diagnosis,
                    baseline_braak,
                    head_mean,
                )
                trajectory_correction_loss, trajectory_correction_gate, trajectory_correction_stable = (
                    trajectory_correction_regularization_loss(
                        correction_gate,
                        correction_scale,
                        correction_bias,
                        target_braak_delta,
                        delta,
                        args.trajectory_correction_stable_threshold_suvr_per_year,
                        args.trajectory_correction_gate_weight,
                        args.trajectory_correction_stable_weight,
                    )
                )
            else:
                trajectory_correction_loss = deterministic_q.new_zeros(())
                trajectory_correction_gate = deterministic_q.new_zeros(())
                trajectory_correction_stable = deterministic_q.new_zeros(())
            weighted_det_latent_loss = det_latent_loss * fast_gain_weights.mean()
            weighted_image_loss = image_loss * fast_gain_weights.mean()
            weighted_braak_image_loss = braak_image_loss * fast_gain_weights.mean()
            weighted_braak_head_loss = braak_head_loss * fast_gain_weights.mean()

            if args.ldl_weight > 0.0 and epoch >= args.ldl_start_epoch:
                first_fraction, second_fraction = args.ldl_fractions
                first_delta = delta * first_fraction
                second_delta = delta * second_fraction
                first_q = hybrid.predict_deterministic_normalized_residual(
                    baseline_z, mri_z, age, first_delta, sex, diagnosis,
                    residual_mean, residual_std, baseline_braak,
                )
                second_q = hybrid.predict_deterministic_normalized_residual(
                    baseline_z, mri_z, age, second_delta, sex, diagnosis,
                    residual_mean, residual_std, baseline_braak,
                )
                first_z = baseline_z + residual_mean + residual_std * first_q
                second_z = baseline_z + residual_mean + residual_std * second_q
                endpoint_z = baseline_z + residual_mean + residual_std * deterministic_q
                ldl_weights = ldl_sample_weight(
                    target_braak_delta,
                    delta,
                    args.ldl_rapid_gain_suvr_per_year,
                    args.ldl_min_sample_weight,
                )
                ldl_loss = masked_temporal_second_difference_loss(
                    baseline_z, first_z, second_z, endpoint_z,
                    latent_mask, args.outside_mask_weight, ldl_weights,
                )
                mean_ldl_sample_weight = ldl_weights.mean()
            else:
                ldl_loss = deterministic_q.new_zeros(())
                mean_ldl_sample_weight = deterministic_q.new_zeros(())
            if isinstance(hybrid, NonlinearMoEHybridLatentResidualFlow):
                gate_logits = hybrid.trajectory_gate_logits(
                    baseline_z, mri_z, age, delta, sex, diagnosis, baseline_braak
                )
                gate_targets, _ = trajectory_progression_targets(
                    target_braak_delta,
                    delta,
                    args.moe_stable_threshold_suvr_per_year,
                    args.moe_rapid_threshold_suvr_per_year,
                )
                # Batch size is one for full 1 mm volumes. PyTorch's weighted
                # mean CE would normalize away the class weight in that case,
                # so apply the fold-derived weight explicitly before gradient
                # accumulation.
                gate_cross_entropy = F.cross_entropy(
                    gate_logits.float(), gate_targets, reduction="none"
                )
                moe_gate_loss = (
                    gate_cross_entropy * moe_class_weights[gate_targets]
                ).mean()
                gate_probabilities = torch.softmax(
                    gate_logits.float() / args.moe_gate_temperature, dim=-1
                )
                moe_gate_accuracy = (gate_logits.argmax(dim=-1) == gate_targets).float().mean()
                mean_gate_probabilities = gate_probabilities.mean(dim=0)
            else:
                moe_gate_loss = deterministic_q.new_zeros(())
                moe_gate_accuracy = deterministic_q.new_zeros(())
                mean_gate_probabilities = deterministic_q.new_zeros(3)
            loss = (
                args.deterministic_latent_weight * weighted_det_latent_loss
                + image_multiplier * args.image_weight * weighted_image_loss
                + image_multiplier * args.braak_image_weight * weighted_braak_image_loss
                + args.braak_head_weight * weighted_braak_head_loss
                + args.braak_calibration_weight * braak_calibration_loss
                + args.trajectory_correction_regularization_weight * trajectory_correction_loss
                + args.uncertainty_weight * uncertainty_nll
                + args.ldl_weight * ldl_loss
                + args.moe_gate_weight * moe_gate_loss
                + (args.flow_weight * flow_loss if flow_enabled else 0.0)
            )

        scaler.scale(loss / max(args.accumulation_steps, 1)).backward()
        should_step = (step + 1) % max(args.accumulation_steps, 1) == 0
        if should_step:
            if args.gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(mri_encoder.parameters()) + list(hybrid.parameters()), args.gradient_clip
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        values = {
            "loss": loss,
            "det_latent": det_latent_loss,
            "image": image_loss,
            "braak_image": braak_image_loss,
            "flow": flow_loss,
            "braak_head": braak_head_loss,
            "braak_calibration": braak_calibration_loss,
            "braak_calibration_direction": braak_calibration_direction,
            "braak_calibration_magnitude": braak_calibration_magnitude,
            "braak_calibration_stable": braak_calibration_stable,
            "trajectory_correction": trajectory_correction_loss,
            "trajectory_correction_gate": trajectory_correction_gate,
            "trajectory_correction_stable": trajectory_correction_stable,
            "uncertainty_nll": uncertainty_nll,
            "ldl": ldl_loss,
            "ldl_sample_weight": mean_ldl_sample_weight,
            "fast_gain_sample_weight": fast_gain_weights.mean(),
            "moe_gate": moe_gate_loss,
            "moe_gate_accuracy": moe_gate_accuracy,
            "moe_p_stable": mean_gate_probabilities[0],
            "moe_p_typical": mean_gate_probabilities[1],
            "moe_p_rapid": mean_gate_probabilities[2],
        }
        for name, value in values.items():
            totals[name] += float(value.detach().cpu())
        if use_image_supervision:
            image_supervision_count += 1
        count += 1
        if args.log_every > 0 and count % args.log_every == 0:
            print(json.dumps({
                "phase": phase,
                "epoch": epoch,
                "batch": count,
                "batches_per_second": count / max(time.monotonic() - started, 1e-8),
                "running": {
                    name: total / (max(image_supervision_count, 1) if name in {"image", "braak_image"} else count)
                    for name, total in totals.items()
                },
                "image_supervision_batches": image_supervision_count,
            }), flush=True)

    if count > 0 and count % max(args.accumulation_steps, 1) != 0:
        if args.gradient_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(mri_encoder.parameters()) + list(hybrid.parameters()), args.gradient_clip
            )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    result: dict[str, float | str] = {
        name: total / max(image_supervision_count if name in {"image", "braak_image"} else count, 1)
        for name, total in totals.items()
    }
    result["phase"] = phase
    result["image_supervision_batches"] = float(image_supervision_count)
    return result


@torch.no_grad()
def evaluate_deterministic(
    autoencoder: PETAutoencoderKL3D,
    mri_encoder: MRIConditionEncoder3D,
    hybrid: HybridLatentResidualFlow,
    loader: DataLoader,
    device: torch.device,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    residual_mean: torch.Tensor,
    residual_std: torch.Tensor,
    brain_mask: torch.Tensor,
    braak_masks: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> dict[str, object]:
    mri_encoder.eval()
    hybrid.eval()
    amp_dtype = torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
    region_metric_names = [f"{name}_abs_error_suvr" for name in args.region_names]
    fieldnames = [
        "pair_id", "subject_id", "cv_fold", "delta_years",
        "endpoint_mae_suvr", "endpoint_rmse_suvr", "endpoint_psnr_db", "endpoint_ssim3d",
        "change_mae_suvr", "change_rmse_suvr", "change_spatial_pearson_r",
        "change_sign_accuracy", "target_abs_change_suvr",
        *region_metric_names,
        "braak_head_mae_suvr",
    ]
    rows: list[dict[str, object]] = []
    gate_predictions: list[int] = []
    gate_targets_all: list[int] = []
    gate_probabilities_all: list[list[float]] = []
    brain = brain_mask.to(device).bool()
    brain_np = brain.squeeze().detach().cpu().numpy().astype(bool)
    output_csv = args.output_dir / "test_deterministic_per_pair_metrics.csv"
    started = time.monotonic()
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, batch in enumerate(loader):
            if args.max_test_batches > 0 and index >= args.max_test_batches:
                break
            baseline_pet = batch["baseline_pet"].to(device, non_blocking=True)
            target_pet = batch["followup_pet"].to(device, non_blocking=True)
            baseline_mri = batch["baseline_mri"].to(device, non_blocking=True)
            age = batch["baseline_age"].to(device, non_blocking=True)
            delta = batch["delta_years"].to(device, non_blocking=True)
            sex = batch["sex"].to(device, non_blocking=True)
            diagnosis = batch["baseline_diagnosis"].to(device, non_blocking=True)
            baseline_braak = batch["baseline_braak_suvr"].to(device, non_blocking=True)
            baseline_z = encode_pet(autoencoder, baseline_pet, latent_mean, latent_std, amp_dtype)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                mri_z = mri_encoder(baseline_mri)
                deterministic_q = hybrid.predict_deterministic_normalized_residual(
                    baseline_z, mri_z, age, delta, sex, diagnosis, residual_mean, residual_std,
                    baseline_braak,
                )
                residual = residual_mean + residual_std * deterministic_q
                predicted_z_raw = (baseline_z + residual) * latent_std + latent_mean
                prediction = autoencoder.decode(predicted_z_raw, baseline_pet.shape[-3:])
                head_mean, _ = hybrid.predict_braak_delta(
                    baseline_z, mri_z, age, delta, sex, diagnosis
                )
                if isinstance(hybrid, NonlinearMoEHybridLatentResidualFlow):
                    gate_logits = hybrid.trajectory_gate_logits(
                        baseline_z, mri_z, age, delta, sex, diagnosis, baseline_braak
                    )
                    gate_probabilities = torch.softmax(
                        gate_logits.float() / args.moe_gate_temperature, dim=-1
                    )
                    gate_targets, _ = trajectory_progression_targets(
                        batch["delta_braak_suvr"].to(device),
                        delta,
                        args.moe_stable_threshold_suvr_per_year,
                        args.moe_rapid_threshold_suvr_per_year,
                    )
                    gate_predictions.extend(gate_logits.argmax(dim=-1).cpu().tolist())
                    gate_targets_all.extend(gate_targets.cpu().tolist())
                    gate_probabilities_all.extend(gate_probabilities.cpu().tolist())

            baseline_suvr = baseline_pet.float() * args.pet_clip_suvr
            target_suvr = target_pet.float() * args.pet_clip_suvr
            prediction_suvr = prediction.float() * args.pet_clip_suvr
            image_metrics = masked_longitudinal_metrics_numpy(
                baseline=baseline_suvr.squeeze().detach().cpu().numpy(),
                prediction=prediction_suvr.squeeze().detach().cpu().numpy(),
                target=target_suvr.squeeze().detach().cpu().numpy(),
                brain_mask=brain_np,
                data_range=args.pet_clip_suvr,
                stable_change_threshold=0.05,
                compute_ssim=True,
            )
            predicted_braak = region_means(prediction_suvr, braak_masks)
            target_braak = region_means(target_suvr, braak_masks)
            braak_error = (predicted_braak - target_braak).abs()
            row = {
                "pair_id": batch["pair_id"][0],
                "subject_id": batch["subject_id"][0],
                "cv_fold": int(batch["cv_fold"].item()),
                "delta_years": float(delta.item()),
                **{name: float(image_metrics[name]) for name in (
                    "endpoint_mae_suvr", "endpoint_rmse_suvr", "endpoint_psnr_db", "endpoint_ssim3d",
                    "change_mae_suvr", "change_rmse_suvr", "change_spatial_pearson_r",
                    "change_sign_accuracy", "target_abs_change_suvr",
                )},
                **{
                    metric_name: float(braak_error[region_index].cpu())
                    for region_index, metric_name in enumerate(region_metric_names)
                },
                "braak_head_mae_suvr": float(
                    (head_mean.float() - batch["delta_braak_suvr"].to(device)).abs().mean().cpu()
                ),
            }
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            if args.log_every > 0 and len(rows) % args.log_every == 0:
                print(json.dumps({
                    "phase": "test_deterministic", "completed": len(rows), "total": len(loader.dataset),
                    "pairs_per_hour": len(rows) * 3600.0 / max(time.monotonic() - started, 1e-8),
                }), flush=True)

    metric_names = fieldnames[4:]
    pair_mean = {name: float(np.mean([row[name] for row in rows], dtype=np.float64)) for name in metric_names}
    subject_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        subject_rows[str(row["subject_id"])].append(row)
    subject_macro = {
        name: float(np.mean([np.mean([row[name] for row in group]) for group in subject_rows.values()]))
        for name in metric_names
    }
    summary: dict[str, object] = {
        "status": "PASS" if len(rows) == len(loader.dataset) else "PARTIAL",
        "test_fold": args.test_fold,
        "pairs": len(rows),
        "subjects": len(subject_rows),
        "prediction": "deterministic_conditional_residual_mean",
        "stochastic_innovation_used": False,
        "primary_aggregation": "subject_macro",
        "subject_macro_mean": subject_macro,
        "pair_weighted_mean": pair_mean,
        "saved_prediction_volumes": False,
    }
    if gate_predictions:
        confusion = np.zeros((3, 3), dtype=np.int64)
        for target, prediction in zip(gate_targets_all, gate_predictions):
            confusion[target, prediction] += 1
        summary["trajectory_gate"] = {
            "expert_names": list(NonlinearMoEHybridLatentResidualFlow.expert_names),
            "target_counts": np.bincount(gate_targets_all, minlength=3).tolist(),
            "predicted_counts": np.bincount(gate_predictions, minlength=3).tolist(),
            "confusion_matrix_target_rows_predicted_columns": confusion.tolist(),
            "accuracy": float(np.mean(np.equal(gate_targets_all, gate_predictions))),
            "mean_probabilities": np.mean(
                np.asarray(gate_probabilities_all, dtype=np.float64), axis=0
            ).tolist(),
        }
    if args.baseline_summary.exists():
        baseline = json.loads(args.baseline_summary.read_text(encoding="utf-8"))["per_fold"][str(args.test_fold)]
        mapping = {
            "endpoint_mae_suvr": "endpoint_mae_suvr",
            "endpoint_rmse_suvr": "endpoint_rmse_suvr",
            "endpoint_psnr_db": "endpoint_psnr_db",
            "endpoint_ssim3d": "endpoint_ssim3d",
            "change_mae_suvr": "change_mae_suvr",
            "change_rmse_suvr": "change_rmse_suvr",
            "change_spatial_pearson_r": "change_spatial_pearson_r",
            "change_sign_accuracy": "change_sign_accuracy",
            "target_abs_change_suvr": "target_abs_change_suvr",
            **{name: name for name in region_metric_names},
        }
        baseline_values = {}
        relative_change = {}
        for name, source in mapping.items():
            raw_value = baseline.get(source)
            try:
                baseline_value = float(raw_value)
            except (TypeError, ValueError):
                baseline_values[name] = None
                relative_change[name] = None
                continue
            if not math.isfinite(baseline_value):
                baseline_values[name] = None
                relative_change[name] = None
                continue
            baseline_values[name] = baseline_value
            subject_value = subject_macro.get(name)
            if subject_value is None or not math.isfinite(float(subject_value)) or baseline_value == 0.0:
                relative_change[name] = None
            else:
                relative_change[name] = 100.0 * (float(subject_value) / baseline_value - 1.0)
        summary["baseline_copy_subject_macro"] = baseline_values
        summary["relative_change_vs_baseline_percent"] = relative_change
    (args.output_dir / "test_deterministic_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    args = parse_args()
    args.region_names = parse_region_names(args.region_names)
    is_moe_architecture = args.architecture_version in {
        "core_hybrid_v2_nonlinear_moe", "core_hybrid_v2_1_bounded_moe"
    }
    is_world_lite_architecture = args.architecture_version == "core_hybrid_v1_world_lite"
    is_progression_scaled_architecture = args.architecture_version == "core_hybrid_v1_progression_scaled"
    is_gated_correction_architecture = args.architecture_version == "core_hybrid_v3_gated_correction"
    uses_all_forward_residual_stats = args.architecture_version in {
        "core_hybrid_v2_1_bounded_moe", "core_hybrid_v2_2_bounded"
    }
    args.ldl_fractions = parse_float_list(args.ldl_time_fractions)
    if args.ldl_start_epoch < 0:
        args.ldl_start_epoch = args.deterministic_warmup_epochs
    if not 0 <= args.test_fold < 5 or args.test_fold in args.train_folds:
        raise ValueError("test_fold must be in [0,4] and excluded from train_folds")
    if not 0 <= args.deterministic_warmup_epochs <= args.epochs:
        raise ValueError("deterministic_warmup_epochs must be in [0, epochs]")
    if not 0 <= args.ldl_start_epoch <= args.epochs:
        raise ValueError("ldl_start_epoch must be in [0, epochs]")
    if args.ldl_weight < 0:
        raise ValueError("ldl_weight must be non-negative")
    if args.progression_max_scale_delta < 0:
        raise ValueError("progression_max_scale_delta must be non-negative")
    if args.progression_max_normalized_bias_per_year < 0:
        raise ValueError("progression_max_normalized_bias_per_year must be non-negative")
    if args.trajectory_correction_max_gate < 0:
        raise ValueError("trajectory_correction_max_gate must be non-negative")
    if args.trajectory_correction_max_scale_delta < 0:
        raise ValueError("trajectory_correction_max_scale_delta must be non-negative")
    if args.trajectory_correction_max_normalized_bias_per_year < 0:
        raise ValueError("trajectory_correction_max_normalized_bias_per_year must be non-negative")
    if args.trajectory_correction_regularization_weight < 0:
        raise ValueError("trajectory_correction_regularization_weight must be non-negative")
    if args.trajectory_correction_stable_threshold_suvr_per_year < 0:
        raise ValueError("trajectory_correction_stable_threshold_suvr_per_year must be non-negative")
    if args.trajectory_correction_gate_weight < 0:
        raise ValueError("trajectory_correction_gate_weight must be non-negative")
    if args.trajectory_correction_stable_weight < 0:
        raise ValueError("trajectory_correction_stable_weight must be non-negative")
    if args.freeze_backbone_epochs < 0:
        raise ValueError("freeze_backbone_epochs must be non-negative")
    if args.fast_gain_loss_alpha < 0:
        raise ValueError("fast_gain_loss must be non-negative")
    if args.fast_gain_loss_threshold_suvr_per_year < 0:
        raise ValueError("fast_gain_loss_threshold_suvr_per_year must be non-negative")
    if args.fast_gain_loss_softness_suvr_per_year <= 0:
        raise ValueError("fast_gain_loss_softness_suvr_per_year must be positive")
    if args.fast_gain_loss_max_weight < 1.0:
        raise ValueError("fast_gain_loss_max_weight must be at least 1")
    if args.braak_calibration_weight < 0:
        raise ValueError("braak_calibration_weight must be non-negative")
    if args.braak_calibration_direction_weight < 0:
        raise ValueError("braak_calibration_direction_weight must be non-negative")
    if args.braak_calibration_magnitude_weight < 0:
        raise ValueError("braak_calibration_magnitude_weight must be non-negative")
    if args.braak_calibration_stable_weight < 0:
        raise ValueError("braak_calibration_stable_weight must be non-negative")
    if args.braak_calibration_min_abs_rate_suvr_per_year < 0:
        raise ValueError("braak_calibration_min_abs_rate_suvr_per_year must be non-negative")
    if args.braak_calibration_direction_softness_suvr_per_year <= 0:
        raise ValueError("braak_calibration_direction_softness_suvr_per_year must be positive")
    if args.braak_calibration_rate_beta_suvr_per_year <= 0:
        raise ValueError("braak_calibration_rate_beta_suvr_per_year must be positive")
    if is_world_lite_architecture and args.ldl_weight <= 0:
        raise ValueError("core_hybrid_v1_world_lite requires --ldl-weight > 0")
    if len(args.ldl_fractions) != 2:
        raise ValueError("LDL v0 expects exactly two intermediate time fractions")
    if not (0.0 < args.ldl_fractions[0] < args.ldl_fractions[1] < 1.0):
        raise ValueError("LDL time fractions must satisfy 0 < f1 < f2 < 1")
    if args.image_loss_every <= 0:
        raise ValueError("image_loss_every must be positive")
    if len(args.region_names) != 3 and args.architecture_version not in {
        "core_hybrid_v1_progression_scaled", "core_hybrid_v3_gated_correction"
    }:
        raise ValueError("Non-three-region training is supported for progression-scaled/v3 only")
    if args.hybrid_blocks_per_level <= 0:
        raise ValueError("hybrid_blocks_per_level must be positive")
    if args.flow_blocks_per_level <= 0:
        raise ValueError("flow_blocks_per_level must be positive")
    if is_moe_architecture:
        if args.num_trajectory_experts != 3:
            raise ValueError("Core Hybrid v2 requires exactly three trajectory experts")
        if not 0 <= args.moe_stable_threshold_suvr_per_year < args.moe_rapid_threshold_suvr_per_year:
            raise ValueError("MoE thresholds must satisfy 0 <= stable < rapid")
    set_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = ADNIStrictLongitudinalDataset(
        args.train_pairs, include_folds=args.train_folds, pet_clip_suvr=args.pet_clip_suvr,
        region_names=args.region_names,
    )
    test_dataset = ADNIStrictLongitudinalDataset(
        args.test_pairs, include_folds=(args.test_fold,), pet_clip_suvr=args.pet_clip_suvr,
        region_names=args.region_names,
    )
    train_subjects = {record.subject_id for record in train_dataset.records}
    test_subjects = {record.subject_id for record in test_dataset.records}
    if train_subjects.intersection(test_subjects):
        raise RuntimeError("Subject leakage detected between train and test sets")
    if is_moe_architecture:
        training_braak_delta = torch.tensor(
            [
                [followup - baseline for baseline, followup in zip(record.baseline_braak, record.followup_braak)]
                for record in train_dataset.records
            ],
            dtype=torch.float32,
        )
        training_delta_years = torch.tensor(
            [record.delta_years for record in train_dataset.records], dtype=torch.float32
        )
        training_gate_targets, _ = trajectory_progression_targets(
            training_braak_delta,
            training_delta_years,
            args.moe_stable_threshold_suvr_per_year,
            args.moe_rapid_threshold_suvr_per_year,
        )
        moe_class_counts = torch.bincount(training_gate_targets, minlength=3)
        if torch.any(moe_class_counts == 0):
            raise ValueError(f"At least one MoE trajectory class is empty: {moe_class_counts.tolist()}")
        if args.architecture_version == "core_hybrid_v2_1_bounded_moe":
            subject_class_mass: dict[str, torch.Tensor] = defaultdict(
                lambda: torch.zeros(3, dtype=torch.float32)
            )
            for record, target in zip(train_dataset.records, training_gate_targets.tolist()):
                subject_class_mass[record.subject_id][target] += 1.0
            expected_class_counts = torch.stack(
                [counts / counts.sum() for counts in subject_class_mass.values()]
            ).sum(dim=0)
            moe_class_weights = (
                len(subject_class_mass) / (3.0 * expected_class_counts)
            ).to(device)
        else:
            expected_class_counts = moe_class_counts.float()
            moe_class_weights = (
                moe_class_counts.sum().float() / (3.0 * moe_class_counts.float())
            ).to(device)
    else:
        moe_class_counts = torch.zeros(3, dtype=torch.long)
        expected_class_counts = torch.zeros(3, dtype=torch.float32)
        moe_class_weights = torch.ones(3, device=device)
    sampler = SubjectBalancedSampler(train_dataset, args.seed)
    loader_kwargs = dict(
        batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    if args.workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_dataset, sampler=sampler, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    autoencoder = PETAutoencoderKL3D(args.latent_channels, args.ae_base_channels).to(device)
    checkpoint = torch.load(args.autoencoder_checkpoint, map_location=device, weights_only=False)
    checkpoint_configuration = checkpoint.get("configuration", {})
    if int(checkpoint_configuration.get("test_fold", -1)) != args.test_fold:
        raise ValueError("Autoencoder checkpoint held-out fold does not match Hybrid test fold")
    if tuple(checkpoint_configuration.get("train_folds", ())) != tuple(args.train_folds):
        raise ValueError("Autoencoder checkpoint training folds do not match Hybrid training folds")
    autoencoder.load_state_dict(checkpoint["model"])
    autoencoder.eval().requires_grad_(False)
    mri_encoder = MRIConditionEncoder3D(args.latent_channels, args.mri_base_channels).to(device)
    if args.architecture_version == "core_hybrid_v2_2_bounded":
        hybrid = BoundedHybridLatentResidualFlow(
            args.latent_channels,
            condition_dim=args.condition_dim,
            base_channels=args.hybrid_base_channels,
            channel_mults=(1, 2, 4),
            blocks_per_level=args.hybrid_blocks_per_level,
            time_scale_years=args.time_scale_years,
        ).to(device)
        architecture = "bounded_time_basis_deterministic_mean_plus_rectified_flow_innovation"
        deterministic_parameterization = (
            "q_det=-residual_mean/residual_std+sum_bounded_time_basis*spatial_coefficients"
        )
    elif args.architecture_version == "core_hybrid_v2_1_bounded_moe":
        hybrid = BoundedMoEHybridLatentResidualFlow(
            args.latent_channels,
            condition_dim=args.condition_dim,
            base_channels=args.hybrid_base_channels,
            channel_mults=(1, 2, 4),
            blocks_per_level=args.hybrid_blocks_per_level,
            flow_blocks_per_level=args.flow_blocks_per_level,
            num_experts=args.num_trajectory_experts,
            time_scale_years=args.time_scale_years,
            gate_temperature=args.moe_gate_temperature,
            gate_dropout=args.moe_gate_dropout,
        ).to(device)
        architecture = (
            "bounded_time_basis_braak_aware_moe_deterministic_mean_plus_"
            "rectified_flow_innovation"
        )
        deterministic_parameterization = (
            "q_det=-residual_mean/residual_std+sum_braak_gate*"
            "sum_bounded_time_basis*spatial_coefficients"
        )
    elif args.architecture_version == "core_hybrid_v3_gated_correction":
        hybrid = GatedTrajectoryCorrectionHybridLatentResidualFlow(
            args.latent_channels,
            condition_dim=args.condition_dim,
            base_channels=args.hybrid_base_channels,
            channel_mults=(1, 2, 4),
            max_scale_delta=args.progression_max_scale_delta,
            max_normalized_bias_per_year=args.progression_max_normalized_bias_per_year,
            max_correction_gate=args.trajectory_correction_max_gate,
            max_correction_scale_delta=args.trajectory_correction_max_scale_delta,
            max_correction_normalized_bias_per_year=(
                args.trajectory_correction_max_normalized_bias_per_year
            ),
            num_regions=len(args.region_names),
        ).to(device)
        architecture = (
            "no_change_anchored_progression_scaled_mean_plus_gated_trajectory_"
            "correction_plus_rectified_flow_innovation"
        )
        deterministic_parameterization = (
            "q_det=progression_scaled_q+gate*(progression_change*channel_scale_delta"
            "+delta_years*channel_bias)"
        )
    elif args.architecture_version == "core_hybrid_v1_progression_scaled":
        hybrid = ProgressionScaledHybridLatentResidualFlow(
            args.latent_channels,
            condition_dim=args.condition_dim,
            base_channels=args.hybrid_base_channels,
            channel_mults=(1, 2, 4),
            max_scale_delta=args.progression_max_scale_delta,
            max_normalized_bias_per_year=args.progression_max_normalized_bias_per_year,
            num_regions=len(args.region_names),
        ).to(device)
        architecture = (
            "no_change_anchored_deterministic_mean_plus_progression_aware_"
            "scale_bias_plus_rectified_flow_innovation"
        )
        deterministic_parameterization = (
            "q_det=no_change+(delta_years*rate_network)*channel_scale"
            "+delta_years*channel_bias"
        )
    elif args.architecture_version == "core_hybrid_v2_nonlinear_moe":
        hybrid = NonlinearMoEHybridLatentResidualFlow(
            args.latent_channels,
            condition_dim=args.condition_dim,
            base_channels=args.hybrid_base_channels,
            channel_mults=(1, 2, 4),
            blocks_per_level=args.hybrid_blocks_per_level,
            num_experts=args.num_trajectory_experts,
            time_scale_years=args.time_scale_years,
            gate_temperature=args.moe_gate_temperature,
            flow_blocks_per_level=args.hybrid_blocks_per_level,
        ).to(device)
        architecture = "nonlinear_time_basis_moe_deterministic_mean_plus_rectified_flow_innovation"
        deterministic_parameterization = (
            "q_det=-residual_mean/residual_std+sum_expert_gate*sum_time_basis*spatial_coefficients"
        )
    else:
        hybrid = HybridLatentResidualFlow(
            args.latent_channels,
            condition_dim=args.condition_dim,
            base_channels=args.hybrid_base_channels,
            channel_mults=(1, 2, 4),
            num_regions=len(args.region_names),
        ).to(device)
        architecture = (
            "no_change_anchored_deterministic_mean_plus_rectified_flow_innovation_"
            "with_latent_temporal_difference_learning"
            if is_world_lite_architecture
            else "no_change_anchored_deterministic_mean_plus_rectified_flow_innovation"
        )
        deterministic_parameterization = "q_det=-residual_mean/residual_std+delta_years*rate_network"
    latent_mean, latent_std = load_latent_statistics(args.latent_stats, args.latent_channels, device)
    latent_payload = json.loads(args.latent_stats.read_text(encoding="utf-8"))
    if tuple(latent_payload.get("train_folds", ())) != tuple(args.train_folds):
        raise ValueError("Latent statistics training folds do not match Hybrid training folds")
    if int(latent_payload.get("test_fold", args.test_fold)) != args.test_fold:
        raise ValueError("Latent statistics held-out fold does not match Hybrid test fold")
    if latent_payload.get("checkpoint_sha256") != sha256(args.autoencoder_checkpoint):
        raise ValueError("Latent statistics were not computed from the supplied Autoencoder")
    residual_mean, residual_std = load_residual_statistics(
        args.residual_stats,
        args.latent_channels,
        args.train_folds,
        device,
        expected_pair_kinds=("all_forward",) if uses_all_forward_residual_stats else ("adjacent",),
    )
    residual_payload = json.loads(args.residual_stats.read_text(encoding="utf-8"))
    if int(residual_payload.get("test_fold", args.test_fold)) != args.test_fold:
        raise ValueError("Residual statistics held-out fold does not match Hybrid test fold")
    if residual_payload.get("autoencoder_sha256") != sha256(args.autoencoder_checkpoint):
        raise ValueError("Residual statistics were not computed from the supplied Autoencoder")
    if residual_payload.get("latent_stats_sha256") != sha256(args.latent_stats):
        raise ValueError("Residual statistics were not computed from the supplied latent statistics")
    if uses_all_forward_residual_stats:
        residual_pairs = Path(str(residual_payload.get("pairs_csv", ""))).resolve()
        if residual_pairs != args.train_pairs.resolve():
            raise ValueError(
                "Core Hybrid bounded continuous-time variants require residual statistics from the exact "
                "training manifest"
            )
    brain_mask = load_mask(args.brain_mask).to(device)
    braak_masks = load_region_masks(args)

    warm_start_report: dict[str, object] | None = None
    if args.warm_start_checkpoint is not None:
        warm_state = torch.load(args.warm_start_checkpoint, map_location=device, weights_only=False)
        warm_configuration = warm_state.get("configuration", {})
        if int(warm_configuration.get("test_fold", args.test_fold)) != args.test_fold:
            raise ValueError("Warm-start checkpoint held-out fold does not match requested test fold")
        if tuple(warm_configuration.get("train_folds", args.train_folds)) != tuple(args.train_folds):
            raise ValueError("Warm-start checkpoint training folds do not match requested train folds")
        mri_encoder.load_state_dict(warm_state["mri_encoder"])
        hybrid_load = hybrid.load_state_dict(warm_state["hybrid"], strict=False)
        warm_start_report = {
            "checkpoint": str(args.warm_start_checkpoint),
            "source_architecture_version": warm_configuration.get("architecture_version"),
            "missing_hybrid_keys": list(hybrid_load.missing_keys),
            "unexpected_hybrid_keys": list(hybrid_load.unexpected_keys),
        }
        print(json.dumps({"warm_started_from": warm_start_report}, default=str), flush=True)

    parameters = list(mri_encoder.parameters()) + list(hybrid.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    use_scaler = device.type == "cuda" and args.amp_dtype == "float16"
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    configuration = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "protocol": f"train_folds_{'_'.join(str(fold) for fold in args.train_folds)}_no_validation_test_fold{args.test_fold}_once",
        "architecture": architecture,
        "deterministic_parameterization": deterministic_parameterization,
        "world_model_dynamics": (
            "latent_second_difference_rollout_regularization"
            if is_world_lite_architecture else None
        ),
        "progression_scaling": (
            {
                "scope": "latent_channelwise_scale_bias",
                "max_scale_delta": args.progression_max_scale_delta,
                "max_normalized_bias_per_year": args.progression_max_normalized_bias_per_year,
                "initialization": "identity_scale_1_bias_0",
                "inputs": "baseline_pet_mri_clinical_and_baseline_braak_no_future_information",
            }
            if (is_progression_scaled_architecture or is_gated_correction_architecture) else None
        ),
        "gated_trajectory_correction": (
            {
                "scope": "post_progression_scaled_deterministic_normalized_residual",
                "max_gate": args.trajectory_correction_max_gate,
                "max_scale_delta": args.trajectory_correction_max_scale_delta,
                "max_normalized_bias_per_year": (
                    args.trajectory_correction_max_normalized_bias_per_year
                ),
                "regularization_weight": args.trajectory_correction_regularization_weight,
                "gate_regularization_weight": args.trajectory_correction_gate_weight,
                "stable_regularization_weight": args.trajectory_correction_stable_weight,
                "stable_threshold_suvr_per_year": (
                    args.trajectory_correction_stable_threshold_suvr_per_year
                ),
                "freeze_backbone_epochs": args.freeze_backbone_epochs,
                "inputs": (
                    "baseline_pet_mri_clinical_baseline_braak_and_predicted_braak_delta;"
                    "no_future_information_at_inference"
                ),
                "initialization": "zero_correction_exact_warm_start_equivalence",
            }
            if is_gated_correction_architecture else None
        ),
        "world_model_reference": (
            "MRI_Contrast_Enhancement_Kinetics_World_Model_STCL_LDL_adapted_to_tau_pet_latent"
            if is_world_lite_architecture else None
        ),
        "ldl_fractions": list(args.ldl_fractions),
        "ldl_enabled": bool(args.ldl_weight > 0),
        "fast_gain_loss": (
            {
                "alpha": args.fast_gain_loss_alpha,
                "threshold_suvr_per_year": args.fast_gain_loss_threshold_suvr_per_year,
                "softness_suvr_per_year": args.fast_gain_loss_softness_suvr_per_year,
                "max_weight": args.fast_gain_loss_max_weight,
                "weighted_components": [
                    "deterministic_latent",
                    "decoded_image",
                    "decoded_braak_change",
                    "braak_head",
                ],
                "inference_inputs": "unchanged; weighting uses target labels only during training",
            }
            if args.fast_gain_loss_alpha > 0 else None
        ),
        "signed_braak_calibration_loss": (
            {
                "scope": "braak_delta_head",
                "target": "annualized_signed_delta_braak12_34_56",
                "weight": args.braak_calibration_weight,
                "direction_weight": args.braak_calibration_direction_weight,
                "magnitude_weight": args.braak_calibration_magnitude_weight,
                "stable_weight": args.braak_calibration_stable_weight,
                "min_abs_rate_suvr_per_year": args.braak_calibration_min_abs_rate_suvr_per_year,
                "direction_softness_suvr_per_year": (
                    args.braak_calibration_direction_softness_suvr_per_year
                ),
                "rate_beta_suvr_per_year": args.braak_calibration_rate_beta_suvr_per_year,
                "sample_weight": "fast_gain_sample_weight",
                "stable_protection": "near_zero_target_rates_are_penalized_toward_zero",
                "inference_inputs": "unchanged; target signed deltas only used during training",
            }
            if args.braak_calibration_weight > 0 else None
        ),
        "trajectory_expert_semantics": ["stable", "typical", "rapid"]
        if is_moe_architecture else None,
        "trajectory_gate_inputs": (
            "baseline_pet_mri_clinical_and_braak_no_future_information"
            if args.architecture_version == "core_hybrid_v2_1_bounded_moe"
            else "baseline_only_no_future_information"
        ) if is_moe_architecture else None,
        "time_basis": (
            ["one_minus_exp_t_tau_0.25", "one_minus_exp_t_tau_0.5",
             "one_minus_exp_t_tau_1", "one_minus_exp_t_tau_2"]
            if args.architecture_version in {
                "core_hybrid_v2_1_bounded_moe", "core_hybrid_v2_2_bounded"
            }
            else ["t", "t_squared", "one_minus_exp_minus_t", "log1p_t"]
        ) if (is_moe_architecture or args.architecture_version == "core_hybrid_v2_2_bounded") else None,
        "trajectory_class_counts_train_pairs": moe_class_counts.tolist()
        if is_moe_architecture else None,
        "trajectory_class_expected_counts_subject_balanced": expected_class_counts.tolist()
        if is_moe_architecture else None,
        "trajectory_class_weights": moe_class_weights.detach().cpu().tolist()
        if is_moe_architecture else None,
        "train_pair_kinds": sorted({record.pair_kind for record in train_dataset.records}),
        "region_names": list(args.region_names),
        "region_semantics": "fixed_mni_pet_roi_change_supervision",
        "innovation_parameterization": "q_innovation=q_target-stop_gradient(q_det)",
        "primary_prediction": "deterministic_mean",
        "flow_gradients_into_deterministic_branch": False,
        "flow_gradients_into_mri_encoder": False,
        "train_pairs_available": len(train_dataset),
        "train_subjects_per_epoch": len(sampler),
        "train_subjects": len(train_subjects),
        "test_pairs_count": len(test_dataset),
        "test_subjects": len(test_subjects),
        "trainable_parameters": count_parameters(mri_encoder, hybrid),
        "warm_start": warm_start_report,
        "autoencoder_sha256": sha256(args.autoencoder_checkpoint),
        "latent_stats_sha256": sha256(args.latent_stats),
        "residual_stats_sha256": sha256(args.residual_stats),
        "pet_autoencoder_frozen": True,
        "latent_source": "deterministic_posterior_mean",
        "volume_resize": False,
        "individual_latents_saved": False,
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(configuration, indent=2) + "\n", encoding="utf-8"
    )

    start_epoch = 0
    resume_path = args.resume
    if resume_path is None and args.auto_resume and (args.output_dir / "latest.pt").exists():
        resume_path = args.output_dir / "latest.pt"
    if resume_path is not None:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        resume_configuration = state.get("configuration", {})
        resume_architecture = resume_configuration.get("architecture_version", "core_hybrid_v1")
        if resume_architecture != args.architecture_version:
            raise ValueError(
                f"Checkpoint architecture {resume_architecture!r} does not match "
                f"requested {args.architecture_version!r}"
            )
        mri_encoder.load_state_dict(state["mri_encoder"])
        hybrid.load_state_dict(state["hybrid"])
        optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        print(json.dumps({"resumed_from": str(resume_path), "start_epoch": start_epoch}), flush=True)

    history_path = args.output_dir / "train_history.jsonl"
    history_mode = "a" if start_epoch > 0 else "w"
    with history_path.open(history_mode, encoding="utf-8") as history:
        for epoch in range(start_epoch, args.epochs):
            lr = learning_rate_for_epoch(
                epoch, args.epochs, args.warmup_epochs, args.learning_rate, args.minimum_learning_rate
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            correction_only = (
                is_gated_correction_architecture
                and args.freeze_backbone_epochs > 0
                and epoch < args.freeze_backbone_epochs
            )
            trainable_parameter_count = set_gated_correction_trainability(
                mri_encoder, hybrid, correction_only
            )
            metrics = run_train_epoch(
                autoencoder, mri_encoder, hybrid, train_loader, sampler, optimizer, scaler, device,
                latent_mean, latent_std, residual_mean, residual_std, brain_mask, braak_masks,
                moe_class_weights, args, epoch,
            )
            record = {
                "epoch": epoch,
                "learning_rate": lr,
                "correction_only": correction_only,
                "trainable_parameters_this_epoch": trainable_parameter_count,
                "train": metrics,
            }
            history.write(json.dumps(record) + "\n")
            history.flush()
            state = {
                "epoch": epoch,
                "mri_encoder": mri_encoder.state_dict(),
                "hybrid": hybrid.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "configuration": configuration,
                "train_metrics": metrics,
            }
            if args.save_every > 0 and ((epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs):
                torch.save(state, args.output_dir / "latest.pt")
            print(json.dumps(record), flush=True)

    final_state = {
        "epoch": args.epochs - 1,
        "mri_encoder": mri_encoder.state_dict(),
        "hybrid": hybrid.state_dict(),
        "configuration": configuration,
    }
    torch.save(final_state, args.output_dir / "final.pt")
    if not args.skip_test_at_end:
        summary = evaluate_deterministic(
            autoencoder, mri_encoder, hybrid, test_loader, device, latent_mean, latent_std,
            residual_mean, residual_std, brain_mask, braak_masks, args,
        )
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
