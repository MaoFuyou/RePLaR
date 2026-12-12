#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Sequence

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tautrajdiff.autoencoder import PETAutoencoderKL3D
from tautrajdiff.braakflow import LatentResidualRectifiedFlow, MRIConditionEncoder3D
from tautrajdiff.data import ADNIStrictLongitudinalDataset


def parse_folds(value: str) -> tuple[int, ...]:
    folds = tuple(int(token) for token in value.split(","))
    if not folds or set(folds).difference(range(5)):
        raise argparse.ArgumentTypeError("folds must be comma-separated values in [0,4]")
    return folds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fold-safe longitudinal PET latent rectified flow.")
    manifest_root = PROJECT_ROOT / "prepared_data/ADNI_593/manifests/cv5_strict_pass_v1"
    output_root = PROJECT_ROOT / "outputs/braakflow/adni_latent_flow_fold0_train4_test1"
    parser.add_argument("--train-pairs", type=Path, default=manifest_root / "pairs_adjacent.csv")
    parser.add_argument("--test-pairs", type=Path, default=manifest_root / "pairs_all_forward.csv")
    parser.add_argument(
        "--autoencoder-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/final.pt",
    )
    parser.add_argument(
        "--latent-stats",
        type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/latent_stats_fold0.json",
    )
    parser.add_argument(
        "--residual-stats",
        type=Path,
        default=None,
        help="Training-only per-channel longitudinal residual mean/std audit JSON.",
    )
    parser.add_argument(
        "--brain-mask",
        type=Path,
        default=PROJECT_ROOT
        / "prepared_data/ADNI_593/preprocessed_full_1mm_v1/qc_internal_holes/derived_filled_template_brain_mask.nii.gz",
    )
    parser.add_argument(
        "--braak-mask-dir",
        type=Path,
        default=PROJECT_ROOT / "resources/braak_av1451_mni152nlin6asym_res01",
    )
    parser.add_argument("--test-fold", type=int, default=0)
    parser.add_argument("--train-folds", type=parse_folds, default=(1, 2, 3, 4))
    parser.add_argument("--pet-clip-suvr", type=float, default=5.0)
    parser.add_argument("--latent-channels", type=int, default=16)
    parser.add_argument("--ae-base-channels", type=int, default=32)
    parser.add_argument("--mri-base-channels", type=int, default=24)
    parser.add_argument("--flow-base-channels", type=int, default=24)
    parser.add_argument("--condition-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--minimum-learning-rate", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--outside-mask-weight", type=float, default=0.05)
    parser.add_argument("--braak-weight", type=float, default=0.5)
    parser.add_argument("--uncertainty-weight", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--integration-steps", type=int, default=8)
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-test-batches", type=int, default=0)
    parser.add_argument("--skip-test-at-end", action="store_true")
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--output-dir", type=Path, default=output_root)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_mask(path: Path) -> torch.Tensor:
    array = np.asanyarray(nib.load(str(path)).dataobj)
    array = np.transpose(array, (2, 1, 0)) > 0
    return torch.from_numpy(np.ascontiguousarray(array)).view(1, 1, *array.shape)


def load_braak_masks(mask_dir: Path) -> dict[str, torch.Tensor]:
    masks = {}
    for stage in (12, 34, 56):
        path = mask_dir / f"tpl-MNI152NLin6Asym_res-01_desc-Braak{stage}_mask.nii.gz"
        masks[f"braak{stage}"] = load_mask(path)
    return masks


class SubjectBalancedSampler(Sampler[int]):
    """Draw exactly one available longitudinal pair per training subject each epoch."""

    def __init__(self, dataset: ADNIStrictLongitudinalDataset, seed: int) -> None:
        groups: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(dataset.records):
            groups[record.subject_id].append(index)
        self.groups = [indices for _, indices in sorted(groups.items())]
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.groups)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        selected = [indices[int(torch.randint(len(indices), (), generator=generator))] for indices in self.groups]
        order = torch.randperm(len(selected), generator=generator).tolist()
        return iter(selected[position] for position in order)


def learning_rate_for_epoch(epoch: int, epochs: int, warmup: int, maximum: float, minimum: float) -> float:
    if warmup > 0 and epoch < warmup:
        return maximum * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(epochs - warmup - 1, 1)
    return minimum + 0.5 * (maximum - minimum) * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def load_latent_statistics(path: Path, channels: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "PASS" or payload.get("selection") != "brain_mask":
        raise ValueError(f"Latent statistics are not approved brain-mask statistics: {path}")
    statistics = payload["brain_mask_statistics"]
    mean = torch.tensor(statistics["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(statistics["std"], dtype=torch.float32, device=device)
    if mean.numel() != channels or std.numel() != channels or not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("Latent statistics have invalid shape or non-finite values")
    if not torch.all(std > 0):
        raise ValueError("Latent standard deviations must be positive")
    return mean.view(1, channels, 1, 1, 1), std.view(1, channels, 1, 1, 1)


def load_residual_statistics(
    path: Path,
    channels: int,
    train_folds: Sequence[int],
    device: torch.device,
    expected_pair_kinds: Sequence[str] = ("adjacent",),
) -> tuple[torch.Tensor, torch.Tensor]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "PASS" or payload.get("scope") != "exact_current_flow_training_pairs":
        raise ValueError(f"Residual statistics are not an approved training-pair audit: {path}")
    audited_folds = tuple(int(fold) for fold in payload.get("train_folds", []))
    if audited_folds != tuple(train_folds):
        raise ValueError(f"Residual-stat folds {audited_folds} do not match training folds {tuple(train_folds)}")
    audited_pair_kinds = payload.get("pair_kind", [])
    if isinstance(audited_pair_kinds, str):
        audited_pair_kinds = [audited_pair_kinds]
    if set(audited_pair_kinds) != set(expected_pair_kinds):
        raise ValueError(
            f"Residual-stat pair kinds {sorted(audited_pair_kinds)} do not match "
            f"training pair kinds {sorted(expected_pair_kinds)}"
        )
    statistics = payload["current_flow_normalized_residual_per_channel"]
    mean = torch.tensor(statistics["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(statistics["std"], dtype=torch.float32, device=device)
    if mean.numel() != channels or std.numel() != channels or not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("Residual statistics have invalid shape or non-finite values")
    if not torch.all(std > 0):
        raise ValueError("Residual standard deviations must be positive")
    return mean.view(1, channels, 1, 1, 1), std.view(1, channels, 1, 1, 1)


def masked_flow_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    latent_mask: torch.Tensor,
    outside_weight: float,
) -> torch.Tensor:
    error = (prediction.float() - target.float()).square()
    mask = latent_mask.float().expand(error.shape[0], error.shape[1], -1, -1, -1)
    inside = (error * mask).sum() / mask.sum().clamp_min(1.0)
    outside_mask = 1.0 - mask
    outside = (error * outside_mask).sum() / outside_mask.sum().clamp_min(1.0)
    return inside + outside_weight * outside


def braak_losses(
    mean: torch.Tensor,
    log_variance: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    smooth_l1 = F.smooth_l1_loss(mean.float(), target.float(), beta=0.05)
    error2 = (mean.float() - target.float()).square()
    nll = 0.5 * (torch.exp(-log_variance.float()) * error2 + log_variance.float()).mean()
    return smooth_l1, nll


def count_parameters(*models: torch.nn.Module) -> int:
    return sum(parameter.numel() for model in models for parameter in model.parameters() if parameter.requires_grad)


def encode_pet(
    autoencoder: PETAutoencoderKL3D,
    image: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    with torch.no_grad(), torch.autocast(device_type=image.device.type, dtype=amp_dtype, enabled=image.is_cuda):
        latent = autoencoder.encode(image, sample=False)
    return (latent.float() - latent_mean) / latent_std


def run_train_epoch(
    autoencoder: PETAutoencoderKL3D,
    mri_encoder: MRIConditionEncoder3D,
    flow: LatentResidualRectifiedFlow,
    loader: DataLoader,
    sampler: SubjectBalancedSampler,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    residual_mean: torch.Tensor | None,
    residual_std: torch.Tensor | None,
    brain_mask: torch.Tensor,
    args: argparse.Namespace,
    epoch: int,
) -> dict[str, float]:
    mri_encoder.train()
    flow.train()
    sampler.set_epoch(epoch)
    optimizer.zero_grad(set_to_none=True)
    totals = {"loss": 0.0, "flow": 0.0, "braak": 0.0, "uncertainty_nll": 0.0}
    count = 0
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

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            mri_z = mri_encoder(baseline_mri)
            output = flow.flow_matching_loss(
                baseline_z,
                followup_z,
                mri_z,
                batch["baseline_age"].to(device, non_blocking=True),
                batch["delta_years"].to(device, non_blocking=True),
                batch["sex"].to(device, non_blocking=True),
                batch["baseline_diagnosis"].to(device, non_blocking=True),
                residual_mean=residual_mean,
                residual_std=residual_std,
            )
            flow_loss = masked_flow_loss(output.velocity, output.target_velocity, latent_mask, args.outside_mask_weight)
            braak_loss, uncertainty_nll = braak_losses(
                output.braak_delta_mean,
                output.braak_delta_log_variance,
                batch["delta_braak_suvr"].to(device, non_blocking=True),
            )
            loss = flow_loss + args.braak_weight * braak_loss + args.uncertainty_weight * uncertainty_nll

        scaler.scale(loss / max(args.accumulation_steps, 1)).backward()
        should_step = (step + 1) % max(args.accumulation_steps, 1) == 0
        if should_step:
            if args.gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(list(mri_encoder.parameters()) + list(flow.parameters()), args.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        values = {
            "loss": loss,
            "flow": flow_loss,
            "braak": braak_loss,
            "uncertainty_nll": uncertainty_nll,
        }
        for name, value in values.items():
            totals[name] += float(value.detach().cpu())
        count += 1
        if args.log_every > 0 and count % args.log_every == 0:
            print(json.dumps({
                "phase": "train",
                "epoch": epoch,
                "batch": count,
                "batches_per_second": count / max(time.monotonic() - started, 1e-8),
                "running": {name: total / count for name, total in totals.items()},
            }), flush=True)

    if count > 0 and count % max(args.accumulation_steps, 1) != 0:
        if args.gradient_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(mri_encoder.parameters()) + list(flow.parameters()), args.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return {name: total / max(count, 1) for name, total in totals.items()}


def region_means(volume_suvr: torch.Tensor, masks: dict[str, torch.Tensor]) -> torch.Tensor:
    values = []
    for mask_value in masks.values():
        mask = mask_value.to(volume_suvr.device, non_blocking=True).bool()
        values.append(volume_suvr.masked_select(mask).mean())
    return torch.stack(values)


@torch.no_grad()
def evaluate(
    autoencoder: PETAutoencoderKL3D,
    mri_encoder: MRIConditionEncoder3D,
    flow: LatentResidualRectifiedFlow,
    loader: DataLoader,
    device: torch.device,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    residual_mean: torch.Tensor | None,
    residual_std: torch.Tensor | None,
    brain_mask: torch.Tensor,
    braak_masks: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> dict[str, object]:
    mri_encoder.eval()
    flow.eval()
    amp_dtype = torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
    output_csv = args.output_dir / "test_per_pair_metrics.csv"
    fieldnames = [
        "pair_id", "subject_id", "cv_fold", "delta_years", "endpoint_mae_suvr", "endpoint_rmse_suvr",
        "change_mae_suvr", "braak12_abs_error_suvr", "braak34_abs_error_suvr", "braak56_abs_error_suvr",
        "braak_head_mae_suvr",
    ]
    rows = []
    brain = brain_mask.to(device).bool()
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
            baseline_z = encode_pet(autoencoder, baseline_pet, latent_mean, latent_std, amp_dtype)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                mri_z = mri_encoder(baseline_mri)
                generator = torch.Generator(device=device).manual_seed(args.seed + 100_000 + index)
                noise = torch.randn(baseline_z.shape, device=device, generator=generator)
                residual = flow.sample_residual(
                    baseline_z,
                    mri_z,
                    batch["baseline_age"].to(device),
                    batch["delta_years"].to(device),
                    batch["sex"].to(device),
                    batch["baseline_diagnosis"].to(device),
                    steps=args.integration_steps,
                    noise=noise,
                )
                if residual_mean is not None and residual_std is not None:
                    residual = residual_mean + residual_std * residual
                predicted_z = (baseline_z + residual) * latent_std + latent_mean
                prediction = autoencoder.decode(predicted_z, baseline_pet.shape[-3:])
                head_mean, _ = flow.predict_braak_delta(
                    baseline_z,
                    mri_z,
                    batch["baseline_age"].to(device),
                    batch["delta_years"].to(device),
                    batch["sex"].to(device),
                    batch["baseline_diagnosis"].to(device),
                )

            baseline_suvr = baseline_pet.float() * args.pet_clip_suvr
            target_suvr = target_pet.float() * args.pet_clip_suvr
            prediction_suvr = prediction.float() * args.pet_clip_suvr
            endpoint_error = prediction_suvr.masked_select(brain) - target_suvr.masked_select(brain)
            change_error = (prediction_suvr - baseline_suvr).masked_select(brain) - (target_suvr - baseline_suvr).masked_select(brain)
            predicted_braak = region_means(prediction_suvr, braak_masks)
            target_braak = region_means(target_suvr, braak_masks)
            braak_error = (predicted_braak - target_braak).abs()
            head_error = (head_mean.float() - batch["delta_braak_suvr"].to(device)).abs().mean()
            row = {
                "pair_id": batch["pair_id"][0],
                "subject_id": batch["subject_id"][0],
                "cv_fold": int(batch["cv_fold"].item()),
                "delta_years": float(batch["delta_years"].item()),
                "endpoint_mae_suvr": float(endpoint_error.abs().mean().cpu()),
                "endpoint_rmse_suvr": float(endpoint_error.square().mean().sqrt().cpu()),
                "change_mae_suvr": float(change_error.abs().mean().cpu()),
                "braak12_abs_error_suvr": float(braak_error[0].cpu()),
                "braak34_abs_error_suvr": float(braak_error[1].cpu()),
                "braak56_abs_error_suvr": float(braak_error[2].cpu()),
                "braak_head_mae_suvr": float(head_error.cpu()),
            }
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            if args.log_every > 0 and len(rows) % args.log_every == 0:
                print(json.dumps({
                    "phase": "test",
                    "completed": len(rows),
                    "total": len(loader.dataset),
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
    summary = {
        "status": "PASS",
        "test_fold": args.test_fold,
        "pairs": len(rows),
        "subjects": len(subject_rows),
        "integration_steps": args.integration_steps,
        "primary_aggregation": "subject_macro",
        "subject_macro_mean": subject_macro,
        "pair_weighted_mean": pair_mean,
    }
    (args.output_dir / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    if not 0 <= args.test_fold < 5 or args.test_fold in args.train_folds:
        raise ValueError("test_fold must be in [0,4] and excluded from train_folds")
    set_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and args.device == "cuda":
        raise RuntimeError("CUDA was requested but is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = ADNIStrictLongitudinalDataset(
        args.train_pairs, include_folds=args.train_folds, pet_clip_suvr=args.pet_clip_suvr
    )
    test_dataset = ADNIStrictLongitudinalDataset(
        args.test_pairs, include_folds=(args.test_fold,), pet_clip_suvr=args.pet_clip_suvr
    )
    train_subjects = {record.subject_id for record in train_dataset.records}
    test_subjects = {record.subject_id for record in test_dataset.records}
    if train_subjects.intersection(test_subjects):
        raise RuntimeError("Subject leakage detected between train and test sets")
    sampler = SubjectBalancedSampler(train_dataset, args.seed)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    if args.workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    train_loader = DataLoader(train_dataset, sampler=sampler, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    autoencoder = PETAutoencoderKL3D(args.latent_channels, args.ae_base_channels).to(device)
    checkpoint = torch.load(args.autoencoder_checkpoint, map_location=device, weights_only=False)
    autoencoder.load_state_dict(checkpoint["model"])
    autoencoder.eval()
    autoencoder.requires_grad_(False)
    mri_encoder = MRIConditionEncoder3D(args.latent_channels, args.mri_base_channels).to(device)
    flow = LatentResidualRectifiedFlow(
        args.latent_channels,
        condition_dim=args.condition_dim,
        base_channels=args.flow_base_channels,
        channel_mults=(1, 2, 4),
    ).to(device)
    latent_mean, latent_std = load_latent_statistics(args.latent_stats, args.latent_channels, device)
    if args.residual_stats is None:
        residual_mean = residual_std = None
    else:
        residual_mean, residual_std = load_residual_statistics(
            args.residual_stats, args.latent_channels, args.train_folds, device
        )
    brain_mask = load_mask(args.brain_mask).to(device)
    braak_masks = load_braak_masks(args.braak_mask_dir)

    parameters = list(mri_encoder.parameters()) + list(flow.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    use_scaler = device.type == "cuda" and args.amp_dtype == "float16"
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    configuration = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "protocol": "train_folds_1_4_no_validation_test_fold0_once",
        "train_pairs_available": len(train_dataset),
        "train_subjects_per_epoch": len(sampler),
        "train_subjects": len(train_subjects),
        "test_pairs_count": len(test_dataset),
        "test_subjects": len(test_subjects),
        "trainable_parameters": count_parameters(mri_encoder, flow),
        "autoencoder_sha256": sha256(args.autoencoder_checkpoint),
        "latent_stats_sha256": sha256(args.latent_stats),
        "residual_stats_sha256": sha256(args.residual_stats) if args.residual_stats is not None else None,
        "pet_autoencoder_frozen": True,
        "latent_source": "deterministic_posterior_mean",
        "latent_normalization": "train_fold_brain_mask_per_channel_mean_std",
        "longitudinal_residual_parameterization": (
            "train_adjacent_pair_per_channel_zscore" if args.residual_stats is not None else "identity"
        ),
        "residual_stats_train_only": args.residual_stats is not None,
        "volume_resize": False,
        "individual_latents_saved": False,
    }
    (args.output_dir / "config.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")

    start_epoch = 0
    resume_path = args.resume
    if resume_path is None and args.auto_resume and (args.output_dir / "latest.pt").exists():
        resume_path = args.output_dir / "latest.pt"
    if resume_path is not None:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        mri_encoder.load_state_dict(state["mri_encoder"])
        flow.load_state_dict(state["flow"])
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
            metrics = run_train_epoch(
                autoencoder, mri_encoder, flow, train_loader, sampler, optimizer, scaler, device,
                latent_mean, latent_std, residual_mean, residual_std, brain_mask, args, epoch,
            )
            record = {"epoch": epoch, "learning_rate": lr, "train": metrics}
            history.write(json.dumps(record) + "\n")
            history.flush()
            state = {
                "epoch": epoch,
                "mri_encoder": mri_encoder.state_dict(),
                "flow": flow.state_dict(),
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
        "flow": flow.state_dict(),
        "configuration": configuration,
    }
    torch.save(final_state, args.output_dir / "final.pt")
    if not args.skip_test_at_end:
        summary = evaluate(
            autoencoder, mri_encoder, flow, test_loader, device, latent_mean, latent_std,
            residual_mean, residual_std, brain_mask, braak_masks, args,
        )
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
