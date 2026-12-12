#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tautrajdiff.autoencoder import PETAutoencoderKL3D, kl_divergence
from tautrajdiff.data import ADNIStrictScanDataset


def parse_shape(value: str) -> tuple[int, int, int]:
    shape = tuple(int(token) for token in value.split(","))
    if len(shape) != 3 or min(shape) <= 0:
        raise argparse.ArgumentTypeError("shape must be D,H,W with positive integers")
    return shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the fold-safe PET-only BraakFlow AutoencoderKL.")
    parser.add_argument(
        "--scans-csv",
        type=Path,
        default=PROJECT_ROOT / "prepared_data/ADNI_593/manifests/cv5_strict_pass_v1/scans.csv",
    )
    parser.add_argument(
        "--brain-mask",
        type=Path,
        default=PROJECT_ROOT
        / "prepared_data/ADNI_593/preprocessed_full_1mm_v1/qc_internal_holes/derived_filled_template_brain_mask.nii.gz",
    )
    parser.add_argument("--test-fold", type=int, default=0)
    parser.add_argument("--patch-size", type=parse_shape, default=(128, 128, 128))
    parser.add_argument("--pet-clip-suvr", type=float, default=5.0)
    parser.add_argument("--latent-channels", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--minimum-learning-rate", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--kl-weight", type=float, default=1e-6)
    parser.add_argument("--outside-mask-weight", type=float, default=0.05)
    parser.add_argument("--ssim-weight", type=float, default=0.1)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-test-batches", type=int, default=0)
    parser.add_argument("--skip-test-at-end", action="store_true")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def learning_rate_for_epoch(
    epoch: int,
    epochs: int,
    warmup_epochs: int,
    maximum: float,
    minimum: float,
) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return maximum * float(epoch + 1) / float(warmup_epochs)
    progress = (epoch - warmup_epochs) / max(epochs - warmup_epochs - 1, 1)
    progress = min(max(progress, 0.0), 1.0)
    return minimum + 0.5 * (maximum - minimum) * (1.0 + math.cos(math.pi * progress))


def masked_reconstruction_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    brain_mask: torch.Tensor,
    outside_weight: float,
) -> torch.Tensor:
    absolute_error = (reconstruction.float() - target.float()).abs()
    brain_mask = brain_mask.float()
    inside = (absolute_error * brain_mask).sum() / brain_mask.sum().clamp_min(1.0)
    outside_mask = 1.0 - brain_mask
    outside = (absolute_error * outside_mask).sum() / outside_mask.sum().clamp_min(1.0)
    return inside + outside_weight * outside


def masked_ssim3d_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    brain_mask: torch.Tensor,
    window_size: int = 7,
    stride: int = 2,
) -> torch.Tensor:
    padding = window_size // 2
    pool = lambda value: F.avg_pool3d(value.float(), window_size, stride=stride, padding=padding)
    mean_x = pool(reconstruction)
    mean_y = pool(target)
    variance_x = (pool(reconstruction.float().square()) - mean_x.square()).clamp_min(0.0)
    variance_y = (pool(target.float().square()) - mean_y.square()).clamp_min(0.0)
    covariance = pool(reconstruction.float() * target.float()) - mean_x * mean_y
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2.0 * mean_x * mean_y + c1) * (2.0 * covariance + c2)) / (
        (mean_x.square() + mean_y.square() + c1) * (variance_x + variance_y + c2)
    ).clamp_min(1e-8)
    local_mask = pool(brain_mask.float()).clamp(0.0, 1.0)
    return (((1.0 - ssim) * 0.5) * local_mask).sum() / local_mask.sum().clamp_min(1.0)


def run_epoch(
    model: PETAutoencoderKL3D,
    loader: DataLoader,
    device: torch.device,
    kl_weight: float,
    outside_weight: float,
    ssim_weight: float,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    accumulation_steps: int,
    max_batches: int,
    epoch: int = -1,
    phase: str = "train",
    log_every: int = 0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "reconstruction_l1_suvr": 0.0, "ssim_loss": 0.0, "kl": 0.0}
    count = 0
    started = time.monotonic()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader):
        if max_batches > 0 and step >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        brain_mask = batch["brain_mask"].to(device, non_blocking=True)
        with torch.set_grad_enabled(training), torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            output = model(image, sample=training)
            reconstruction_loss = masked_reconstruction_loss(
                output.reconstruction, image, brain_mask, outside_weight
            )
            ssim_loss = masked_ssim3d_loss(output.reconstruction, image, brain_mask)
            kl = kl_divergence(output.mean, output.log_variance)
            loss = reconstruction_loss + ssim_weight * ssim_loss + kl_weight * kl
        if optimizer is not None:
            scaler.scale(loss / max(accumulation_steps, 1)).backward()
            should_step = (step + 1) % max(accumulation_steps, 1) == 0
            if should_step:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            inside_mae = ((output.reconstruction - image).abs() * brain_mask).sum() / brain_mask.sum().clamp_min(1.0)
        totals["loss"] += float(loss.detach().cpu())
        totals["reconstruction_l1_suvr"] += float(inside_mae.detach().cpu()) * float(batch["pet_clip_suvr"][0])
        totals["ssim_loss"] += float(ssim_loss.detach().cpu())
        totals["kl"] += float(kl.detach().cpu())
        count += 1
        if log_every > 0 and count % log_every == 0:
            elapsed = time.monotonic() - started
            print(
                json.dumps(
                    {
                        "phase": phase,
                        "epoch": epoch,
                        "batch": count,
                        "batches_per_second": count / max(elapsed, 1e-8),
                        "running": {name: value / count for name, value in totals.items()},
                    }
                ),
                flush=True,
            )

    if optimizer is not None and count > 0 and count % max(accumulation_steps, 1) != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return {name: value / max(count, 1) for name, value in totals.items()}


def main() -> None:
    args = parse_args()
    if not 0 <= args.test_fold < 5:
        raise ValueError("test_fold must be in [0, 4]")
    set_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    train_folds = [fold for fold in range(5) if fold != args.test_fold]
    common = dict(
        scans_csv=args.scans_csv,
        modality="pet",
        pet_clip_suvr=args.pet_clip_suvr,
        patch_size=args.patch_size,
        brain_mask_path=args.brain_mask,
    )
    train_dataset = ADNIStrictScanDataset(**common, include_folds=train_folds, random_patch=True)
    test_dataset = ADNIStrictScanDataset(**common, include_folds=(args.test_fold,), random_patch=False)
    train_subjects = {record.subject_id for record in train_dataset.records}
    test_subjects = {record.subject_id for record in test_dataset.records}
    if train_subjects.intersection(test_subjects):
        raise RuntimeError("Subject leakage detected between Autoencoder train and test folds")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = PETAutoencoderKL3D(args.latent_channels, args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configuration = vars(args).copy()
    configuration.update(
        {
            "split_protocol": "train_on_four_subject_folds_test_once_on_held_out_fold",
            "train_folds": train_folds,
            "train_scans": len(train_dataset),
            "test_scans": len(test_dataset),
            "train_subjects": len(train_subjects),
            "test_subjects": len(test_subjects),
            "subject_leakage": False,
        }
    )
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in configuration.items()}
    (args.output_dir / "config.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")

    start_epoch = 0
    resume_path = args.resume
    if resume_path is None and args.auto_resume and (args.output_dir / "latest.pt").exists():
        resume_path = args.output_dir / "latest.pt"
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        print(json.dumps({"resumed_from": str(resume_path), "start_epoch": start_epoch}), flush=True)

    for epoch in range(start_epoch, args.epochs):
        learning_rate = learning_rate_for_epoch(
            epoch,
            args.epochs,
            args.warmup_epochs,
            args.learning_rate,
            args.minimum_learning_rate,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        train_metrics = run_epoch(
            model, train_loader, device, args.kl_weight, args.outside_mask_weight, args.ssim_weight,
            optimizer, scaler, args.accumulation_steps, args.max_train_batches,
            epoch=epoch, phase="train", log_every=args.log_every,
        )
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "configuration": configuration,
            "train_metrics": train_metrics,
        }
        if args.save_every > 0 and ((epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs):
            torch.save(checkpoint, args.output_dir / "latest.pt")
        print(json.dumps({"epoch": epoch, "learning_rate": learning_rate, "train": train_metrics}), flush=True)

    final_checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": args.epochs - 1,
        "configuration": configuration,
    }
    torch.save(final_checkpoint, args.output_dir / "final.pt")
    if not args.skip_test_at_end:
        test_metrics = run_epoch(
            model,
            test_loader,
            device,
            args.kl_weight,
            args.outside_mask_weight,
            args.ssim_weight,
            None,
            scaler,
            1,
            args.max_test_batches,
            epoch=args.epochs - 1,
            phase="test",
            log_every=args.log_every,
        )
        (args.output_dir / "test_metrics.json").write_text(
            json.dumps(
                {
                    "test_fold": args.test_fold,
                    "test_scans": len(test_dataset),
                    "evaluation": "fixed_center_patch_only",
                    "metrics": test_metrics,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"test": test_metrics}), flush=True)


if __name__ == "__main__":
    main()
