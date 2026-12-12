#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tautrajdiff.autoencoder import PETAutoencoderKL3D
from tautrajdiff.data import ADNIStrictScanDataset, load_nifti_tensor
from tautrajdiff.metrics import masked_ssim3d_numpy


def parse_shape(value: str) -> tuple[int, int, int]:
    shape = tuple(int(token) for token in value.split(","))
    if len(shape) != 3 or min(shape) <= 0:
        raise argparse.ArgumentTypeError("shape must be D,H,W")
    return shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full-volume sliding-window PET Autoencoder evaluation.")
    parser.add_argument(
        "--scans-csv",
        type=Path,
        default=PROJECT_ROOT / "prepared_data/ADNI_593/manifests/cv5_strict_pass_v1/scans.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/final.pt",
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
    parser.add_argument("--region-names", default="braak12,braak34,braak56")
    parser.add_argument("--region-mask", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--test-fold", type=int, default=0)
    parser.add_argument("--patch-size", type=parse_shape, default=(128, 128, 128))
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--inference-batch-size", type=int, default=2)
    parser.add_argument("--latent-channels", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--pet-clip-suvr", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/full_volume_test",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def window_starts(size: int, patch: int, overlap: float) -> list[int]:
    if patch > size:
        raise ValueError(f"Patch {patch} exceeds image dimension {size}")
    stride = max(1, int(round(patch * (1.0 - overlap))))
    starts = list(range(0, size - patch + 1, stride))
    if not starts or starts[-1] != size - patch:
        starts.append(size - patch)
    return sorted(set(starts))


def gaussian_weight(shape: Sequence[int], device: torch.device) -> torch.Tensor:
    axes = []
    for size in shape:
        coordinate = torch.linspace(-1.0, 1.0, size, device=device)
        axes.append(torch.exp(-0.5 * (coordinate / 0.35).square()).clamp_min(1e-3))
    weight = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return weight[None, None]


@torch.inference_mode()
def sliding_reconstruct(
    model: PETAutoencoderKL3D,
    image: torch.Tensor,
    patch_size: tuple[int, int, int],
    overlap: float,
    inference_batch_size: int,
) -> tuple[torch.Tensor, int]:
    device = image.device
    starts = [window_starts(size, patch, overlap) for size, patch in zip(image.shape[-3:], patch_size)]
    locations = [(d, h, w) for d in starts[0] for h in starts[1] for w in starts[2]]
    weight = gaussian_weight(patch_size, device)
    prediction = torch.zeros_like(image, dtype=torch.float32)
    weight_sum = torch.zeros_like(image, dtype=torch.float32)

    for offset in range(0, len(locations), inference_batch_size):
        batch_locations = locations[offset : offset + inference_batch_size]
        patches = torch.cat(
            [
                image[
                    ...,
                    d : d + patch_size[0],
                    h : h + patch_size[1],
                    w : w + patch_size[2],
                ]
                for d, h, w in batch_locations
            ],
            dim=0,
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            reconstructions = model(patches, sample=False).reconstruction
        for reconstruction, (d, h, w) in zip(reconstructions, batch_locations):
            prediction[
                ...,
                d : d + patch_size[0],
                h : h + patch_size[1],
                w : w + patch_size[2],
            ] += reconstruction[None].float() * weight
            weight_sum[
                ...,
                d : d + patch_size[0],
                h : h + patch_size[1],
                w : w + patch_size[2],
            ] += weight
    return prediction / weight_sum.clamp_min(1e-6), len(locations)


def finite_mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite, dtype=np.float64)) if finite else float("nan")


def finite_std(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.std(finite, ddof=1, dtype=np.float64)) if len(finite) > 1 else float("nan")


def main() -> None:
    args = parse_args()
    region_names = tuple(token.strip() for token in args.region_names.split(",") if token.strip())
    if not region_names or len(set(region_names)) != len(region_names):
        raise ValueError("region names must be non-empty and unique")
    if not 0 <= args.test_fold < 5:
        raise ValueError("test_fold must be in [0, 4]")
    if not 0.0 <= args.overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    if args.inference_batch_size < 1:
        raise ValueError("inference_batch_size must be positive")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_configuration = checkpoint.get("configuration", {})
    if int(checkpoint_configuration.get("test_fold", -1)) != args.test_fold:
        raise ValueError("Autoencoder checkpoint held-out fold does not match evaluation fold")
    model = PETAutoencoderKL3D(args.latent_channels, args.base_channels)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    dataset = ADNIStrictScanDataset(
        args.scans_csv,
        modality="pet",
        include_folds=(args.test_fold,),
        pet_clip_suvr=args.pet_clip_suvr,
        patch_size=None,
        random_patch=False,
        brain_mask_path=args.brain_mask,
    )
    records = dataset.records[: args.limit] if args.limit > 0 else dataset.records
    brain_mask = load_nifti_tensor(args.brain_mask).gt(0)
    if args.region_mask:
        braak_masks = {}
        for specification in args.region_mask:
            if "=" not in specification:
                raise ValueError(f"Invalid --region-mask value: {specification!r}")
            name, raw_path = specification.split("=", 1)
            braak_masks[name.strip()] = load_nifti_tensor(Path(raw_path).resolve()).gt(0)
        if tuple(braak_masks) != region_names:
            raise ValueError("Explicit region mask order/names do not match --region-names")
    else:
        if region_names != ("braak12", "braak34", "braak56"):
            raise ValueError("Non-Braak ROI names require explicit --region-mask entries")
        braak_masks = {
            f"braak{stage}": load_nifti_tensor(
                args.braak_mask_dir / f"tpl-MNI152NLin6Asym_res-01_desc-Braak{stage}_mask.nii.gz"
            ).gt(0)
            for stage in (12, 34, 56)
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_scan_path = args.output_dir / "per_scan_metrics.csv"
    completed: set[str] = set()
    if args.resume and per_scan_path.exists():
        with per_scan_path.open("r", newline="", encoding="utf-8") as file:
            completed = {row["scan_id"] for row in csv.DictReader(file)}
    fieldnames = [
        "scan_id",
        "subject_id",
        "cv_fold",
        "patches",
        "mae_suvr",
        "rmse_suvr",
        "psnr_db",
        "ssim3d",
        *[f"{name}_mean_abs_error_suvr" for name in region_names],
        "seconds",
    ]
    if not per_scan_path.exists() or not args.resume:
        with per_scan_path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=fieldnames).writeheader()

    started = time.monotonic()
    newly_completed = 0
    for record in records:
        if record.scan_id in completed:
            continue
        scan_started = time.monotonic()
        item = dataset[dataset.records.index(record)]
        image = item["image"][None].to(device, non_blocking=True)
        prediction, patch_count = sliding_reconstruct(
            model, image, args.patch_size, args.overlap, args.inference_batch_size
        )
        target_cpu = image.float().cpu().numpy()[0, 0]
        prediction_cpu = prediction.cpu().numpy()[0, 0]
        mask_numpy = brain_mask.numpy()[0] > 0
        error = prediction_cpu[mask_numpy] - target_cpu[mask_numpy]
        mse = float(np.mean(error * error, dtype=np.float64))
        row: dict[str, Any] = {
            "scan_id": record.scan_id,
            "subject_id": record.subject_id,
            "cv_fold": record.cv_fold,
            "patches": patch_count,
            "mae_suvr": float(np.mean(np.abs(error), dtype=np.float64) * args.pet_clip_suvr),
            "rmse_suvr": float(np.sqrt(mse) * args.pet_clip_suvr),
            "psnr_db": float(-10.0 * np.log10(max(mse, 1e-12))),
            "ssim3d": masked_ssim3d_numpy(prediction_cpu, target_cpu, mask_numpy, data_range=1.0),
        }
        for name, mask in braak_masks.items():
            roi = mask.numpy()[0] > 0
            row[f"{name}_mean_abs_error_suvr"] = float(
                abs(prediction_cpu[roi].mean(dtype=np.float64) - target_cpu[roi].mean(dtype=np.float64))
                * args.pet_clip_suvr
            )
        row["seconds"] = time.monotonic() - scan_started
        with per_scan_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writerow(row)
            file.flush()
        newly_completed += 1
        total_completed = len(completed) + newly_completed
        if args.log_every > 0 and total_completed % args.log_every == 0:
            elapsed = time.monotonic() - started
            print(
                json.dumps(
                    {
                        "completed": total_completed,
                        "total": len(records),
                        "scans_per_hour": newly_completed / max(elapsed, 1e-8) * 3600.0,
                        "latest": row,
                    }
                ),
                flush=True,
            )

    with per_scan_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    metric_names = [
        name
        for name in fieldnames
        if name not in {"scan_id", "subject_id", "cv_fold", "patches", "seconds"}
    ]
    summary = {
        "status": "PASS" if len(rows) == len(records) else "INCOMPLETE",
        "test_fold": args.test_fold,
        "scans": len(rows),
        "subjects": len({row["subject_id"] for row in rows}),
        "geometry": "MNI152NLin6Asym_res-01_1mm_182x218x182_RAS+",
        "method": {
            "patch_size_dhw": list(args.patch_size),
            "overlap": args.overlap,
            "blending": "gaussian_sigma_scale_0.35",
            "inference_batch_size": args.inference_batch_size,
            "pet_clip_suvr": args.pet_clip_suvr,
        },
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "mean": {name: finite_mean([float(row[name]) for row in rows]) for name in metric_names},
        "std": {name: finite_std([float(row[name]) for row in rows]) for name in metric_names},
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": summary["status"], "scans": len(rows), "summary": str(args.output_dir / "summary.json")}), flush=True)


if __name__ == "__main__":
    main()
