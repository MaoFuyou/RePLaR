#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tautrajdiff.autoencoder import PETAutoencoderKL3D
from tautrajdiff.data import ADNIStrictScanDataset, load_nifti_tensor


def parse_folds(value: str) -> tuple[int, ...]:
    folds = tuple(int(token) for token in value.split(","))
    if not folds or set(folds).difference(range(5)):
        raise argparse.ArgumentTypeError("folds must be comma-separated values in [0,4]")
    return folds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute train-only PET latent channel statistics.")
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
    parser.add_argument("--train-folds", type=parse_folds, default=(1, 2, 3, 4))
    parser.add_argument("--latent-channels", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--pet-clip-suvr", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/latent_stats_fold0.json",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def blank_accumulator(channels: int) -> dict[str, Any]:
    return {
        "processed_scan_ids": [],
        "brain_sum": [0.0] * channels,
        "brain_square_sum": [0.0] * channels,
        "brain_count": 0,
        "whole_sum": [0.0] * channels,
        "whole_square_sum": [0.0] * channels,
        "whole_count": 0,
        "channel_min": [float("inf")] * channels,
        "channel_max": [float("-inf")] * channels,
        "log_variance_sum": 0.0,
        "posterior_std_sum": 0.0,
        "distribution_voxel_count": 0,
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def moments(sum_values: np.ndarray, square_sum: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    mean = sum_values / count
    variance = np.maximum(square_sum / count - mean * mean, 0.0)
    return mean, np.sqrt(variance)


def main() -> None:
    args = parse_args()
    if len(args.train_folds) != 4 or len(set(args.train_folds)) != 4:
        raise ValueError("Latent statistics require exactly four distinct training folds")
    held_out_folds = sorted(set(range(5)).difference(args.train_folds))
    if len(held_out_folds) != 1:
        raise ValueError("Exactly one held-out fold is required")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_configuration = checkpoint.get("configuration", {})
    if int(checkpoint_configuration.get("test_fold", -1)) != held_out_folds[0]:
        raise ValueError("Autoencoder checkpoint held-out fold does not match latent-stat folds")
    if tuple(checkpoint_configuration.get("train_folds", ())) != tuple(args.train_folds):
        raise ValueError("Autoencoder checkpoint training folds do not match latent-stat folds")
    model = PETAutoencoderKL3D(args.latent_channels, args.base_channels)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    dataset = ADNIStrictScanDataset(
        args.scans_csv,
        modality="pet",
        include_folds=args.train_folds,
        pet_clip_suvr=args.pet_clip_suvr,
        patch_size=None,
        random_patch=False,
        brain_mask_path=args.brain_mask,
    )
    records = dataset.records[: args.limit] if args.limit > 0 else dataset.records
    progress_path = args.output.with_suffix(".progress.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    accumulator = blank_accumulator(args.latent_channels)
    if args.resume and progress_path.exists():
        accumulator = json.loads(progress_path.read_text(encoding="utf-8"))
    processed = set(accumulator["processed_scan_ids"])
    brain_mask = load_nifti_tensor(args.brain_mask).float()[None].to(device)
    started = time.monotonic()
    newly_completed = 0

    with torch.inference_mode():
        for record in records:
            if record.scan_id in processed:
                continue
            item = dataset[dataset.records.index(record)]
            image = item["image"][None].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                mean, log_variance = model.encode_distribution(image)
            mean = mean.float()
            log_variance = log_variance.float()
            latent_mask = F.interpolate(brain_mask, size=mean.shape[-3:], mode="nearest").bool()
            brain_values = mean.masked_select(latent_mask.expand_as(mean)).reshape(args.latent_channels, -1)
            whole_values = mean.reshape(args.latent_channels, -1)

            for prefix, values in (("brain", brain_values), ("whole", whole_values)):
                accumulator[f"{prefix}_sum"] = (
                    np.asarray(accumulator[f"{prefix}_sum"], dtype=np.float64)
                    + values.sum(dim=1, dtype=torch.float64).cpu().numpy()
                ).tolist()
                accumulator[f"{prefix}_square_sum"] = (
                    np.asarray(accumulator[f"{prefix}_square_sum"], dtype=np.float64)
                    + values.square().sum(dim=1, dtype=torch.float64).cpu().numpy()
                ).tolist()
                accumulator[f"{prefix}_count"] += values.shape[1]
            accumulator["channel_min"] = np.minimum(
                np.asarray(accumulator["channel_min"]), whole_values.amin(dim=1).cpu().numpy()
            ).tolist()
            accumulator["channel_max"] = np.maximum(
                np.asarray(accumulator["channel_max"]), whole_values.amax(dim=1).cpu().numpy()
            ).tolist()
            accumulator["log_variance_sum"] += float(log_variance.sum(dtype=torch.float64).cpu())
            accumulator["posterior_std_sum"] += float(
                torch.exp(0.5 * log_variance).sum(dtype=torch.float64).cpu()
            )
            accumulator["distribution_voxel_count"] += log_variance.numel()
            accumulator["processed_scan_ids"].append(record.scan_id)
            newly_completed += 1
            completed_count = len(accumulator["processed_scan_ids"])
            if args.save_every > 0 and completed_count % args.save_every == 0:
                atomic_write_json(progress_path, accumulator)
            if args.log_every > 0 and completed_count % args.log_every == 0:
                elapsed = time.monotonic() - started
                print(
                    json.dumps(
                        {
                            "completed": completed_count,
                            "total": len(records),
                            "scans_per_hour": newly_completed / max(elapsed, 1e-8) * 3600.0,
                        }
                    ),
                    flush=True,
                )

    if len(accumulator["processed_scan_ids"]) != len(records):
        atomic_write_json(progress_path, accumulator)
        raise RuntimeError("Latent statistics are incomplete")
    brain_mean, brain_std = moments(
        np.asarray(accumulator["brain_sum"]),
        np.asarray(accumulator["brain_square_sum"]),
        int(accumulator["brain_count"]),
    )
    whole_mean, whole_std = moments(
        np.asarray(accumulator["whole_sum"]),
        np.asarray(accumulator["whole_square_sum"]),
        int(accumulator["whole_count"]),
    )
    result = {
        "status": "PASS",
        "selection": "brain_mask",
        "test_fold": held_out_folds[0],
        "train_folds": list(args.train_folds),
        "scans": len(records),
        "subjects": len({record.subject_id for record in records}),
        "latent_channels": args.latent_channels,
        "latent_geometry_for_full_volume": [46, 55, 46],
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "pet_transform": {"method": "fixed_suvr_scale", "clip_max_suvr": args.pet_clip_suvr},
        "brain_mask_statistics": {
            "count_per_channel": int(accumulator["brain_count"]),
            "mean": brain_mean.tolist(),
            "std": brain_std.tolist(),
        },
        "whole_grid_sensitivity_statistics": {
            "count_per_channel": int(accumulator["whole_count"]),
            "mean": whole_mean.tolist(),
            "std": whole_std.tolist(),
        },
        "channel_min": accumulator["channel_min"],
        "channel_max": accumulator["channel_max"],
        "posterior": {
            "mean_log_variance": accumulator["log_variance_sum"] / accumulator["distribution_voxel_count"],
            "mean_std": accumulator["posterior_std_sum"] / accumulator["distribution_voxel_count"],
        },
    }
    atomic_write_json(args.output, result)
    if progress_path.exists():
        progress_path.unlink()
    print(json.dumps({"status": "PASS", "scans": len(records), "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
