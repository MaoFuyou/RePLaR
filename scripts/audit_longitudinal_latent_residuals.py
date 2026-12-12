#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tautrajdiff.autoencoder import PETAutoencoderKL3D
from tautrajdiff.data import ADNIStrictLongitudinalDataset, load_nifti_tensor, normalize_pet_suvr


def parse_folds(value: str) -> tuple[int, ...]:
    folds = tuple(int(token) for token in value.split(","))
    if not folds or set(folds).difference(range(5)):
        raise argparse.ArgumentTypeError("folds must be comma-separated values in [0,4]")
    return folds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit train-only longitudinal PET latent residual scale.")
    parser.add_argument(
        "--pairs-csv", type=Path,
        default=PROJECT_ROOT / "prepared_data/ADNI_593/manifests/cv5_strict_pass_v1/pairs_adjacent.csv",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/final.pt",
    )
    parser.add_argument(
        "--latent-stats", type=Path,
        default=PROJECT_ROOT / "outputs/autoencoder/adni_pet_ae_fold0_train4_test1/latent_stats_fold0.json",
    )
    parser.add_argument(
        "--brain-mask", type=Path,
        default=PROJECT_ROOT
        / "prepared_data/ADNI_593/preprocessed_full_1mm_v1/qc_internal_holes/derived_filled_template_brain_mask.nii.gz",
    )
    parser.add_argument("--train-folds", type=parse_folds, default=(1, 2, 3, 4))
    parser.add_argument("--latent-channels", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--pet-clip-suvr", type=float, default=5.0)
    parser.add_argument("--region-names", default="braak12,braak34,braak56")
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT
        / "outputs/braakflow/adni_latent_flow_fold0_train4_test1/latent_residual_audit_train_adjacent.json",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def blank_accumulator(channels: int) -> dict[str, Any]:
    blank = [0.0] * channels
    return {
        "processed_pair_ids": [],
        "raw_sum": blank.copy(),
        "raw_square_sum": blank.copy(),
        "raw_absolute_sum": blank.copy(),
        "normalized_sum": blank.copy(),
        "normalized_square_sum": blank.copy(),
        "normalized_absolute_sum": blank.copy(),
        "normalized_min": [float("inf")] * channels,
        "normalized_max": [float("-inf")] * channels,
        "count_per_channel": 0,
        "absolute_threshold_counts": {str(value): 0 for value in (0.05, 0.1, 0.25, 0.5, 1.0)},
        "pair_statistics": [],
    }


def channel_statistics(accumulator: dict[str, Any], prefix: str) -> dict[str, list[float]]:
    count = int(accumulator["count_per_channel"])
    sums = np.asarray(accumulator[f"{prefix}_sum"], dtype=np.float64)
    square_sums = np.asarray(accumulator[f"{prefix}_square_sum"], dtype=np.float64)
    means = sums / count
    second_moments = square_sums / count
    std = np.sqrt(np.maximum(second_moments - means * means, 0.0))
    return {
        "mean": means.tolist(),
        "std": std.tolist(),
        "rms": np.sqrt(second_moments).tolist(),
        "mean_absolute": (np.asarray(accumulator[f"{prefix}_absolute_sum"]) / count).tolist(),
    }


def summarize_pairs(pair_statistics: list[dict[str, float]]) -> dict[str, Any]:
    rms = np.asarray([row["normalized_brain_rms"] for row in pair_statistics], dtype=np.float64)
    absolute = np.asarray([row["normalized_brain_mean_absolute"] for row in pair_statistics], dtype=np.float64)
    delta = np.asarray([row["delta_years"] for row in pair_statistics], dtype=np.float64)
    correlation = float(np.corrcoef(delta, rms)[0, 1]) if len(rms) > 1 else 0.0
    bins = {}
    definitions = (("lt_2y", delta < 2), ("2_to_4y", (delta >= 2) & (delta < 4)), ("ge_4y", delta >= 4))
    for name, selection in definitions:
        values = rms[selection]
        bins[name] = {
            "pairs": int(selection.sum()),
            "mean_rms": float(values.mean()) if len(values) else None,
            "median_rms": float(np.median(values)) if len(values) else None,
        }
    return {
        "rms": {
            "mean": float(rms.mean()),
            "std": float(rms.std()),
            "median": float(np.median(rms)),
            "p05": float(np.percentile(rms, 5)),
            "p95": float(np.percentile(rms, 95)),
            "min": float(rms.min()),
            "max": float(rms.max()),
        },
        "mean_absolute": {
            "mean": float(absolute.mean()),
            "median": float(np.median(absolute)),
            "p95": float(np.percentile(absolute, 95)),
        },
        "delta_years_pearson_r_with_rms": correlation,
        "by_delta_years": bins,
    }


def main() -> None:
    args = parse_args()
    region_names = tuple(token.strip() for token in args.region_names.split(",") if token.strip())
    if not region_names or len(set(region_names)) != len(region_names):
        raise ValueError("region names must be non-empty and unique")
    if len(args.train_folds) != 4 or len(set(args.train_folds)) != 4:
        raise ValueError("Residual audit requires exactly four distinct training folds")
    held_out_folds = sorted(set(range(5)).difference(args.train_folds))
    if len(held_out_folds) != 1:
        raise ValueError("Exactly one held-out fold is required")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA was requested but is unavailable")
    amp_dtype = torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
    dataset = ADNIStrictLongitudinalDataset(
        args.pairs_csv, include_folds=args.train_folds, load_images=False,
        pet_clip_suvr=args.pet_clip_suvr, region_names=region_names,
    )
    records = dataset.records[: args.limit] if args.limit > 0 else dataset.records
    unique_scan_paths = {
        path
        for record in records
        for path in (record.baseline_pet_path, record.followup_pet_path)
    }
    model = PETAutoencoderKL3D(args.latent_channels, args.base_channels).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    checkpoint_configuration = checkpoint.get("configuration", {})
    if int(checkpoint_configuration.get("test_fold", -1)) != held_out_folds[0]:
        raise ValueError("Autoencoder checkpoint held-out fold does not match residual-audit folds")
    if tuple(checkpoint_configuration.get("train_folds", ())) != tuple(args.train_folds):
        raise ValueError("Autoencoder checkpoint training folds do not match residual-audit folds")
    model.load_state_dict(checkpoint["model"])
    model.eval().requires_grad_(False)

    latent_payload = json.loads(args.latent_stats.read_text(encoding="utf-8"))
    if int(latent_payload.get("test_fold", held_out_folds[0])) != held_out_folds[0]:
        raise ValueError("Latent statistics held-out fold does not match residual-audit folds")
    if tuple(latent_payload.get("train_folds", ())) != tuple(args.train_folds):
        raise ValueError("Latent statistics training folds do not match residual-audit folds")
    if latent_payload.get("checkpoint_sha256") != sha256(args.checkpoint):
        raise ValueError("Latent statistics were not computed from the supplied Autoencoder")
    latent_std = torch.tensor(
        latent_payload["brain_mask_statistics"]["std"], dtype=torch.float32, device=device
    ).view(1, args.latent_channels, 1, 1, 1)
    if latent_payload.get("status") != "PASS" or not torch.isfinite(latent_std).all() or not torch.all(latent_std > 0):
        raise ValueError("Invalid train-only latent standard deviations")

    brain_array = np.asanyarray(nib.load(str(args.brain_mask)).dataobj)
    brain_array = np.transpose(brain_array, (2, 1, 0)) > 0
    brain_mask = torch.from_numpy(np.ascontiguousarray(brain_array)).view(1, 1, *brain_array.shape).to(device)
    progress_path = args.output.with_suffix(".progress.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    accumulator = blank_accumulator(args.latent_channels)
    if args.resume and progress_path.exists():
        accumulator = json.loads(progress_path.read_text(encoding="utf-8"))
    processed = set(accumulator["processed_pair_ids"])
    latent_cache: dict[str, torch.Tensor] = {}
    started = time.monotonic()
    newly_completed = 0

    def encode(path: str) -> torch.Tensor:
        cached = latent_cache.get(path)
        if cached is not None:
            return cached
        image = load_nifti_tensor(
            path, lambda array: normalize_pet_suvr(array, clip_max=args.pet_clip_suvr)
        )[None].to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            latent = model.encode(image, sample=False).float()
        latent_cache[path] = latent
        return latent

    latent_mask = None
    with torch.inference_mode():
        for record in records:
            if record.pair_id in processed:
                continue
            baseline = encode(record.baseline_pet_path)
            followup = encode(record.followup_pet_path)
            raw_residual = followup - baseline
            normalized_residual = raw_residual / latent_std
            if latent_mask is None:
                latent_mask = F.interpolate(brain_mask.float(), size=raw_residual.shape[-3:], mode="nearest").bool()
            expanded_mask = latent_mask.expand_as(raw_residual)
            raw_values = raw_residual.masked_select(expanded_mask).reshape(args.latent_channels, -1)
            normalized_values = normalized_residual.masked_select(expanded_mask).reshape(args.latent_channels, -1)
            for prefix, values in (("raw", raw_values), ("normalized", normalized_values)):
                accumulator[f"{prefix}_sum"] = (
                    np.asarray(accumulator[f"{prefix}_sum"], dtype=np.float64)
                    + values.sum(dim=1, dtype=torch.float64).cpu().numpy()
                ).tolist()
                accumulator[f"{prefix}_square_sum"] = (
                    np.asarray(accumulator[f"{prefix}_square_sum"], dtype=np.float64)
                    + values.square().sum(dim=1, dtype=torch.float64).cpu().numpy()
                ).tolist()
                accumulator[f"{prefix}_absolute_sum"] = (
                    np.asarray(accumulator[f"{prefix}_absolute_sum"], dtype=np.float64)
                    + values.abs().sum(dim=1, dtype=torch.float64).cpu().numpy()
                ).tolist()
            accumulator["normalized_min"] = np.minimum(
                np.asarray(accumulator["normalized_min"]), normalized_values.amin(dim=1).cpu().numpy()
            ).tolist()
            accumulator["normalized_max"] = np.maximum(
                np.asarray(accumulator["normalized_max"]), normalized_values.amax(dim=1).cpu().numpy()
            ).tolist()
            accumulator["count_per_channel"] += normalized_values.shape[1]
            for threshold in (0.05, 0.1, 0.25, 0.5, 1.0):
                accumulator["absolute_threshold_counts"][str(threshold)] += int(
                    (normalized_values.abs() < threshold).sum().cpu()
                )
            accumulator["pair_statistics"].append({
                "delta_years": float(record.delta_years),
                "normalized_brain_rms": float(normalized_values.square().mean().sqrt().cpu()),
                "normalized_brain_mean_absolute": float(normalized_values.abs().mean().cpu()),
            })
            accumulator["processed_pair_ids"].append(record.pair_id)
            newly_completed += 1
            completed = len(accumulator["processed_pair_ids"])
            if args.save_every > 0 and completed % args.save_every == 0:
                atomic_write_json(progress_path, accumulator)
            if args.log_every > 0 and completed % args.log_every == 0:
                print(json.dumps({
                    "completed": completed,
                    "total": len(records),
                    "unique_scans_encoded": len(latent_cache),
                    "pairs_per_hour": newly_completed * 3600.0 / max(time.monotonic() - started, 1e-8),
                }), flush=True)

    if len(accumulator["processed_pair_ids"]) != len(records):
        atomic_write_json(progress_path, accumulator)
        raise RuntimeError("Residual audit is incomplete")
    raw = channel_statistics(accumulator, "raw")
    normalized = channel_statistics(accumulator, "normalized")
    count_total = int(accumulator["count_per_channel"]) * args.latent_channels
    global_mean = float(np.mean(np.asarray(accumulator["normalized_sum"])) * args.latent_channels / count_total)
    global_second_moment = float(
        np.sum(np.asarray(accumulator["normalized_square_sum"], dtype=np.float64)) / count_total
    )
    global_rms = float(np.sqrt(global_second_moment))
    global_std = float(np.sqrt(max(global_second_moment - global_mean * global_mean, 0.0)))
    thresholds = {
        threshold: count / count_total
        for threshold, count in accumulator["absolute_threshold_counts"].items()
    }
    residual_energy_fraction = global_second_moment / (1.0 + global_second_moment)
    result = {
        "status": "PASS",
        "scope": "exact_current_flow_training_pairs",
        "test_fold": held_out_folds[0],
        "pairs_csv": str(args.pairs_csv.resolve()),
        "train_folds": list(args.train_folds),
        "pairs": len(records),
        "subjects": len({record.subject_id for record in records}),
        "unique_pet_scans": len(unique_scan_paths),
        "pair_kind": sorted({record.pair_kind for record in records}),
        "latent_channels": args.latent_channels,
        "latent_geometry": list(next(iter(latent_cache.values())).shape[-3:]),
        "autoencoder_checkpoint": str(args.checkpoint.resolve()),
        "autoencoder_sha256": sha256(args.checkpoint),
        "latent_stats": str(args.latent_stats.resolve()),
        "latent_stats_sha256": sha256(args.latent_stats),
        "latent_source": "deterministic_posterior_mean",
        "individual_latents_saved": False,
        "brain_mask_voxels_per_channel_per_pair": int(accumulator["count_per_channel"] // len(records)),
        "raw_latent_residual_per_channel": raw,
        "current_flow_normalized_residual_per_channel": {
            **normalized,
            "min": accumulator["normalized_min"],
            "max": accumulator["normalized_max"],
        },
        "current_flow_normalized_residual_global": {
            "mean": global_mean,
            "std": global_std,
            "rms": global_rms,
            "mean_absolute": float(
                np.sum(np.asarray(accumulator["normalized_absolute_sum"], dtype=np.float64)) / count_total
            ),
            "fraction_below_absolute_threshold": thresholds,
        },
        "per_pair_distribution": summarize_pairs(accumulator["pair_statistics"]),
        "comparison_with_standard_normal_noise": {
            "noise_mean": 0.0,
            "noise_std": 1.0,
            "noise_rms": 1.0,
            "noise_to_residual_rms_ratio": 1.0 / max(global_rms, 1e-12),
            "residual_to_noise_variance_ratio": global_second_moment,
            "expected_target_velocity_rms_if_independent": float(np.sqrt(1.0 + global_second_moment)),
            "residual_energy_fraction_in_r_minus_epsilon_target": residual_energy_fraction,
            "noise_energy_fraction_in_r_minus_epsilon_target": 1.0 - residual_energy_fraction,
        },
        "interpretation": {
            "noise_dominates_if_noise_energy_fraction_gt_0_5": bool(1.0 - residual_energy_fraction > 0.5),
            "recommended_noise_rms_for_scale_matching": global_rms,
            "recommended_action": "normalize longitudinal residuals by train-only residual channel std or scale flow noise to residual RMS",
        },
    }
    atomic_write_json(args.output, result)
    if progress_path.exists():
        progress_path.unlink()
    print(json.dumps({
        "status": "PASS", "pairs": len(records), "global_residual_rms": global_rms,
        "noise_to_residual_rms_ratio": 1.0 / max(global_rms, 1e-12), "output": str(args.output),
    }), flush=True)


if __name__ == "__main__":
    main()
