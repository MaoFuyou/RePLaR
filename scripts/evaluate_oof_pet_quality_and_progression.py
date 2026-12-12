#!/usr/bin/env python3
"""Evaluate out-of-fold PET volumes: image quality, ROI fidelity, and progression strata."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tautrajdiff.metrics import masked_longitudinal_metrics_numpy


DATASETS = {
    "adni_tau": {
        "brain_mask": ROOT / "prepared_data/ADNI_593/preprocessed_full_1mm_v1/qc_internal_holes/derived_filled_template_brain_mask.nii.gz",
        "regions": {
            "braak12": ROOT / "resources/braak_av1451_mni152nlin6asym_res01/tpl-MNI152NLin6Asym_res-01_desc-Braak12_mask.nii.gz",
            "braak34": ROOT / "resources/braak_av1451_mni152nlin6asym_res01/tpl-MNI152NLin6Asym_res-01_desc-Braak34_mask.nii.gz",
            "braak56": ROOT / "resources/braak_av1451_mni152nlin6asym_res01/tpl-MNI152NLin6Asym_res-01_desc-Braak56_mask.nii.gz",
        },
        "progression_label": "tau_braak_progression",
    },
    "aibl_pib": {
        "brain_mask": ROOT / "resources/mni152nlin6asym/tpl-MNI152NLin6Asym_res-01_desc-brain_mask.nii.gz",
        "regions": {
            "centiloidctx": ROOT / "resources/centiloid_mni152nlin6asym_res01/tpl-MNI152NLin6Asym_res-01_desc-CentiloidCorticalTarget_mask.nii.gz",
        },
        "progression_label": "amyloid_progression",
    },
    "oasis3_av45": {
        "brain_mask": ROOT / "resources/mni152nlin6asym/tpl-MNI152NLin6Asym_res-01_desc-brain_mask.nii.gz",
        "regions": {
            "centiloidctx": ROOT / "resources/centiloid_mni152nlin6asym_res01/tpl-MNI152NLin6Asym_res-01_desc-CentiloidCorticalTarget_mask.nii.gz",
        },
        "progression_label": "amyloid_progression",
    },
}
_CACHE: dict[str, np.ndarray] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--prediction-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--brain-mask", type=Path)
    parser.add_argument(
        "--region-mask", action="append", default=[], metavar="NAME=PATH",
        help="Replace a cohort-specific regional mask. Repeat for multiple regions.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-range", type=float, default=5.0)
    parser.add_argument("--stable-change-threshold", type=float, default=0.05)
    return parser.parse_args()


def volume(path: str) -> np.ndarray:
    return np.nan_to_num(np.asarray(nib.load(path).dataobj, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def cached_mask(path: Path) -> np.ndarray:
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = volume(key) > 0
    return _CACHE[key]


def finite_mean(values: list[float]) -> float | None:
    present = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(present, dtype=np.float64)) if present else None


def roi_mean(image: np.ndarray, mask: np.ndarray) -> float:
    if image.shape != mask.shape:
        raise ValueError(f"ROI geometry mismatch: image={image.shape}, mask={mask.shape}")
    return float(np.mean(image[mask], dtype=np.float64))


def evaluate_one(task: tuple[dict[str, str], str, Path, dict[str, Path], float, float]) -> dict[str, Any]:
    row, dataset_name, brain_mask, region_masks, data_range, threshold = task
    baseline = volume(row["baseline_pet_path"])
    target = volume(row["followup_pet_path"])
    prediction = volume(row["prediction_path"])
    brain = cached_mask(brain_mask)
    if not (baseline.shape == target.shape == prediction.shape == brain.shape):
        raise ValueError(f"Image geometry mismatch for {row['pair_id']}")
    model_metrics = masked_longitudinal_metrics_numpy(
        baseline, prediction, target, brain, data_range=data_range,
        stable_change_threshold=threshold, compute_ssim=True,
    )
    baseline_metrics = masked_longitudinal_metrics_numpy(
        baseline, baseline, target, brain, data_range=data_range,
        stable_change_threshold=threshold, compute_ssim=True,
    )
    output: dict[str, Any] = {
        "dataset": dataset_name,
        "pair_id": row["pair_id"], "subject_id": row["subject_id"], "cv_fold": int(row["cv_fold"]),
        "pair_kind": row["pair_kind"], "delta_years": float(row["delta_years"]),
        "baseline_age": float(row["baseline_age"]), "followup_age": float(row["followup_age"]),
        "baseline_diagnosis": row["baseline_diagnosis"], "followup_diagnosis": row["followup_diagnosis"],
        "prediction_path": row["prediction_path"], "followup_pet_path": row["followup_pet_path"],
        "baseline_pet_path": row["baseline_pet_path"], "baseline_mri_path": row["baseline_mri_path"],
        "followup_mri_path": row["followup_mri_path"],
        **{key: float(value) for key, value in model_metrics.items()},
        **{f"baseline_copy_{key}": float(value) for key, value in baseline_metrics.items()},
    }
    output["endpoint_mae_gain_vs_baseline_suvr"] = (
        output["baseline_copy_endpoint_mae_suvr"] - output["endpoint_mae_suvr"]
    )
    rates = []
    for name, path in region_masks.items():
        mask = cached_mask(Path(path))
        baseline_value = roi_mean(baseline, mask)
        target_value = roi_mean(target, mask)
        predicted_value = roi_mean(prediction, mask)
        true_delta = target_value - baseline_value
        predicted_delta = predicted_value - baseline_value
        output.update({
            f"baseline_{name}_mean_suvr": baseline_value,
            f"target_{name}_mean_suvr": target_value,
            f"prediction_{name}_mean_suvr": predicted_value,
            f"{name}_endpoint_abs_error_suvr": abs(predicted_value - target_value),
            f"{name}_change_abs_error_suvr": abs(predicted_delta - true_delta),
            f"{name}_true_delta_suvr": true_delta,
            f"{name}_prediction_delta_suvr": predicted_delta,
            f"{name}_annualized_true_delta_suvr_per_year": true_delta / max(output["delta_years"], 1e-8),
            f"{name}_annualized_prediction_delta_suvr_per_year": predicted_delta / max(output["delta_years"], 1e-8),
        })
        rates.append(output[f"{name}_annualized_true_delta_suvr_per_year"])
    output["annualized_progression_rate_suvr_per_year"] = float(np.mean(rates, dtype=np.float64))
    return output


def subject_macro(rows: list[dict[str, Any]], metrics: list[str]) -> dict[str, float | None]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["subject_id"])].append(row)
    return {
        name: finite_mean([finite_mean([float(row[name]) for row in group]) for group in groups.values()])
        for name in metrics
    }


def add_progression_groups(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    thresholds: dict[str, dict[str, float]] = {}
    for fold in range(5):
        train_groups: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            if int(row["cv_fold"]) != fold:
                train_groups[str(row["subject_id"])].append(float(row["annualized_progression_rate_suvr_per_year"]))
        subject_rates = np.asarray([np.mean(values) for values in train_groups.values()], dtype=np.float64)
        low, high = np.quantile(subject_rates, (1 / 3, 2 / 3))
        thresholds[str(fold)] = {"slow_q33": float(low), "fast_q67": float(high)}
        for row in rows:
            if int(row["cv_fold"]) != fold:
                continue
            value = float(row["annualized_progression_rate_suvr_per_year"])
            row["progression_group"] = "slow" if value <= low else "fast" if value >= high else "typical"
            row["progression_slow_q33_train_only"] = float(low)
            row["progression_fast_q67_train_only"] = float(high)
    return thresholds


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    with args.prediction_manifest.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    if not source_rows:
        raise ValueError("Prediction manifest is empty")
    expected_folds = {0, 1, 2, 3, 4}
    if {int(row["cv_fold"]) for row in source_rows} != expected_folds:
        raise ValueError("OOF manifest must contain every outer fold")
    if len({row["pair_id"] for row in source_rows}) != len(source_rows):
        raise ValueError("OOF manifest has duplicate pair IDs")
    spec = DATASETS[args.dataset]
    brain_mask = args.brain_mask or spec["brain_mask"]
    region_masks = dict(spec["regions"])
    for override in args.region_mask:
        name, separator, value = override.partition("=")
        if not separator or not value or name not in region_masks:
            raise ValueError(f"Expected --region-mask NAME=PATH for one of {', '.join(region_masks)}")
        region_masks[name] = Path(value)
    tasks = [
        (row, args.dataset, brain_mask, region_masks, args.data_range, args.stable_change_threshold)
        for row in source_rows
    ]
    if args.workers == 1:
        rows = [evaluate_one(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(evaluate_one, tasks, chunksize=1))
    thresholds = add_progression_groups(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (args.output_dir / "per_pair_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    primary = [
        "endpoint_mae_suvr", "endpoint_rmse_suvr", "endpoint_psnr_db", "endpoint_ssim3d",
        "change_mae_suvr", "change_rmse_suvr", "change_spatial_pearson_r", "change_sign_accuracy",
        "endpoint_mae_gain_vs_baseline_suvr",
    ]
    region_metrics = [
        metric for name in spec["regions"]
        for metric in (f"{name}_endpoint_abs_error_suvr", f"{name}_change_abs_error_suvr")
    ]
    by_fold = {}
    for fold in range(5):
        fold_rows = [row for row in rows if int(row["cv_fold"]) == fold]
        by_fold[str(fold)] = {
            "pairs": len(fold_rows), "subjects": len({row["subject_id"] for row in fold_rows}),
            "subject_macro_mean": subject_macro(fold_rows, primary + region_metrics),
        }
    by_progression = {}
    for group in ("slow", "typical", "fast"):
        group_rows = [row for row in rows if row["progression_group"] == group]
        by_progression[group] = {
            "pairs": len(group_rows), "subjects": len({row["subject_id"] for row in group_rows}),
            "subject_macro_mean": subject_macro(group_rows, primary + region_metrics),
        }
    summary = {
        "status": "PASS", "dataset": args.dataset,
        "semantic_progression_label": spec["progression_label"],
        "pairs": len(rows), "subjects": len({row["subject_id"] for row in rows}),
        "primary_aggregation": "subject_macro", "region_names": list(spec["regions"]),
        "progression_thresholds_train_subjects_only": thresholds,
        "subject_macro_mean": subject_macro(rows, primary + region_metrics),
        "per_fold": by_fold, "by_progression_group": by_progression,
        "prediction_manifest": str(args.prediction_manifest.resolve()),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "output_dir": str(args.output_dir), "pairs": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
