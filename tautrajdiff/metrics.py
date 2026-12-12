from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import nibabel as nib
import numpy as np
import torch


def _masked_flatten_numpy(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    volume = np.asarray(volume, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if volume.shape != mask.shape:
        raise ValueError(f"Volume shape {volume.shape} does not match mask shape {mask.shape}")
    values = volume[mask]
    if values.size == 0:
        raise ValueError("Mask is empty")
    if not np.isfinite(values).all():
        raise ValueError("Masked volume contains non-finite values")
    return values


def masked_ssim3d_numpy(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    data_range: float = 5.0,
    window_size: int = 7,
) -> float:
    """Local-window 3D SSIM averaged inside an eroded evaluation mask."""
    from scipy.ndimage import binary_erosion, uniform_filter

    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3")
    prediction = np.asarray(prediction, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if not (prediction.shape == target.shape == mask.shape):
        raise ValueError("Prediction, target and mask must have identical geometry")

    radius = window_size // 2
    coordinates = np.where(mask)
    if coordinates[0].size == 0:
        raise ValueError("Mask is empty")
    slices = tuple(
        slice(max(0, int(axis.min()) - radius), min(size, int(axis.max()) + radius + 1))
        for axis, size in zip(coordinates, mask.shape)
    )
    x = prediction[slices]
    y = target[slices]
    local_mask = mask[slices]
    valid_mask = binary_erosion(local_mask, iterations=radius, border_value=0)
    if not valid_mask.any():
        valid_mask = local_mask

    mean_x = uniform_filter(x, size=window_size, mode="reflect")
    mean_y = uniform_filter(y, size=window_size, mode="reflect")
    variance_x = uniform_filter(x * x, size=window_size, mode="reflect") - mean_x * mean_x
    variance_y = uniform_filter(y * y, size=window_size, mode="reflect") - mean_y * mean_y
    covariance = uniform_filter(x * y, size=window_size, mode="reflect") - mean_x * mean_y
    variance_x = np.maximum(variance_x, 0.0)
    variance_y = np.maximum(variance_y, 0.0)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2.0 * mean_x * mean_y + c1) * (2.0 * covariance + c2)
    denominator = (mean_x * mean_x + mean_y * mean_y + c1) * (variance_x + variance_y + c2)
    ssim = numerator / np.maximum(denominator, np.finfo(np.float32).eps)
    return float(np.mean(ssim[valid_mask], dtype=np.float64))


def masked_longitudinal_metrics_numpy(
    baseline: np.ndarray,
    prediction: np.ndarray,
    target: np.ndarray,
    brain_mask: np.ndarray,
    data_range: float = 5.0,
    stable_change_threshold: float = 0.05,
    compute_ssim: bool = True,
) -> Dict[str, float]:
    """Evaluate a future SUVR image and its longitudinal change inside brain."""
    if not (baseline.shape == prediction.shape == target.shape == brain_mask.shape):
        raise ValueError("All images and the brain mask must have identical geometry")
    baseline_values = _masked_flatten_numpy(baseline, brain_mask)
    prediction_values = _masked_flatten_numpy(prediction, brain_mask)
    target_values = _masked_flatten_numpy(target, brain_mask)

    endpoint_error = prediction_values - target_values
    endpoint_mse = float(np.mean(endpoint_error * endpoint_error, dtype=np.float64))
    prediction_change = prediction_values - baseline_values
    target_change = target_values - baseline_values
    change_error = prediction_change - target_change
    change_mse = float(np.mean(change_error * change_error, dtype=np.float64))

    pred_centered = prediction_change - float(prediction_change.mean(dtype=np.float64))
    target_centered = target_change - float(target_change.mean(dtype=np.float64))
    correlation_denominator = float(
        np.sqrt(
            np.sum(pred_centered * pred_centered, dtype=np.float64)
            * np.sum(target_centered * target_centered, dtype=np.float64)
        )
    )
    change_correlation = (
        float(np.sum(pred_centered * target_centered, dtype=np.float64) / correlation_denominator)
        if correlation_denominator > 1e-12
        else float("nan")
    )

    def change_class(values: np.ndarray) -> np.ndarray:
        classes = np.zeros(values.shape, dtype=np.int8)
        classes[values > stable_change_threshold] = 1
        classes[values < -stable_change_threshold] = -1
        return classes

    metrics = {
        "endpoint_mae_suvr": float(np.mean(np.abs(endpoint_error), dtype=np.float64)),
        "endpoint_rmse_suvr": float(np.sqrt(endpoint_mse)),
        "endpoint_psnr_db": float(20.0 * np.log10(data_range) - 10.0 * np.log10(max(endpoint_mse, 1e-12))),
        "change_mae_suvr": float(np.mean(np.abs(change_error), dtype=np.float64)),
        "change_rmse_suvr": float(np.sqrt(change_mse)),
        "change_spatial_pearson_r": change_correlation,
        "change_sign_accuracy": float(np.mean(change_class(prediction_change) == change_class(target_change))),
        "target_abs_change_suvr": float(np.mean(np.abs(target_change), dtype=np.float64)),
    }
    if compute_ssim:
        metrics["endpoint_ssim3d"] = masked_ssim3d_numpy(
            prediction, target, brain_mask, data_range=data_range
        )
    return metrics


def image_mae(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(prediction.float() - target.float()), dim=(1, 2, 3, 4))


def image_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((prediction.float() - target.float()).square(), dim=(1, 2, 3, 4))


def image_psnr(prediction: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    mse = image_mse(prediction, target).clamp_min(1e-12)
    return 20.0 * torch.log10(torch.tensor(data_range, device=mse.device, dtype=mse.dtype)) - 10.0 * torch.log10(mse)


def image_ssim3d_global(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    prediction = prediction.float()
    target = target.float()
    dims = (1, 2, 3, 4)
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    mu_x = prediction.mean(dim=dims)
    mu_y = target.mean(dim=dims)
    var_x = ((prediction - mu_x.view(-1, 1, 1, 1, 1)) ** 2).mean(dim=dims)
    var_y = ((target - mu_y.view(-1, 1, 1, 1, 1)) ** 2).mean(dim=dims)
    cov_xy = (
        (prediction - mu_x.view(-1, 1, 1, 1, 1)) * (target - mu_y.view(-1, 1, 1, 1, 1))
    ).mean(dim=dims)

    numerator = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    denominator = (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)
    return numerator / denominator.clamp_min(1e-12)


def batch_image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
    prediction = prediction.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    return {
        "image_mae": image_mae(prediction, target),
        "image_psnr": image_psnr(prediction, target),
        "image_ssim": image_ssim3d_global(prediction, target),
    }


def _load_mask_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        array = np.load(path)
    else:
        array = np.asanyarray(nib.load(str(path)).dataobj)
        array = np.transpose(array, (2, 1, 0))
    return (array > 0).astype(np.float32, copy=False)


def load_roi_masks(mask_path: Optional[str | Path], device: Optional[torch.device] = None) -> Optional[Dict[str, torch.Tensor]]:
    if mask_path is None:
        return None
    path = Path(mask_path)
    if not path.exists():
        raise FileNotFoundError(path)

    masks: Dict[str, torch.Tensor] = {}
    if path.is_dir():
        files = sorted(
            [
                item
                for item in path.iterdir()
                if item.suffix == ".npy" or item.name.endswith(".nii") or item.name.endswith(".nii.gz")
            ]
        )
        for file_path in files:
            name = file_path.name
            for suffix in (".nii.gz", ".nii", ".npy"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
            array = _load_mask_array(file_path)
            masks[name] = torch.from_numpy(array).view(1, 1, *array.shape)
    elif path.suffix == ".npz":
        archive = np.load(path)
        for name in sorted(archive.files):
            masks[name] = torch.from_numpy((archive[name] > 0).astype(np.float32, copy=False)).view(
                1, 1, *archive[name].shape
            )
    else:
        name = path.name
        for suffix in (".nii.gz", ".nii", ".npy"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        array = _load_mask_array(path)
        masks[name] = torch.from_numpy(array).view(1, 1, *array.shape)

    if device is not None:
        masks = {name: mask.to(device) for name, mask in masks.items()}
    return masks or None


def region_means(volume: torch.Tensor, roi_masks: Dict[str, torch.Tensor]) -> torch.Tensor:
    means = []
    volume = volume.float()
    for name in sorted(roi_masks):
        mask = roi_masks[name].to(device=volume.device, dtype=volume.dtype)
        if mask.shape[-3:] != volume.shape[-3:]:
            raise ValueError(f"ROI mask {name} shape {tuple(mask.shape[-3:])} does not match volume {tuple(volume.shape[-3:])}")
        denom = mask.sum(dim=(1, 2, 3, 4)).clamp_min(1.0)
        means.append((volume * mask).sum(dim=(1, 2, 3, 4)) / denom)
    return torch.stack(means, dim=1)


def braak_roi_metrics(
    baseline_pet: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    roi_masks: Optional[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    if not roi_masks:
        return {}

    baseline_regions = region_means(baseline_pet.clamp(0.0, 1.0), roi_masks)
    prediction_regions = region_means(prediction.clamp(0.0, 1.0), roi_masks)
    target_regions = region_means(target.clamp(0.0, 1.0), roi_masks)

    violation = torch.relu(baseline_regions - prediction_regions)
    return {
        "braak_roi_mae": torch.mean(torch.abs(prediction_regions - target_regions), dim=1),
        "braak_monotonicity_penalty": torch.mean(violation, dim=1),
        "braak_monotonicity_violation_rate": torch.mean((prediction_regions < baseline_regions).float(), dim=1),
    }


class RunningMean:
    def __init__(self) -> None:
        self.totals: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}

    def update(self, metrics: Dict[str, torch.Tensor]) -> None:
        for name, value in metrics.items():
            flat = value.detach().float().reshape(-1).cpu()
            self.totals[name] = self.totals.get(name, 0.0) + float(flat.sum())
            self.counts[name] = self.counts.get(name, 0) + int(flat.numel())

    def compute(self) -> Dict[str, float]:
        return {name: self.totals[name] / max(self.counts[name], 1) for name in sorted(self.totals)}
