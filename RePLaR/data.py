from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


SEX_TO_ID = {"F": 0, "M": 1}
DX_TO_ID = {"CN": 0, "SMC": 1, "EMCI": 2, "MCI": 3, "LMCI": 4, "AD": 5}


def _robust_minmax(volume: np.ndarray, foreground_mask: np.ndarray, upper_percentile: float) -> np.ndarray:
    foreground = volume[foreground_mask]
    if foreground.size == 0:
        return np.zeros_like(volume, dtype=np.float32)

    lo = float(np.percentile(foreground, 1.0))
    hi = float(np.percentile(foreground, upper_percentile))
    if hi - lo < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)

    volume = np.clip((volume - lo) / (hi - lo), 0.0, 1.0)
    return volume.astype(np.float32, copy=False)


def normalize_pet(volume: np.ndarray, upper_percentile: float = 99.5) -> np.ndarray:
    volume = np.nan_to_num(volume.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    volume = np.maximum(volume, 0.0)
    foreground = volume > 0
    if foreground.sum() == 0:
        return np.zeros_like(volume, dtype=np.float32)

    hi = float(np.percentile(volume[foreground], upper_percentile))
    if hi < 1e-8:
        return np.zeros_like(volume, dtype=np.float32)
    return np.clip(volume / hi, 0.0, 1.0).astype(np.float32, copy=False)


def normalize_pet_suvr(volume: np.ndarray, clip_max: float = 5.0) -> np.ndarray:
    """Apply a cohort-independent transform while preserving the SUVR scale.

    Longitudinal PET must not be normalized by a different percentile for every
    scan because that removes real between-visit SUVR changes.  The fixed scale
    below is invertible below ``clip_max``: ``SUVR = tensor * clip_max``.
    ``clip_max`` is a configuration value and must stay fixed across all folds.
    """
    if clip_max <= 0:
        raise ValueError("clip_max must be positive")
    volume = np.nan_to_num(volume.astype(np.float32, copy=False), nan=0.0, posinf=clip_max, neginf=0.0)
    return np.clip(volume, 0.0, clip_max).astype(np.float32, copy=False) / float(clip_max)


def normalize_mri(volume: np.ndarray, upper_percentile: float = 99.5) -> np.ndarray:
    volume = np.nan_to_num(volume.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    foreground = volume > 0
    return _robust_minmax(volume, foreground, upper_percentile)


def load_nifti_tensor(
    path: str | Path,
    normalize: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    channel_first_dhw: bool = True,
) -> torch.Tensor:
    image = nib.load(str(path))
    volume = np.asanyarray(image.dataobj).astype(np.float32, copy=False)
    if normalize is not None:
        volume = normalize(volume)

    if channel_first_dhw:
        # NIfTI arrays load as X,Y,Z. PyTorch Conv3d convention is C,D,H,W.
        volume = np.transpose(volume, (2, 1, 0))
    volume = np.expand_dims(volume, axis=0)
    return torch.from_numpy(np.ascontiguousarray(volume))


@dataclass(frozen=True)
class TauTrajScan:
    scan_id: str
    subject_id: str
    image_uid: str
    split: str
    pet_path: str
    mri_path: str
    age: float
    sex: str
    diagnosis: str
    ptau217: float
    ptau217_is_floor: bool


@dataclass(frozen=True)
class TauTrajPair:
    pair_id: str
    subject_id: str
    split: str
    baseline_pet_path: str
    baseline_mri_path: str
    followup_pet_path: str
    followup_mri_path: str
    delta_years: float
    age: float
    followup_age: float
    sex: str
    diagnosis: str
    ptau217: float
    ptau217_is_floor: bool


class TauTrajScanDataset(Dataset):
    """Single-timepoint scan dataset for shared MRI/PET autoencoder training."""

    def __init__(
        self,
        scans_csv: str | Path,
        modalities: Sequence[str] = ("pet", "mri"),
        pet_normalizer: Callable[[np.ndarray], np.ndarray] = normalize_pet,
        mri_normalizer: Callable[[np.ndarray], np.ndarray] = normalize_mri,
    ) -> None:
        self.scans_csv = Path(scans_csv)
        self.pet_normalizer = pet_normalizer
        self.mri_normalizer = mri_normalizer
        rows = [TauTrajScan(**self._coerce_row(row)) for row in self._read_rows(self.scans_csv)]

        normalized_modalities = tuple(mod.lower() for mod in modalities)
        invalid = set(normalized_modalities).difference({"pet", "mri"})
        if invalid:
            raise ValueError(f"Unsupported modalities: {sorted(invalid)}")

        self.records: list[tuple[TauTrajScan, str]] = []
        for row in rows:
            for modality in normalized_modalities:
                self.records.append((row, modality))

    @staticmethod
    def _read_rows(path: Path) -> list[dict[str, str]]:
        with path.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _coerce_row(row: dict[str, str]) -> dict[str, Any]:
        return {
            "scan_id": row["scan_id"],
            "subject_id": row["subject_id"],
            "image_uid": row["image_uid"],
            "split": row["split"],
            "pet_path": row["pet_path"],
            "mri_path": row["mri_path"],
            "age": float(row["age"]),
            "sex": row["sex"],
            "diagnosis": row["diagnosis"],
            "ptau217": float(row["ptau217"]),
            "ptau217_is_floor": row["ptau217_is_floor"].lower() == "true",
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record, modality = self.records[index]
        if modality == "pet":
            image = load_nifti_tensor(record.pet_path, self.pet_normalizer)
            path = record.pet_path
        else:
            image = load_nifti_tensor(record.mri_path, self.mri_normalizer)
            path = record.mri_path

        return {
            "scan_id": record.scan_id,
            "subject_id": record.subject_id,
            "image_uid": record.image_uid,
            "split": record.split,
            "modality": modality,
            "image_path": path,
            "image": image,
            "age": torch.tensor(record.age, dtype=torch.float32),
            "sex": torch.tensor(SEX_TO_ID[record.sex], dtype=torch.long),
            "diagnosis": torch.tensor(DX_TO_ID[record.diagnosis], dtype=torch.long),
            "ptau217": torch.tensor(record.ptau217, dtype=torch.float32),
            "ptau217_is_floor": torch.tensor(record.ptau217_is_floor, dtype=torch.bool),
        }


class TauTrajPairDataset(Dataset):
    """Longitudinal tau PET pair dataset.

    Each item returns normalized baseline/follow-up PET and MRI tensors in
    C,D,H,W order, plus scalar clinical conditions.
    """

    def __init__(
        self,
        pairs_csv: str | Path,
        load_images: bool = True,
        pet_normalizer: Callable[[np.ndarray], np.ndarray] = normalize_pet,
        mri_normalizer: Callable[[np.ndarray], np.ndarray] = normalize_mri,
    ) -> None:
        self.pairs_csv = Path(pairs_csv)
        self.load_images = load_images
        self.pet_normalizer = pet_normalizer
        self.mri_normalizer = mri_normalizer
        self.records = [TauTrajPair(**self._coerce_row(row)) for row in self._read_rows(self.pairs_csv)]

    @staticmethod
    def _read_rows(path: Path) -> list[dict[str, str]]:
        with path.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _coerce_row(row: dict[str, str]) -> dict[str, Any]:
        return {
            "pair_id": row["pair_id"],
            "subject_id": row["subject_id"],
            "split": row["split"],
            "baseline_pet_path": row["baseline_pet_path"],
            "baseline_mri_path": row["baseline_mri_path"],
            "followup_pet_path": row["followup_pet_path"],
            "followup_mri_path": row["followup_mri_path"],
            "delta_years": float(row["delta_years"]),
            "age": float(row["baseline_age"]),
            "followup_age": float(row["followup_age"]),
            "sex": row["sex"],
            "diagnosis": row["diagnosis"],
            "ptau217": float(row["ptau217"]),
            "ptau217_is_floor": row["ptau217_is_floor"].lower() == "true",
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        item: Dict[str, Any] = {
            "pair_id": record.pair_id,
            "subject_id": record.subject_id,
            "split": record.split,
            "baseline_pet_path": record.baseline_pet_path,
            "baseline_mri_path": record.baseline_mri_path,
            "followup_pet_path": record.followup_pet_path,
            "followup_mri_path": record.followup_mri_path,
            "delta_years": torch.tensor(record.delta_years, dtype=torch.float32),
            "age": torch.tensor(record.age, dtype=torch.float32),
            "followup_age": torch.tensor(record.followup_age, dtype=torch.float32),
            "sex": torch.tensor(SEX_TO_ID[record.sex], dtype=torch.long),
            "diagnosis": torch.tensor(DX_TO_ID[record.diagnosis], dtype=torch.long),
            "ptau217": torch.tensor(record.ptau217, dtype=torch.float32),
            "ptau217_is_floor": torch.tensor(record.ptau217_is_floor, dtype=torch.bool),
        }
        if not self.load_images:
            return item

        item.update(
            {
                "baseline_pet": load_nifti_tensor(record.baseline_pet_path, self.pet_normalizer),
                "baseline_mri": load_nifti_tensor(record.baseline_mri_path, self.mri_normalizer),
                "followup_pet": load_nifti_tensor(record.followup_pet_path, self.pet_normalizer),
                "followup_mri": load_nifti_tensor(record.followup_mri_path, self.mri_normalizer),
            }
        )
        return item


@dataclass(frozen=True)
class ADNIStrictLongitudinalPair:
    pair_id: str
    pair_kind: str
    subject_id: str
    cv_fold: int
    baseline_pet_path: str
    baseline_mri_path: str
    followup_pet_path: str
    followup_mri_path: str
    delta_years: float
    baseline_age: float
    followup_age: float
    sex: str
    baseline_diagnosis: str
    followup_diagnosis: str
    baseline_braak: tuple[float, float, float]
    followup_braak: tuple[float, float, float]


class ADNIStrictLongitudinalDataset(Dataset):
    """ADNI strict-PASS longitudinal pairs with subject-level CV5 selection.

    Images retain the native 1 mm MNI152NLin6Asym geometry.  ``patch_size``
    performs a same-location crop across all images and never resizes a volume.
    For outer fold ``k``, pass ``include_folds=(k,)`` for the untouched test set;
    choose training/validation subjects only from the other four folds.
    """

    BRAAK_NAMES = ("braak12", "braak34", "braak56")

    def __init__(
        self,
        pairs_csv: str | Path,
        include_folds: Optional[Sequence[int]] = None,
        exclude_folds: Optional[Sequence[int]] = None,
        include_subjects: Optional[Sequence[str]] = None,
        exclude_subjects: Optional[Sequence[str]] = None,
        load_images: bool = True,
        load_followup_mri: bool = False,
        pet_clip_suvr: float = 5.0,
        patch_size: Optional[Sequence[int]] = None,
        random_patch: bool = True,
        region_names: Sequence[str] = BRAAK_NAMES,
    ) -> None:
        self.pairs_csv = Path(pairs_csv)
        self.load_images = load_images
        self.load_followup_mri = load_followup_mri
        self.pet_clip_suvr = float(pet_clip_suvr)
        self.patch_size = tuple(int(v) for v in patch_size) if patch_size is not None else None
        self.random_patch = random_patch
        self.region_names = tuple(str(name).strip() for name in region_names)
        if not self.region_names or any(not name for name in self.region_names):
            raise ValueError("region_names must contain at least one non-empty name")

        if self.patch_size is not None and (len(self.patch_size) != 3 or min(self.patch_size) <= 0):
            raise ValueError("patch_size must contain three positive D,H,W values")

        included = None if include_folds is None else {int(v) for v in include_folds}
        excluded = set() if exclude_folds is None else {int(v) for v in exclude_folds}
        included_subjects = None if include_subjects is None else set(include_subjects)
        excluded_subjects = set() if exclude_subjects is None else set(exclude_subjects)
        if included is not None and included.intersection(excluded):
            raise ValueError("include_folds and exclude_folds must not overlap")
        invalid = (included or set()).union(excluded).difference(range(5))
        if invalid:
            raise ValueError(f"CV folds must be in [0, 4], got {sorted(invalid)}")

        with self.pairs_csv.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        records = [self._coerce_row(row) for row in rows]
        self.records = [
            record
            for record in records
            if (included is None or record.cv_fold in included) and record.cv_fold not in excluded
            and (included_subjects is None or record.subject_id in included_subjects)
            and record.subject_id not in excluded_subjects
        ]

    def _coerce_row(self, row: dict[str, str]) -> ADNIStrictLongitudinalPair:
        return ADNIStrictLongitudinalPair(
            pair_id=row["pair_id"],
            pair_kind=row["pair_kind"],
            subject_id=row["subject_id"],
            cv_fold=int(row["cv_fold"]),
            baseline_pet_path=row["baseline_pet_path"],
            baseline_mri_path=row["baseline_mri_path"],
            followup_pet_path=row["followup_pet_path"],
            followup_mri_path=row["followup_mri_path"],
            delta_years=float(row["delta_years"]),
            baseline_age=float(row["baseline_age"]),
            followup_age=float(row["followup_age"]),
            sex=row["sex"],
            baseline_diagnosis=row["baseline_diagnosis"],
            followup_diagnosis=row["followup_diagnosis"],
            baseline_braak=tuple(
                float(row[f"baseline_{name}_mean_suvr"]) for name in self.region_names
            ),
            followup_braak=tuple(
                float(row[f"followup_{name}_mean_suvr"]) for name in self.region_names
            ),
        )

    def __len__(self) -> int:
        return len(self.records)

    def _pet_normalizer(self, volume: np.ndarray) -> np.ndarray:
        return normalize_pet_suvr(volume, clip_max=self.pet_clip_suvr)

    def _crop_together(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.patch_size is None:
            return tensors
        shape = tensors["baseline_pet"].shape[-3:]
        if any(patch > size for patch, size in zip(self.patch_size, shape)):
            raise ValueError(f"patch_size {self.patch_size} exceeds image shape {tuple(shape)}")

        if self.random_patch:
            starts = [int(torch.randint(0, size - patch + 1, ()).item()) for patch, size in zip(self.patch_size, shape)]
        else:
            starts = [(size - patch) // 2 for patch, size in zip(self.patch_size, shape)]
        slices = tuple(slice(start, start + patch) for start, patch in zip(starts, self.patch_size))

        output: dict[str, torch.Tensor] = {}
        for name, tensor in tensors.items():
            if tensor.shape[-3:] != shape:
                raise ValueError(f"Geometry mismatch: {name} has {tensor.shape[-3:]}, expected {shape}")
            output[name] = tensor[(..., *slices)]
        return output

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        baseline_braak = torch.tensor(record.baseline_braak, dtype=torch.float32)
        followup_braak = torch.tensor(record.followup_braak, dtype=torch.float32)
        item: Dict[str, Any] = {
            "pair_id": record.pair_id,
            "pair_kind": record.pair_kind,
            "subject_id": record.subject_id,
            "cv_fold": torch.tensor(record.cv_fold, dtype=torch.long),
            "baseline_pet_path": record.baseline_pet_path,
            "baseline_mri_path": record.baseline_mri_path,
            "followup_pet_path": record.followup_pet_path,
            "followup_mri_path": record.followup_mri_path,
            "delta_years": torch.tensor(record.delta_years, dtype=torch.float32),
            "baseline_age": torch.tensor(record.baseline_age, dtype=torch.float32),
            "followup_age": torch.tensor(record.followup_age, dtype=torch.float32),
            "sex": torch.tensor(SEX_TO_ID[record.sex], dtype=torch.long),
            "baseline_diagnosis": torch.tensor(DX_TO_ID[record.baseline_diagnosis], dtype=torch.long),
            "followup_diagnosis": torch.tensor(DX_TO_ID[record.followup_diagnosis], dtype=torch.long),
            "baseline_braak_suvr": baseline_braak,
            "followup_braak_suvr": followup_braak,
            "delta_braak_suvr": followup_braak - baseline_braak,
            "braak_names": self.region_names,
            "pet_clip_suvr": torch.tensor(self.pet_clip_suvr, dtype=torch.float32),
        }
        if not self.load_images:
            return item

        tensors = {
            "baseline_pet": load_nifti_tensor(record.baseline_pet_path, self._pet_normalizer),
            "baseline_mri": load_nifti_tensor(record.baseline_mri_path, normalize_mri),
            "followup_pet": load_nifti_tensor(record.followup_pet_path, self._pet_normalizer),
        }
        if self.load_followup_mri:
            tensors["followup_mri"] = load_nifti_tensor(record.followup_mri_path, normalize_mri)
        item.update(self._crop_together(tensors))
        return item


@dataclass(frozen=True)
class ADNIStrictScan:
    scan_id: str
    subject_id: str
    cv_fold: int
    pet_path: str
    mri_path: str
    age: float
    sex: str
    diagnosis: str
    braak_suvr: tuple[float, float, float]


class ADNIStrictScanDataset(Dataset):
    """Strict-PASS single scans for fold-safe PET or MRI representation learning."""

    def __init__(
        self,
        scans_csv: str | Path,
        modality: str = "pet",
        include_folds: Optional[Sequence[int]] = None,
        exclude_folds: Optional[Sequence[int]] = None,
        pet_clip_suvr: float = 5.0,
        patch_size: Optional[Sequence[int]] = None,
        random_patch: bool = True,
        brain_mask_path: Optional[str | Path] = None,
    ) -> None:
        self.scans_csv = Path(scans_csv)
        self.modality = modality.lower()
        if self.modality not in {"pet", "mri"}:
            raise ValueError("modality must be 'pet' or 'mri'")
        self.pet_clip_suvr = float(pet_clip_suvr)
        self.patch_size = tuple(int(value) for value in patch_size) if patch_size is not None else None
        self.random_patch = random_patch
        self.brain_mask_path = None if brain_mask_path is None else Path(brain_mask_path)
        self._brain_mask: Optional[torch.Tensor] = None
        self._brain_coordinates: Optional[torch.Tensor] = None
        if self.patch_size is not None and (len(self.patch_size) != 3 or min(self.patch_size) <= 0):
            raise ValueError("patch_size must contain three positive D,H,W values")

        included = None if include_folds is None else {int(value) for value in include_folds}
        excluded = set() if exclude_folds is None else {int(value) for value in exclude_folds}
        if included is not None and included.intersection(excluded):
            raise ValueError("include_folds and exclude_folds must not overlap")
        invalid = (included or set()).union(excluded).difference(range(5))
        if invalid:
            raise ValueError(f"CV folds must be in [0, 4], got {sorted(invalid)}")

        with self.scans_csv.open("r", newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        records = [self._coerce_row(row) for row in rows]
        self.records = [
            record
            for record in records
            if (included is None or record.cv_fold in included) and record.cv_fold not in excluded
        ]

    @staticmethod
    def _coerce_row(row: dict[str, str]) -> ADNIStrictScan:
        return ADNIStrictScan(
            scan_id=row["scan_id"],
            subject_id=row["subject_id"],
            cv_fold=int(row["cv_fold"]),
            pet_path=row["pet_path"],
            mri_path=row["mri_path"],
            age=float(row["age"]),
            sex=row["sex"],
            diagnosis=row["diagnosis"],
            braak_suvr=tuple(
                float(row.get(f"braak{stage}_mean_suvr", "nan")) for stage in (12, 34, 56)
            ),
        )

    def __len__(self) -> int:
        return len(self.records)

    def _get_brain_mask(self) -> Optional[torch.Tensor]:
        if self.brain_mask_path is None:
            return None
        if self._brain_mask is None:
            self._brain_mask = load_nifti_tensor(self.brain_mask_path, normalize=None).gt(0).float()
            if self.random_patch:
                coordinates = np.argwhere(self._brain_mask[0].numpy() > 0).astype(np.int16, copy=False)
                self._brain_coordinates = torch.from_numpy(coordinates)
        return self._brain_mask

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        if self.modality == "pet":
            normalizer = lambda volume: normalize_pet_suvr(volume, self.pet_clip_suvr)
            image_path = record.pet_path
        else:
            normalizer = normalize_mri
            image_path = record.mri_path
        tensors = {"image": load_nifti_tensor(image_path, normalizer)}
        brain_mask = self._get_brain_mask()
        if brain_mask is not None:
            tensors["brain_mask"] = brain_mask

        if self.patch_size is not None:
            shape = tensors["image"].shape[-3:]
            if any(patch > size for patch, size in zip(self.patch_size, shape)):
                raise ValueError(f"patch_size {self.patch_size} exceeds image shape {tuple(shape)}")
            if self.random_patch:
                if "brain_mask" in tensors and bool(tensors["brain_mask"].any()):
                    if self._brain_coordinates is None:
                        raise RuntimeError("Brain coordinates were not initialized")
                    center = self._brain_coordinates[
                        int(torch.randint(0, len(self._brain_coordinates), ()).item())
                    ]
                    starts = []
                    for coordinate, patch, size in zip(center.tolist(), self.patch_size, shape):
                        lower = max(0, coordinate - patch + 1)
                        upper = min(coordinate, size - patch)
                        starts.append(int(torch.randint(lower, upper + 1, ()).item()))
                else:
                    starts = [
                        int(torch.randint(0, size - patch + 1, ()).item())
                        for patch, size in zip(self.patch_size, shape)
                    ]
            else:
                starts = [(size - patch) // 2 for patch, size in zip(self.patch_size, shape)]
            slices = tuple(slice(start, start + patch) for start, patch in zip(starts, self.patch_size))
            tensors = {name: tensor[(..., *slices)] for name, tensor in tensors.items()}

        return {
            "scan_id": record.scan_id,
            "subject_id": record.subject_id,
            "cv_fold": torch.tensor(record.cv_fold, dtype=torch.long),
            "modality": self.modality,
            "image_path": image_path,
            "image": tensors["image"],
            "brain_mask": tensors.get("brain_mask", torch.ones_like(tensors["image"])),
            "age": torch.tensor(record.age, dtype=torch.float32),
            "sex": torch.tensor(SEX_TO_ID[record.sex], dtype=torch.long),
            "diagnosis": torch.tensor(DX_TO_ID[record.diagnosis], dtype=torch.long),
            "braak_suvr": torch.tensor(record.braak_suvr, dtype=torch.float32),
            "pet_clip_suvr": torch.tensor(self.pet_clip_suvr, dtype=torch.float32),
        }
