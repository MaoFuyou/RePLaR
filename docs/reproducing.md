# Reproducing the RePLaR forecasts

Run the commands from the repository root. Install PyTorch for your platform
and install the remaining Python dependencies with
`python -m pip install -r requirements.txt`. The archived experiments used
Python 3.12 and CUDA. Use a CUDA GPU for the training launchers.

## Prepared inputs

Use brain-extracted, co-registered T1-weighted MRI and tracer-specific SUVR
PET in MNI152NLin6Asym space on the same 1 mm grid. The paper uses a
182 × 218 × 182 NIfTI grid. Prepare the corresponding brain and regional
masks on that grid. The loader clips PET to 0–5 SUVR and divides by 5 before
encoding. Outputs are converted back to SUVR.

| Argument | Cohort | Ordered regional names |
| --- | --- | --- |
| `adni_tau` | ADNI AV-1451 | `braak12,braak34,braak56` |
| `aibl_pib` | AIBL PiB | `centiloidctx` |
| `oasis3_av45` | OASIS-3 AV-45 | `centiloidctx` |

Keep all scans and pairs for a participant in the same `cv_fold` (0–4).
Use one cohort per manifest. The image paths in the CSV should be absolute
paths on the machine running the code.

- `scans.csv` requires `scan_id`, `subject_id`, `cv_fold`, `pet_path`,
  `mri_path`, `age`, `sex`, and `diagnosis`.
- `pairs_adjacent.csv` and `pairs_all_forward.csv` require `pair_id`,
  `pair_kind`, `subject_id`, `cv_fold`, `baseline_pet_path`,
  `baseline_mri_path`, `followup_pet_path`, `followup_mri_path`,
  `delta_years`, `baseline_age`, `followup_age`, `sex`,
  `baseline_diagnosis`, `followup_diagnosis`, and both
  `baseline_<region>_mean_suvr` and `followup_<region>_mean_suvr` for
  each region listed above. Use a unique `pair_id` and a positive follow-up
  interval in years. Use `adjacent` for consecutive visit pairs.
- Clinical values use `F`/`M` for sex and
  `CN`/`SMC`/`EMCI`/`MCI`/`LMCI`/`AD` for diagnosis.

The model receives the baseline PET, baseline MRI, baseline age, sex,
baseline diagnosis, baseline regional SUVR, and the requested interval.
The held-out follow-up PET provides the reference image for evaluation.

## Train one fold

The launchers keep the original backbone, gated-correction, and
change-emphasis stages. The final change-emphasis stage uses
`flow_weight=0` and forecasts with the deterministic residual branch.

For AIBL and OASIS-3, the launcher also trains the fold-specific PET
autoencoder and computes latent and adjacent-pair residual statistics.

```bash
REPLAR_MANIFEST_DIR=/path/to/manifests \
REPLAR_BRAIN_MASK=/path/to/brain_mask.nii.gz \
REPLAR_CORTICAL_MASK=/path/to/cortical_mask.nii.gz \
AMYLOID_V4_GPU=0 bash scripts/run_amyloid_v4_fold_pipeline.sh aibl_pib 0
```

For ADNI, prepare the fold-specific artifacts before running the launcher.
Use `train_braakflow_autoencoder.py` with the held-out fold, then run
`compute_pet_latent_stats.py` and `audit_longitudinal_latent_residuals.py`
with the other four folds. For held-out fold 0, place the artifacts at:

- `outputs/autoencoder/adni_pet_ae_fold0_train4_test1/final.pt`
- `outputs/autoencoder/adni_pet_ae_fold0_train4_test1/latent_stats_fold0.json`
- `outputs/braakflow/adni_latent_hybrid_fold0_train4_test1/latent_residual_audit_train_adjacent.json`

The Braak mask directory uses the cohort masks named
`tpl-MNI152NLin6Asym_res-01_desc-Braak12_mask.nii.gz`,
`tpl-MNI152NLin6Asym_res-01_desc-Braak34_mask.nii.gz`, and
`tpl-MNI152NLin6Asym_res-01_desc-Braak56_mask.nii.gz`.

```bash
REPLAR_MANIFEST_DIR=/path/to/manifests \
REPLAR_BRAIN_MASK=/path/to/brain_mask.nii.gz \
REPLAR_BRAAK_MASK_DIR=/path/to/braak_masks \
BRAAKFLOW_GPU=0 bash scripts/run_adni_v4_fold_pipeline.sh 0
```

Use absolute paths for overrides. Set `REPLAR_PYTHON` if your interpreter
is available under a different command. Repeat with held-out folds 1–4.

## Export and evaluate out-of-fold predictions

Keep each fold's `config.json` and `final.pt` together under
`outputs/braakflow/<prefix>_latent_hybrid_v4_change_emphasis_fold<N>_train4_test1/`.
The prefixes are `adni`, `aibl_pib`, and `oasis3_av45`. Set
`--model-root` for relocated fold directories. In each configuration,
update `autoencoder_checkpoint`, `latent_stats`, and `residual_stats`
to valid paths. Relative paths are resolved from the fold directory.
Use the same subject-to-fold assignments as the trained models.

```bash
python scripts/export_oof_pet_predictions.py \
  --dataset adni_tau \
  --pairs-manifest /path/to/manifests/pairs_all_forward.csv \
  --output-root outputs/oof

python scripts/evaluate_oof_pet_quality_and_progression.py \
  --dataset adni_tau \
  --prediction-manifest outputs/oof/adni_tau/oof_prediction_manifest.csv \
  --brain-mask /path/to/brain_mask.nii.gz \
  --region-mask braak12=/path/to/braak12.nii.gz \
  --region-mask braak34=/path/to/braak34.nii.gz \
  --region-mask braak56=/path/to/braak56.nii.gz \
  --output-dir outputs/metrics/adni_tau
```

Export produces one predicted NIfTI and provenance row per held-out pair.
Evaluation reports masked PSNR, 3D SSIM, MAE, regional SUVR errors, and
longitudinal change metrics. PSNR and SSIM use a fixed 5 SUVR data range.
The summary reports subject-macro means. Use `--resume` with the same
inputs and checkpoints to continue an interrupted export. Start a fresh
output directory when changing models or manifests.

The cohort files, manifests, masks, and trained weights are obtained or
prepared separately. Keep participant-level artifacts in your authorized
storage.
