#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${REPLAR_PYTHON:-python3}"
TEST_FOLD="${1:?Usage: run_adni_v4_fold_pipeline.sh TEST_FOLD}"
GPU="${BRAAKFLOW_GPU:?Set BRAAKFLOW_GPU to a physical GPU index}"

case "$TEST_FOLD" in
  0) TRAIN_FOLDS="1,2,3,4" ;;
  1) TRAIN_FOLDS="0,2,3,4" ;;
  2) TRAIN_FOLDS="0,1,3,4" ;;
  3) TRAIN_FOLDS="0,1,2,4" ;;
  4) TRAIN_FOLDS="0,1,2,3" ;;
  *) echo "TEST_FOLD must be in [0,4]" >&2; exit 2 ;;
esac

MANIFEST="${REPLAR_MANIFEST_DIR:-$ROOT/prepared_data/ADNI_593/manifests/cv5_strict_pass_v1}"
BRAIN_MASK="${REPLAR_BRAIN_MASK:-$ROOT/prepared_data/ADNI_593/preprocessed_full_1mm_v1/qc_internal_holes/derived_filled_template_brain_mask.nii.gz}"
BRAAK_MASK_DIR="${REPLAR_BRAAK_MASK_DIR:-$ROOT/resources/braak_av1451_mni152nlin6asym_res01}"
AE_OUTPUT="$ROOT/outputs/autoencoder/adni_pet_ae_fold${TEST_FOLD}_train4_test1"
AE_CHECKPOINT="$AE_OUTPUT/final.pt"
LATENT_STATS="$AE_OUTPUT/latent_stats_fold${TEST_FOLD}.json"
RESIDUAL_STATS="$ROOT/outputs/braakflow/adni_latent_hybrid_fold${TEST_FOLD}_train4_test1/latent_residual_audit_train_adjacent.json"
BACKBONE_OUTPUT="$ROOT/outputs/braakflow/adni_latent_hybrid_v1_progression_scaled_fastgain_weighted_fold${TEST_FOLD}_train4_test1"
V3_OUTPUT="$ROOT/outputs/braakflow/adni_latent_hybrid_v3_gated_correction_fold${TEST_FOLD}_train4_test1"
V4_OUTPUT="$ROOT/outputs/braakflow/adni_latent_hybrid_v4_change_emphasis_fold${TEST_FOLD}_train4_test1"

cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

json_pass() {
  test -s "$1" && "$PYTHON" -c \
    'import json,sys; d=json.load(open(sys.argv[1])); raise SystemExit(0 if d.get("status")=="PASS" else 1)' \
    "$1" 2>/dev/null
}

require_file() {
  if ! test -s "$1"; then
    echo "missing required file: $1" >&2
    exit 1
  fi
}

require_file "$AE_CHECKPOINT"
require_file "$LATENT_STATS"
require_file "$RESIDUAL_STATS"
mkdir -p "$BACKBONE_OUTPUT" "$V3_OUTPUT" "$V4_OUTPUT"

echo "[$(date '+%F %T')] fold=$TEST_FOLD gpu=$GPU train_folds=$TRAIN_FOLDS stage=backbone"
if ! json_pass "$BACKBONE_OUTPUT/test_deterministic_summary.json"; then
  "$PYTHON" scripts/train_braakflow_latent_hybrid.py \
    --device cuda \
    --architecture-version core_hybrid_v1_progression_scaled \
    --train-pairs "$MANIFEST/pairs_all_forward.csv" \
    --test-pairs "$MANIFEST/pairs_all_forward.csv" \
    --brain-mask "$BRAIN_MASK" \
    --braak-mask-dir "$BRAAK_MASK_DIR" \
    --autoencoder-checkpoint "$AE_CHECKPOINT" \
    --latent-stats "$LATENT_STATS" \
    --residual-stats "$RESIDUAL_STATS" \
    --test-fold "$TEST_FOLD" \
    --train-folds "$TRAIN_FOLDS" \
    --epochs 100 \
    --deterministic-warmup-epochs 20 \
    --batch-size 1 \
    --accumulation-steps 8 \
    --workers 0 \
    --amp-dtype bfloat16 \
    --mri-base-channels 24 \
    --hybrid-base-channels 24 \
    --progression-max-scale-delta 0.5 \
    --progression-max-normalized-bias-per-year 0.25 \
    --fast-gain-loss-alpha 1.0 \
    --fast-gain-loss-threshold-suvr-per-year 0.05 \
    --fast-gain-loss-softness-suvr-per-year 0.015 \
    --fast-gain-loss-max-weight 2.0 \
    --learning-rate 0.0001 \
    --minimum-learning-rate 0.000001 \
    --warmup-epochs 5 \
    --weight-decay 0.0001 \
    --flow-weight 1.0 \
    --deterministic-latent-weight 1.0 \
    --image-weight 1.0 \
    --braak-image-weight 0.5 \
    --image-loss-every 4 \
    --braak-head-weight 0.5 \
    --uncertainty-weight 0.05 \
    --save-every 5 \
    --log-every 20 \
    --auto-resume \
    --output-dir "$BACKBONE_OUTPUT" \
    >> "$BACKBONE_OUTPUT/run.log" 2>&1
fi

require_file "$BACKBONE_OUTPUT/final.pt"
echo "[$(date '+%F %T')] fold=$TEST_FOLD gpu=$GPU stage=v3"
if ! json_pass "$V3_OUTPUT/test_deterministic_summary.json"; then
  "$PYTHON" scripts/train_braakflow_latent_hybrid.py \
    --device cuda \
    --architecture-version core_hybrid_v3_gated_correction \
    --warm-start-checkpoint "$BACKBONE_OUTPUT/final.pt" \
    --train-pairs "$MANIFEST/pairs_all_forward.csv" \
    --test-pairs "$MANIFEST/pairs_all_forward.csv" \
    --brain-mask "$BRAIN_MASK" \
    --braak-mask-dir "$BRAAK_MASK_DIR" \
    --autoencoder-checkpoint "$AE_CHECKPOINT" \
    --latent-stats "$LATENT_STATS" \
    --residual-stats "$RESIDUAL_STATS" \
    --test-fold "$TEST_FOLD" \
    --train-folds "$TRAIN_FOLDS" \
    --epochs 40 \
    --deterministic-warmup-epochs 40 \
    --freeze-backbone-epochs 15 \
    --batch-size 1 \
    --accumulation-steps 8 \
    --workers 0 \
    --amp-dtype bfloat16 \
    --mri-base-channels 24 \
    --hybrid-base-channels 24 \
    --progression-max-scale-delta 0.5 \
    --progression-max-normalized-bias-per-year 0.25 \
    --trajectory-correction-max-gate 0.35 \
    --trajectory-correction-max-scale-delta 0.25 \
    --trajectory-correction-max-normalized-bias-per-year 0.12 \
    --trajectory-correction-regularization-weight 0.1 \
    --trajectory-correction-gate-weight 0.05 \
    --trajectory-correction-stable-weight 0.25 \
    --trajectory-correction-stable-threshold-suvr-per-year 0.01 \
    --fast-gain-loss-alpha 1.0 \
    --fast-gain-loss-threshold-suvr-per-year 0.05 \
    --fast-gain-loss-softness-suvr-per-year 0.015 \
    --fast-gain-loss-max-weight 2.0 \
    --braak-calibration-weight 0.1 \
    --braak-calibration-direction-weight 0.5 \
    --braak-calibration-magnitude-weight 0.5 \
    --braak-calibration-stable-weight 0.25 \
    --braak-calibration-min-abs-rate-suvr-per-year 0.02 \
    --braak-calibration-direction-softness-suvr-per-year 0.02 \
    --braak-calibration-rate-beta-suvr-per-year 0.03 \
    --learning-rate 0.00003 \
    --minimum-learning-rate 0.000003 \
    --warmup-epochs 3 \
    --weight-decay 0.0001 \
    --flow-weight 0.0 \
    --deterministic-latent-weight 1.0 \
    --image-weight 1.0 \
    --braak-image-weight 0.5 \
    --image-loss-every 4 \
    --braak-head-weight 0.5 \
    --uncertainty-weight 0.05 \
    --save-every 5 \
    --log-every 20 \
    --auto-resume \
    --output-dir "$V3_OUTPUT" \
    >> "$V3_OUTPUT/run.log" 2>&1
fi

require_file "$V3_OUTPUT/final.pt"
echo "[$(date '+%F %T')] fold=$TEST_FOLD gpu=$GPU stage=v4"
if ! json_pass "$V4_OUTPUT/test_deterministic_summary.json"; then
  "$PYTHON" scripts/train_braakflow_latent_hybrid.py \
    --device cuda \
    --train-pairs "$MANIFEST/pairs_all_forward.csv" \
    --test-pairs "$MANIFEST/pairs_all_forward.csv" \
    --brain-mask "$BRAIN_MASK" \
    --braak-mask-dir "$BRAAK_MASK_DIR" \
    --autoencoder-checkpoint "$AE_CHECKPOINT" \
    --latent-stats "$LATENT_STATS" \
    --residual-stats "$RESIDUAL_STATS" \
    --test-fold "$TEST_FOLD" \
    --train-folds "$TRAIN_FOLDS" \
    --architecture-version core_hybrid_v3_gated_correction \
    --mri-base-channels 24 \
    --hybrid-base-channels 24 \
    --hybrid-blocks-per-level 1 \
    --flow-blocks-per-level 1 \
    --epochs 40 \
    --deterministic-warmup-epochs 40 \
    --freeze-backbone-epochs 10 \
    --learning-rate 0.00003 \
    --minimum-learning-rate 0.000003 \
    --warmup-epochs 3 \
    --flow-weight 0.0 \
    --image-loss-every 4 \
    --image-weight 1.0 \
    --braak-image-weight 1.0 \
    --braak-head-weight 0.5 \
    --braak-calibration-weight 0.15 \
    --braak-calibration-direction-weight 0.6 \
    --braak-calibration-magnitude-weight 0.4 \
    --braak-calibration-stable-weight 0.25 \
    --fast-gain-loss-alpha 1.25 \
    --fast-gain-loss-max-weight 2.5 \
    --trajectory-correction-max-gate 0.35 \
    --trajectory-correction-max-scale-delta 0.25 \
    --trajectory-correction-max-normalized-bias-per-year 0.12 \
    --trajectory-correction-regularization-weight 0.1 \
    --trajectory-correction-gate-weight 0.05 \
    --trajectory-correction-stable-weight 0.25 \
    --trajectory-correction-stable-threshold-suvr-per-year 0.01 \
    --warm-start-checkpoint "$V3_OUTPUT/final.pt" \
    --batch-size 1 \
    --accumulation-steps 8 \
    --workers 0 \
    --amp-dtype bfloat16 \
    --weight-decay 0.0001 \
    --uncertainty-weight 0.05 \
    --save-every 5 \
    --log-every 20 \
    --auto-resume \
    --output-dir "$V4_OUTPUT" \
    >> "$V4_OUTPUT/run.log" 2>&1
fi

echo "[$(date '+%F %T')] fold=$TEST_FOLD status=PASS v4_pipeline_complete"
