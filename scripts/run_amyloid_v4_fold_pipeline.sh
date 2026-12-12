#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${REPLAR_PYTHON:-python3}"
DATASET="${1:?Usage: run_amyloid_v4_fold_pipeline.sh DATASET TEST_FOLD}"
TEST_FOLD="${2:?Usage: run_amyloid_v4_fold_pipeline.sh DATASET TEST_FOLD}"
GPU="${AMYLOID_V4_GPU:?Set AMYLOID_V4_GPU to a physical GPU index}"

case "$TEST_FOLD" in
  0) TRAIN_FOLDS="1,2,3,4" ;;
  1) TRAIN_FOLDS="0,2,3,4" ;;
  2) TRAIN_FOLDS="0,1,3,4" ;;
  3) TRAIN_FOLDS="0,1,2,4" ;;
  4) TRAIN_FOLDS="0,1,2,3" ;;
  *) echo "TEST_FOLD must be in [0,4]" >&2; exit 2 ;;
esac

case "$DATASET" in
  aibl_pib)
    MANIFEST="${REPLAR_MANIFEST_DIR:-$ROOT/prepared_data/AIBL_P1P2/manifests/cv5_pib_strict_pass_v1}"
    PREFIX="aibl_pib"
    ;;
  oasis3_av45)
    MANIFEST="${REPLAR_MANIFEST_DIR:-$ROOT/prepared_data/OASIS3_AV45/manifests/cv5_av45_strict_pass_v1}"
    PREFIX="oasis3_av45"
    ;;
  *) echo "DATASET must be aibl_pib or oasis3_av45" >&2; exit 2 ;;
esac

BRAIN_MASK="${REPLAR_BRAIN_MASK:-$ROOT/resources/mni152nlin6asym/tpl-MNI152NLin6Asym_res-01_desc-brain_mask.nii.gz}"
CTX_MASK="${REPLAR_CORTICAL_MASK:-$ROOT/resources/centiloid_mni152nlin6asym_res01/tpl-MNI152NLin6Asym_res-01_desc-CentiloidCorticalTarget_mask.nii.gz}"
AE_OUTPUT="$ROOT/outputs/autoencoder/${PREFIX}_pet_ae_fold${TEST_FOLD}_train4_test1"
AE_CHECKPOINT="$AE_OUTPUT/final.pt"
LATENT_STATS="$AE_OUTPUT/latent_stats_fold${TEST_FOLD}.json"
RESIDUAL_ROOT="$ROOT/outputs/braakflow/${PREFIX}_latent_flow_fold${TEST_FOLD}_train4_test1"
RESIDUAL_STATS="$RESIDUAL_ROOT/latent_residual_audit_train_adjacent.json"
BACKBONE_OUTPUT="$ROOT/outputs/braakflow/${PREFIX}_latent_hybrid_v1_progression_scaled_fastgain_weighted_fold${TEST_FOLD}_train4_test1"
V3_OUTPUT="$ROOT/outputs/braakflow/${PREFIX}_latent_hybrid_v3_gated_correction_fold${TEST_FOLD}_train4_test1"
V4_OUTPUT="$ROOT/outputs/braakflow/${PREFIX}_latent_hybrid_v4_change_emphasis_fold${TEST_FOLD}_train4_test1"
BASELINE_SUMMARY="$ROOT/outputs/baselines/${PREFIX}_cv5_baseline_copy/summary.json"

mkdir -p "$AE_OUTPUT/full_volume_test" "$RESIDUAL_ROOT" "$BACKBONE_OUTPUT" "$V3_OUTPUT" "$V4_OUTPUT"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

json_pass() {
  test -s "$1" && "$PYTHON" -c \
    'import json,sys; d=json.load(open(sys.argv[1])); raise SystemExit(0 if d.get("status")=="PASS" else 1)' \
    "$1" 2>/dev/null
}

ae_complete() {
  test -s "$AE_CHECKPOINT" && test -s "$AE_OUTPUT/test_metrics.json" && \
  "$PYTHON" -c \
    'import json,sys; d=json.load(open(sys.argv[1])); f=int(sys.argv[2]); expected=[x for x in range(5) if x!=f]; raise SystemExit(0 if d.get("test_fold")==f and d.get("train_folds")==expected else 1)' \
    "$AE_OUTPUT/config.json" "$TEST_FOLD" 2>/dev/null
}

echo "[$(date '+%F %T')] dataset=$DATASET fold=$TEST_FOLD gpu=$GPU stage=autoencoder"
if ! ae_complete; then
  "$PYTHON" scripts/train_braakflow_autoencoder.py \
    --device cuda \
    --scans-csv "$MANIFEST/scans.csv" \
    --brain-mask "$BRAIN_MASK" \
    --test-fold "$TEST_FOLD" \
    --epochs 100 \
    --batch-size 1 \
    --accumulation-steps 8 \
    --workers 4 \
    --patch-size 128,128,128 \
    --learning-rate 0.0001 \
    --minimum-learning-rate 0.000001 \
    --warmup-epochs 5 \
    --kl-weight 0.000001 \
    --ssim-weight 0.1 \
    --save-every 1 \
    --log-every 50 \
    --auto-resume \
    --output-dir "$AE_OUTPUT" \
    >> "$AE_OUTPUT/train.log" 2>&1
fi

echo "[$(date '+%F %T')] dataset=$DATASET fold=$TEST_FOLD stage=autoencoder_full_volume_test"
if ! json_pass "$AE_OUTPUT/full_volume_test/summary.json"; then
  "$PYTHON" scripts/evaluate_pet_autoencoder_full_volume.py \
    --device cuda \
    --scans-csv "$MANIFEST/scans.csv" \
    --checkpoint "$AE_CHECKPOINT" \
    --brain-mask "$BRAIN_MASK" \
    --test-fold "$TEST_FOLD" \
    --region-names centiloidctx \
    --region-mask "centiloidctx=$CTX_MASK" \
    --resume \
    --log-every 10 \
    --output-dir "$AE_OUTPUT/full_volume_test" \
    >> "$AE_OUTPUT/full_volume_test.log" 2>&1
fi

echo "[$(date '+%F %T')] dataset=$DATASET fold=$TEST_FOLD stage=latent_stats"
if ! json_pass "$LATENT_STATS"; then
  "$PYTHON" scripts/compute_pet_latent_stats.py \
    --device cuda \
    --scans-csv "$MANIFEST/scans.csv" \
    --checkpoint "$AE_CHECKPOINT" \
    --brain-mask "$BRAIN_MASK" \
    --train-folds "$TRAIN_FOLDS" \
    --resume \
    --save-every 10 \
    --log-every 10 \
    --output "$LATENT_STATS" \
    >> "$AE_OUTPUT/latent_stats_fold${TEST_FOLD}.log" 2>&1
fi

echo "[$(date '+%F %T')] dataset=$DATASET fold=$TEST_FOLD stage=residual_audit"
if ! json_pass "$RESIDUAL_STATS"; then
  "$PYTHON" scripts/audit_longitudinal_latent_residuals.py \
    --device cuda \
    --pairs-csv "$MANIFEST/pairs_adjacent.csv" \
    --checkpoint "$AE_CHECKPOINT" \
    --latent-stats "$LATENT_STATS" \
    --brain-mask "$BRAIN_MASK" \
    --train-folds "$TRAIN_FOLDS" \
    --region-names centiloidctx \
    --amp-dtype float16 \
    --resume \
    --save-every 10 \
    --log-every 10 \
    --output "$RESIDUAL_STATS" \
    >> "$RESIDUAL_ROOT/latent_residual_audit_train_adjacent.log" 2>&1
fi

COMMON_ARGS=(
  --device cuda
  --train-pairs "$MANIFEST/pairs_all_forward.csv"
  --test-pairs "$MANIFEST/pairs_all_forward.csv"
  --autoencoder-checkpoint "$AE_CHECKPOINT"
  --latent-stats "$LATENT_STATS"
  --residual-stats "$RESIDUAL_STATS"
  --brain-mask "$BRAIN_MASK"
  --test-fold "$TEST_FOLD"
  --train-folds "$TRAIN_FOLDS"
  --region-names centiloidctx
  --region-mask "centiloidctx=$CTX_MASK"
  --baseline-summary "$BASELINE_SUMMARY"
  --batch-size 1
  --accumulation-steps 8
  --workers 0
  --amp-dtype bfloat16
  --mri-base-channels 24
  --hybrid-base-channels 24
  --progression-max-scale-delta 0.5
  --progression-max-normalized-bias-per-year 0.25
  --image-loss-every 4
  --deterministic-latent-weight 1.0
  --image-weight 1.0
  --braak-head-weight 0.5
  --uncertainty-weight 0.05
  --save-every 5
  --log-every 20
  --auto-resume
)

echo "[$(date '+%F %T')] dataset=$DATASET fold=$TEST_FOLD stage=progression_backbone"
if ! json_pass "$BACKBONE_OUTPUT/test_deterministic_summary.json"; then
  "$PYTHON" scripts/train_braakflow_latent_hybrid.py \
    "${COMMON_ARGS[@]}" \
    --architecture-version core_hybrid_v1_progression_scaled \
    --epochs 100 \
    --deterministic-warmup-epochs 20 \
    --fast-gain-loss-alpha 1.0 \
    --fast-gain-loss-threshold-suvr-per-year 0.05 \
    --fast-gain-loss-softness-suvr-per-year 0.015 \
    --fast-gain-loss-max-weight 2.0 \
    --learning-rate 0.0001 \
    --minimum-learning-rate 0.000001 \
    --warmup-epochs 5 \
    --weight-decay 0.0001 \
    --flow-weight 1.0 \
    --braak-image-weight 0.5 \
    --output-dir "$BACKBONE_OUTPUT" \
    >> "$BACKBONE_OUTPUT/run.log" 2>&1
fi

echo "[$(date '+%F %T')] dataset=$DATASET fold=$TEST_FOLD stage=gated_v3"
if ! json_pass "$V3_OUTPUT/test_deterministic_summary.json"; then
  "$PYTHON" scripts/train_braakflow_latent_hybrid.py \
    "${COMMON_ARGS[@]}" \
    --architecture-version core_hybrid_v3_gated_correction \
    --warm-start-checkpoint "$BACKBONE_OUTPUT/final.pt" \
    --epochs 40 \
    --deterministic-warmup-epochs 40 \
    --freeze-backbone-epochs 15 \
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
    --learning-rate 0.00003 \
    --minimum-learning-rate 0.000003 \
    --warmup-epochs 3 \
    --weight-decay 0.0001 \
    --flow-weight 0.0 \
    --braak-image-weight 0.5 \
    --output-dir "$V3_OUTPUT" \
    >> "$V3_OUTPUT/run.log" 2>&1
fi

echo "[$(date '+%F %T')] dataset=$DATASET fold=$TEST_FOLD stage=change_emphasis_v4"
if ! json_pass "$V4_OUTPUT/test_deterministic_summary.json"; then
  "$PYTHON" scripts/train_braakflow_latent_hybrid.py \
    "${COMMON_ARGS[@]}" \
    --architecture-version core_hybrid_v3_gated_correction \
    --warm-start-checkpoint "$V3_OUTPUT/final.pt" \
    --epochs 40 \
    --deterministic-warmup-epochs 40 \
    --freeze-backbone-epochs 10 \
    --trajectory-correction-max-gate 0.35 \
    --trajectory-correction-max-scale-delta 0.25 \
    --trajectory-correction-max-normalized-bias-per-year 0.12 \
    --trajectory-correction-regularization-weight 0.1 \
    --trajectory-correction-gate-weight 0.05 \
    --trajectory-correction-stable-weight 0.25 \
    --trajectory-correction-stable-threshold-suvr-per-year 0.01 \
    --fast-gain-loss-alpha 1.25 \
    --fast-gain-loss-max-weight 2.5 \
    --braak-calibration-weight 0.15 \
    --braak-calibration-direction-weight 0.6 \
    --braak-calibration-magnitude-weight 0.4 \
    --braak-calibration-stable-weight 0.25 \
    --learning-rate 0.00003 \
    --minimum-learning-rate 0.000003 \
    --warmup-epochs 3 \
    --weight-decay 0.0001 \
    --flow-weight 0.0 \
    --braak-image-weight 1.0 \
    --output-dir "$V4_OUTPUT" \
    >> "$V4_OUTPUT/run.log" 2>&1
fi

echo "[$(date '+%F %T')] dataset=$DATASET fold=$TEST_FOLD status=PASS v4_pipeline_complete"
