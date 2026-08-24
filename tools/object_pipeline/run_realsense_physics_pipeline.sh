#!/usr/bin/env bash
set -euo pipefail

PHASE="${1:-help}"
GPU="${GPU:-0}"
RESUME="${RESUME:-0}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

DATASET_ROOT="datasets/BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"
YOLO_CFG="configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv33_realsense_physics_train45k_val5k_bs32.py"
GDRN_CFG="configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_realsense_physics_45k_authors40e.py"
GDRN_OUT="output/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_realsense_physics_45k_authors40e"
LOG_DIR="logs/realsense_physics_pipeline"
mkdir -p "$LOG_DIR"

run_logged() {
  local name="$1"
  shift
  "$@" 2>&1 | tee -a "$LOG_DIR/${name}.log"
  local status=${PIPESTATUS[0]}
  if (( status != 0 )); then
    return "$status"
  fi
}

case "$PHASE" in
  prepare-models)
    run_logged prepare_orange python tools/object_pipeline/prepare_extra_gdrn_models.py \
      --models-dir datasets/BOP_DATASETS/ycbv_orange_centered/models --obj-ids 22
    run_logged prepare_extra python tools/object_pipeline/prepare_extra_gdrn_models.py \
      --models-dir datasets/BOP_DATASETS/ycbv_extra_objects/models --obj-ids 23,24,25,26
    run_logged prepare_fruit python tools/object_pipeline/prepare_extra_gdrn_models.py \
      --models-dir datasets/BOP_DATASETS/ycbv_fruit_objects/models --obj-ids 27,28,29,30,31,32,33
    ;;
  render)
    run_logged render50k bash tools/object_pipeline/render_ycbv33_realsense_physics_50k.sh
    ;;
  xyz)
    run_logged xyz python tools/object_pipeline/generate_extra_xyz_crop_offline.py \
      --dataset-root "$DATASET_ROOT" \
      --obj-ids 22,23,24,25,26,27,28,29,30,31,32,33
    run_logged xyz_validation python tools/object_pipeline/validate_bop_xyz_crops.py \
      --dataset-root "$DATASET_ROOT" \
      --camera-profile configs/camera/camera_profile_realsense_lab.json \
      --require-complete-xyz \
      --max-checks 5000 \
      --report datasets/BOP_DATASETS/ycbv33_realsense_physics_50000/xyz_validation.json
    ;;
  check)
    python tools/object_pipeline/check_realsense_physics_training.py --require-xyz
    ;;
  detector)
    # Detection needs RGB and BOP annotations, not offline XYZ supervision.
    python tools/object_pipeline/check_realsense_physics_training.py
    resume_args=()
    if [[ "$RESUME" == "1" ]]; then resume_args+=(--resume); fi
    run_logged detector ./det/yolox/tools/train_yolox.sh "$YOLO_CFG" "$GPU" "${resume_args[@]}"
    ;;
  pose)
    python tools/object_pipeline/check_realsense_physics_training.py --require-xyz
    resume_args=()
    if [[ "$RESUME" == "1" ]]; then resume_args+=(--resume); fi
    run_logged pose ./core/gdrn_modeling/train_gdrn.sh "$GDRN_CFG" "$GPU" "${resume_args[@]}"
    ;;
  pose-csv)
    checkpoint="${GDRN_CHECKPOINT:-$GDRN_OUT/model_final.pth}"
    run_logged pose_csv ./core/gdrn_modeling/test_gdrn.sh "$GDRN_CFG" "$GPU" "$checkpoint"
    ;;
  pose-metrics)
    csv_path="${GDRN_CSV:-}"
    if [[ -z "$csv_path" ]]; then
      csv_path="$(find "$GDRN_OUT" -type f -name '*val5k*.csv' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
    fi
    if [[ -z "$csv_path" || ! -f "$csv_path" ]]; then
      echo "No validation BOP CSV found. Set GDRN_CSV=/path/to/result.csv."
      exit 1
    fi
    run_logged pose_metrics python tools/object_pipeline/evaluate_bop_pose_val.py \
      --predictions "$csv_path" \
      --dataset-root "$DATASET_ROOT" \
      --scene-ids 45-49 \
      --obj-ids 22,23,24,25,26,27,28,29,30,31,32,33 \
      --metrics mssd,mspd,vsd \
      --model-units meters \
      --renderer-type cpp \
      --output output/pose_metrics/ycbv33_realsense_physics_val5k
    ;;
  pose-select-best)
    python tools/object_pipeline/check_realsense_physics_training.py --require-xyz
    run_logged pose_select_best python tools/object_pipeline/select_best_gdrn_checkpoint.py \
      --config "$GDRN_CFG" \
      --output-dir "$GDRN_OUT" \
      --dataset-root "$DATASET_ROOT" \
      --gpu "$GPU"
    ;;
  help|*)
    cat <<EOF
Usage: $0 {prepare-models|render|xyz|check|detector|pose|pose-csv|pose-metrics|pose-select-best}

Environment:
  GPU=0       GPU passed to the training scripts
  RESUME=1    resume detector/pose training from last_checkpoint
  GDRN_CHECKPOINT=/path/model.pth  checkpoint used by pose-csv
  GDRN_CSV=/path/result.csv        optional CSV override for pose-metrics

Each phase is restartable. Logs are written under $LOG_DIR.
EOF
    ;;
esac
