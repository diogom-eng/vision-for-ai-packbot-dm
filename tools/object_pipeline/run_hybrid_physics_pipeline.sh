#!/usr/bin/env bash
set -euo pipefail

PHASE="${1:-help}"
GPU="${GPU:-0}"
RESUME="${RESUME:-0}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

DATASET_ROOT="datasets/BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr"
YOLO_CFG="configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv33_hybrid_physics_train45k_val5k_bs32.py"
YOLO_OUT="output/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv33_hybrid_physics_train45k_val5k_bs32"
GDRN_CFG="configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_hybrid_physics_45k_authors40e.py"
GDRN_OUT="output/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_hybrid_physics_45k_authors40e"
LOG_DIR="logs/hybrid_physics_pipeline"
mkdir -p "$LOG_DIR"

run_logged() {
  local name="$1"
  shift
  "$@" 2>&1 | tee -a "$LOG_DIR/${name}.log"
  local status=${PIPESTATUS[0]}
  if (( status != 0 )); then return "$status"; fi
}

preflight() {
  xyz_arg=()
  if [[ "${1:-}" == "xyz" ]]; then xyz_arg+=(--require-xyz); fi
  python tools/object_pipeline/check_realsense_physics_training.py \
    --dataset-root "$DATASET_ROOT" \
    --yolo-config "$YOLO_CFG" \
    --gdrn-config "$GDRN_CFG" \
    "${xyz_arg[@]}"
}

case "$PHASE" in
  render)
    run_logged render50k bash tools/object_pipeline/render_ycbv33_realsense_physics_50k.sh
    ;;
  detector)
    preflight
    resume_args=(); [[ "$RESUME" == "1" ]] && resume_args+=(--resume)
    run_logged detector ./det/yolox/tools/train_yolox.sh "$YOLO_CFG" "$GPU" "${resume_args[@]}"
    ;;
  detector-select-best)
    run_logged detector_select_best python tools/object_pipeline/select_best_yolox_checkpoint.py \
      --output-dir "$YOLO_OUT"
    ;;
  xyz)
    preflight
    run_logged xyz python tools/object_pipeline/generate_extra_xyz_crop_offline.py \
      --dataset-root "$DATASET_ROOT" \
      --obj-ids 22,23,24,25,26,27,28,29,30,31,32,33
    run_logged xyz_validation python tools/object_pipeline/validate_bop_xyz_crops.py \
      --dataset-root "$DATASET_ROOT" \
      --camera-profile configs/camera/camera_profile_realsense_lab.json \
      --require-complete-xyz \
      --max-checks 5000 \
      --report datasets/BOP_DATASETS/ycbv33_hybrid_physics_50000/xyz_validation.json
    ;;
  check)
    preflight xyz
    ;;
  pose)
    preflight xyz
    resume_args=(); [[ "$RESUME" == "1" ]] && resume_args+=(--resume)
    run_logged pose ./core/gdrn_modeling/train_gdrn.sh "$GDRN_CFG" "$GPU" "${resume_args[@]}"
    ;;
  pose-select-best)
    preflight xyz
    run_logged pose_select_best python tools/object_pipeline/select_best_gdrn_checkpoint.py \
      --config "$GDRN_CFG" \
      --output-dir "$GDRN_OUT" \
      --dataset-root "$DATASET_ROOT" \
      --gpu "$GPU"
    ;;
  help|*)
    echo "Usage: $0 {render|detector|detector-select-best|xyz|check|pose|pose-select-best}"
    ;;
esac
