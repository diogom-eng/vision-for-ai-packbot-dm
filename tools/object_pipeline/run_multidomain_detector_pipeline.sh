#!/usr/bin/env bash
set -Eeuo pipefail

PHASE="${1:-help}"
GPU="${GPU:-0}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

DATASET_NAME="ycbv33_multidomain_physics_50000"
DATASET_ROOT="datasets/BOP_DATASETS/${DATASET_NAME}/train_pbr"
MANIFEST="datasets/BOP_DATASETS/${DATASET_NAME}/domain_manifest.json"
VALIDATION_REPORT="datasets/BOP_DATASETS/${DATASET_NAME}/render_validation.json"
YOLO_CFG="configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv33_multidomain_physics_train45k_val5k_bs32.py"
YOLO_OUT="output/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv33_multidomain_physics_train45k_val5k_bs32"
LOG_DIR="logs/${DATASET_NAME}_pipeline"
mkdir -p "$LOG_DIR"

run_logged() {
  local name="$1"
  shift
  "$@" 2>&1 | tee -a "$LOG_DIR/${name}.log"
  local status=${PIPESTATUS[0]}
  (( status == 0 )) || return "$status"
}

validate_render() {
  [[ -s "$MANIFEST" ]] || { echo "Missing domain manifest: $MANIFEST" >&2; return 1; }
  run_logged validation python tools/object_pipeline/validate_ycbv33_multidomain_render.py \
    --dataset-root "$DATASET_ROOT" \
    --manifest "$MANIFEST" \
    --report "$VALIDATION_REPORT"
}

case "$PHASE" in
  render)
    run_logged render bash tools/object_pipeline/render_ycbv33_multidomain_physics_50k.sh
    ;;
  validate)
    validate_render
    ;;
  detector)
    validate_render
    [[ -f "$YOLO_CFG" ]] || { echo "Missing detector config: $YOLO_CFG" >&2; exit 1; }
    resume_args=()
    if [[ -s "$YOLO_OUT/last_checkpoint" ]]; then
      resume_args+=(--resume)
      echo "Resuming YOLOX from $(cat "$YOLO_OUT/last_checkpoint")"
    fi
    run_logged detector ./det/yolox/tools/train_yolox.sh "$YOLO_CFG" "$GPU" "${resume_args[@]}"
    ;;
  detector-select-best)
    run_logged detector_select_best python tools/object_pipeline/select_best_yolox_checkpoint.py \
      --output-dir "$YOLO_OUT"
    ;;
  status)
    echo "dataset=$DATASET_ROOT"
    echo "rgb=$(find "$DATASET_ROOT" -path '*/rgb/*.jpg' -type f 2>/dev/null | wc -l)/50000"
    echo "validation=$([[ -s "$VALIDATION_REPORT" ]] && python -c 'import json,sys; print(json.load(open(sys.argv[1]))["passed"])' "$VALIDATION_REPORT" || echo missing)"
    echo "last_checkpoint=$([[ -s "$YOLO_OUT/last_checkpoint" ]] && cat "$YOLO_OUT/last_checkpoint" || echo none)"
    echo "best_checkpoint=$([[ -s "$YOLO_OUT/model_best_ap.pth" ]] && echo "$YOLO_OUT/model_best_ap.pth" || echo none)"
    ;;
  help|*)
    echo "Usage: $0 {render|validate|detector|detector-select-best|status}"
    ;;
esac
