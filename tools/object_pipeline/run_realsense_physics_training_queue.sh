#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

DATASET_ROOT="datasets/BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"
GPU="${GPU:-0}"
POLL_SECONDS="${POLL_SECONDS:-120}"

count_rgb() {
  find "$DATASET_ROOT" -path '*/rgb/*.jpg' -type f 2>/dev/null | wc -l
}

echo "[$(date '+%F %T')] Waiting for the 50k render to complete."
while true; do
  count="$(count_rgb)"
  if [[ "$count" -eq 50000 ]]; then
    break
  fi
  if ! pgrep -f '[r]ender_ycbv33_realsense_physics' >/dev/null; then
    echo "Render stopped before completion: ${count}/50000 RGB images." >&2
    exit 1
  fi
  echo "[$(date '+%F %T')] render=${count}/50000"
  sleep "$POLL_SECONDS"
done

echo "[$(date '+%F %T')] Render complete; validating BOP data."
python tools/object_pipeline/check_realsense_physics_training.py

echo "[$(date '+%F %T')] Starting YOLOX detector training (45k train / 5k validation)."
GPU="$GPU" RESUME=0 bash tools/object_pipeline/run_realsense_physics_pipeline.sh detector

echo "[$(date '+%F %T')] Generating and validating offline XYZ crops."
GPU="$GPU" bash tools/object_pipeline/run_realsense_physics_pipeline.sh xyz
GPU="$GPU" bash tools/object_pipeline/run_realsense_physics_pipeline.sh check

echo "[$(date '+%F %T')] Starting class-aware GDRN training."
GPU="$GPU" RESUME=0 bash tools/object_pipeline/run_realsense_physics_pipeline.sh pose

echo "[$(date '+%F %T')] Evaluating retained GDRN checkpoints on val5k."
GPU="$GPU" bash tools/object_pipeline/run_realsense_physics_pipeline.sh pose-select-best

echo "[$(date '+%F %T')] Training queue complete."
