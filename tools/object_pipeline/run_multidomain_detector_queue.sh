#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

GPU="${GPU:-0}"
MIN_RENDER_FREE_GIB="${MIN_RENDER_FREE_GIB:-65}"
MIN_TRAIN_FREE_GIB="${MIN_TRAIN_FREE_GIB:-18}"
STATE_DIR="logs/ycbv33_multidomain_physics_50000_queue"
LOCK_FILE="$STATE_DIR/queue.lock"
STATE_FILE="$STATE_DIR/state.txt"
QUEUE_LOG="$STATE_DIR/queue.log"
mkdir -p "$STATE_DIR"

required_paths=(
  configs/camera/camera_profile_realsense_lab.json
  datasets/BOP_DATASETS/ycbv/models/models_info.json
  datasets/BOP_DATASETS/ycb_custom_centered/models/obj_000017.obj
  datasets/BOP_DATASETS/ycbv_extra_objects_textured/models/obj_000023.obj
  datasets/BOP_DATASETS/ycbv_fruit_objects_textured/models/obj_000027.obj
  datasets/VOCdevkit/VOC2012/JPEGImages
  tools/object_pipeline/render_ycbv33_multidomain_physics.py
  configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv33_multidomain_physics_train45k_val5k_bs32.py
)

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "Another multidomain queue owns $LOCK_FILE" >&2
  exit 1
fi

exec > >(tee -a "$QUEUE_LOG") 2>&1
trap 'status=$?; echo "[$(date -Is)] queue exit status=$status"; exit $status' EXIT

free_gib() {
  df -Pk "$1" | awk 'NR==2 {printf "%.0f", $4/1024/1024}'
}

require_space() {
  local path="$1" minimum="$2" available
  available="$(free_gib "$path")"
  if (( available < minimum )); then
    echo "Insufficient space on $path: ${available} GiB available, ${minimum} GiB required." >&2
    exit 1
  fi
}

mark() {
  echo "$1" > "$STATE_FILE"
  echo "[$(date -Is)] phase=$1"
}

preflight() {
  command -v blenderproc >/dev/null || { echo "blenderproc is not available in the active environment" >&2; exit 1; }
  python -c 'import cv2, mmcv, torch' >/dev/null
  local path
  for path in "${required_paths[@]}"; do
    [[ -e "$path" ]] || { echo "Required path is missing: $path" >&2; exit 1; }
  done
  if pgrep -af 'main_yolox.py|main_gdrn.py|blender.*render_ycbv'; then
    echo "A conflicting render or training process is already active." >&2
    exit 1
  fi
  return 0
}

mark preflight
preflight

mark render
require_space /workspace "$MIN_RENDER_FREE_GIB"
GPU="$GPU" bash tools/object_pipeline/run_multidomain_detector_pipeline.sh render

mark validate
GPU="$GPU" bash tools/object_pipeline/run_multidomain_detector_pipeline.sh validate

mark detector
require_space /workspace "$MIN_TRAIN_FREE_GIB"
GPU="$GPU" bash tools/object_pipeline/run_multidomain_detector_pipeline.sh detector

mark select_best
GPU="$GPU" bash tools/object_pipeline/run_multidomain_detector_pipeline.sh detector-select-best

mark complete
echo "[$(date -Is)] render -> validation -> detector training queue completed"
