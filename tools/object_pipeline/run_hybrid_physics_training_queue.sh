#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"

DATASET_ROOT="datasets/BOP_DATASETS/ycbv33_hybrid_physics_50000/train_pbr"
GPU="${GPU:-0}"
POLL_SECONDS="${POLL_SECONDS:-120}"
WAIT_START_SECONDS="${WAIT_START_SECONDS:-7200}"

count_rgb() {
  if [[ ! -d "$DATASET_ROOT" ]]; then
    echo 0
    return
  fi
  find "$DATASET_ROOT" -path '*/rgb/*.jpg' -type f 2>/dev/null | wc -l
}

count_scene_metadata() {
  local filename="$1"
  if [[ ! -d "$DATASET_ROOT" ]]; then
    echo 0
    return
  fi
  find "$DATASET_ROOT" -mindepth 2 -maxdepth 2 -type f -name "$filename" 2>/dev/null | wc -l
}

render_is_complete() {
  [[ "$(count_rgb)" -eq 50000 ]] &&
    [[ "$(count_scene_metadata scene_camera.json)" -eq 50 ]] &&
    [[ "$(count_scene_metadata scene_gt.json)" -eq 50 ]] &&
    [[ "$(count_scene_metadata scene_gt_info.json)" -eq 50 ]] &&
    [[ "$(count_scene_metadata scene_gt_coco.json)" -eq 50 ]]
}

echo "[$(date '+%F %T')] Waiting for hybrid render (30k general + 20k lab)."
wait_started_at="$(date +%s)"
seen_renderer=0
while true; do
  count="$(count_rgb)"
  render_is_complete && break
  if pgrep -f '[r]ender_ycbv33_realsense_physics' >/dev/null; then
    seen_renderer=1
  elif [[ "$seen_renderer" -eq 1 ]]; then
    echo "Render stopped before completion: ${count}/50000 RGB images." >&2
    exit 1
  elif (( $(date +%s) - wait_started_at > WAIT_START_SECONDS )); then
    echo "Render did not start within ${WAIT_START_SECONDS}s." >&2
    exit 1
  fi
  echo "[$(date '+%F %T')] render=${count}/50000"
  sleep "$POLL_SECONDS"
done

echo "[$(date '+%F %T')] Starting detector with 45k/5k split."
GPU="$GPU" RESUME=0 bash tools/object_pipeline/run_hybrid_physics_pipeline.sh detector
GPU="$GPU" bash tools/object_pipeline/run_hybrid_physics_pipeline.sh detector-select-best

echo "[$(date '+%F %T')] Generating and validating XYZ crops."
GPU="$GPU" bash tools/object_pipeline/run_hybrid_physics_pipeline.sh xyz
GPU="$GPU" bash tools/object_pipeline/run_hybrid_physics_pipeline.sh check

echo "[$(date '+%F %T')] Starting 40-epoch class-aware GDRN."
GPU="$GPU" RESUME=0 bash tools/object_pipeline/run_hybrid_physics_pipeline.sh pose

echo "[$(date '+%F %T')] Ranking retained GDRN checkpoints on val5k."
GPU="$GPU" bash tools/object_pipeline/run_hybrid_physics_pipeline.sh pose-select-best
echo "[$(date '+%F %T')] Hybrid training queue complete."
