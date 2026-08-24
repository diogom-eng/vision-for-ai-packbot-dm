#!/usr/bin/env bash
set -euo pipefail

DATASET_NAME="${DATASET_NAME:-ycbv_orange_extra_fruit_30_pose_safe_50000}"
TOTAL_CHUNKS="${TOTAL_CHUNKS:-50}"
CHUNK_SIZE="${CHUNK_SIZE:-1000}"
SEED_BASE="${SEED_BASE:-80000}"
SAMPLES="${SAMPLES:-32}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

OUTPUT_ROOT="datasets/BOP_DATASETS/${DATASET_NAME}/train_pbr"
LOG_ROOT="logs/render_${DATASET_NAME}"
TMP_ROOT="$ROOT_DIR/tmp/blenderproc_${DATASET_NAME}"

mkdir -p "$LOG_ROOT" "$TMP_ROOT"
export TMPDIR="$TMP_ROOT"

count_rgb() {
  if [[ -d "$OUTPUT_ROOT" ]]; then
    find "$OUTPUT_ROOT" -path '*/rgb/*.jpg' -type f 2>/dev/null | wc -l
  else
    echo 0
  fi
}

before="$(count_rgb)"
if (( before % CHUNK_SIZE != 0 )); then
  echo "Refusing to continue: RGB count ${before} is not divisible by ${CHUNK_SIZE}."
  echo "Inspect the last scene for a partial chunk."
  exit 1
fi

start_chunk=$((before / CHUNK_SIZE))
if (( start_chunk >= TOTAL_CHUNKS )); then
  echo "Dataset already contains ${before} RGB images."
  exit 0
fi

echo "============================================================"
echo "Started: $(date)"
echo "Dataset: ${DATASET_NAME}"
echo "Output: ${OUTPUT_ROOT}"
echo "Starting at chunk: ${start_chunk} / $((TOTAL_CHUNKS - 1))"
echo "Current RGB images: ${before}"
echo "Samples: ${SAMPLES}"
echo "Mode: OPTIX GPU only"
echo "============================================================"

for ((i = start_chunk; i < TOTAL_CHUNKS; i++)); do
  before="$(count_rgb)"
  echo
  echo "[$(date '+%F %T')] Rendering chunk ${i} / $((TOTAL_CHUNKS - 1))"
  echo "RGB before: ${before}"
  echo "Log: ${LOG_ROOT}/chunk_${i}.log"

  blenderproc run     tools/object_pipeline/render_ycbv_orange_extra_fruit_bop_pose_safe.py     --num-images "$CHUNK_SIZE"     --dataset-name "$DATASET_NAME"     --scene-size "$CHUNK_SIZE"     --seed "$((SEED_BASE + i))"     --extra-models-dir datasets/BOP_DATASETS/ycbv_extra_objects_textured/models     --fruit-models-dir datasets/BOP_DATASETS/ycbv_fruit_objects_textured/models     --gpu-only     --render-samples "$SAMPLES"     2>&1 | tee "$LOG_ROOT/chunk_${i}.log"

  status=${PIPESTATUS[0]}
  after="$(count_rgb)"
  echo "[$(date '+%F %T')] RGB after: ${after}"

  if (( status != 0 )); then
    echo "Chunk ${i} failed with status ${status}."
    exit "$status"
  fi

  if (( after != before + CHUNK_SIZE )); then
    echo "Chunk ${i} did not add exactly ${CHUNK_SIZE} images."
    exit 1
  fi
done

echo "Finished: $(count_rgb) RGB images in ${OUTPUT_ROOT}"
