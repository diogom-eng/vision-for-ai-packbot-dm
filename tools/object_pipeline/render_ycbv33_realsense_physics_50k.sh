#!/usr/bin/env bash
set -euo pipefail

DATASET_NAME="${DATASET_NAME:-ycbv33_hybrid_physics_50000}"
GENERAL_CHUNKS="${GENERAL_CHUNKS:-30}"
LAB_CHUNKS="${LAB_CHUNKS:-20}"
CHUNK_SIZE="${CHUNK_SIZE:-1000}"
VIEWS_PER_LAYOUT="${VIEWS_PER_LAYOUT:-5}"
SEED_BASE="${SEED_BASE:-120000}"
SAMPLES="${SAMPLES:-32}"
GENERAL_YCBV_OBJECTS_PER_CHUNK="${GENERAL_YCBV_OBJECTS_PER_CHUNK:-21}"
LAB_YCBV_OBJECTS_PER_CHUNK="${LAB_YCBV_OBJECTS_PER_CHUNK:-8}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

TOTAL_CHUNKS=$((GENERAL_CHUNKS + LAB_CHUNKS))
OUTPUT_ROOT="datasets/BOP_DATASETS/${DATASET_NAME}/train_pbr"
LOG_ROOT="logs/render_${DATASET_NAME}"
TMP_ROOT="$ROOT_DIR/tmp/blenderproc_${DATASET_NAME}"
mkdir -p "$LOG_ROOT" "$TMP_ROOT"
export TMPDIR="$TMP_ROOT"

count_complete_images() {
  python - "$OUTPUT_ROOT" "$CHUNK_SIZE" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
chunk_size = int(sys.argv[2])
if not root.exists():
    print(0)
    raise SystemExit

scenes = sorted(path for path in root.iterdir() if path.is_dir() and path.name.isdigit())
for expected_id, scene in enumerate(scenes):
    if int(scene.name) != expected_id:
        raise SystemExit(f"Non-contiguous scene sequence at {scene}")
    required = [scene / "scene_gt.json", scene / "scene_gt_info.json", scene / "scene_camera.json"]
    if not all(path.is_file() for path in required):
        raise SystemExit(f"Partial chunk found at {scene}: missing BOP JSON metadata")
    counts = [
        len(list((scene / "rgb").glob("*.jpg"))),
        len(list((scene / "depth").glob("*.png"))),
        len(json.loads(required[0].read_text())),
        len(json.loads(required[1].read_text())),
        len(json.loads(required[2].read_text())),
    ]
    if any(count != chunk_size for count in counts):
        raise SystemExit(f"Partial chunk found at {scene}: rgb/depth/gt/info/camera={counts}")
print(len(scenes) * chunk_size)
PY
}

before="$(count_complete_images)"

start_chunk=$((before / CHUNK_SIZE))
if (( start_chunk >= TOTAL_CHUNKS )); then
  echo "Dataset already complete: ${before} images."
  exit 0
fi

echo "Dataset: ${DATASET_NAME}"
echo "Plan: $((GENERAL_CHUNKS * CHUNK_SIZE)) general + $((LAB_CHUNKS * CHUNK_SIZE)) lab images"
echo "RealSense profile: configs/camera/camera_profile_realsense_lab.json"
echo "General images: 12 custom + ${GENERAL_YCBV_OBJECTS_PER_CHUNK} YCBV objects"
echo "Lab images: 12 custom + ${LAB_YCBV_OBJECTS_PER_CHUNK} YCBV objects"
echo "Starting at chunk ${start_chunk}/${TOTAL_CHUNKS}"

for ((chunk = start_chunk; chunk < TOTAL_CHUNKS; chunk++)); do
  if (( chunk < GENERAL_CHUNKS )); then
    mode="general"
    ycbv_count="$GENERAL_YCBV_OBJECTS_PER_CHUNK"
  else
    mode="lab"
    ycbv_count="$LAB_YCBV_OBJECTS_PER_CHUNK"
  fi
  before="$(count_complete_images)"
  log_path="${LOG_ROOT}/chunk_${chunk}_${mode}.log"
  echo "[$(date '+%F %T')] chunk=${chunk} mode=${mode} before=${before} log=${log_path}"

  blenderproc run tools/object_pipeline/render_ycbv33_realsense_physics.py \
    --dataset-name "$DATASET_NAME" \
    --scene-mode "$mode" \
    --num-images "$CHUNK_SIZE" \
    --views-per-layout "$VIEWS_PER_LAYOUT" \
    --ycbv-objects-per-chunk "$ycbv_count" \
    --scene-size "$CHUNK_SIZE" \
    --seed "$((SEED_BASE + chunk))" \
    --camera-profile configs/camera/camera_profile_realsense_lab.json \
    --gpu-only \
    --render-samples "$SAMPLES" \
    2>&1 | tee "$log_path"

  status=${PIPESTATUS[0]}
  after="$(count_complete_images)"
  if (( status != 0 )); then
    echo "Chunk ${chunk} failed with status ${status}."
    exit "$status"
  fi
  if (( after != before + CHUNK_SIZE )); then
    echo "Chunk ${chunk} added $((after - before)) images, expected ${CHUNK_SIZE}."
    exit 1
  fi
done

echo "Finished: $(count_complete_images) complete images in ${OUTPUT_ROOT}"
