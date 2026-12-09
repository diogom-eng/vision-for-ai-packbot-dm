#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

DATASET_NAME="${DATASET_NAME:-ycbv33_author_pile_intrinsics_authorlight_materials_smoke16}"
NUM_IMAGES="${NUM_IMAGES:-16}"
OUTPUT_ROOT="datasets/BOP_DATASETS/${DATASET_NAME}"

if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "Refusing to overwrite existing smoke render: $OUTPUT_ROOT" >&2
  echo "Set DATASET_NAME to a new name for another test." >&2
  exit 1
fi

blenderproc run tools/object_pipeline/render_ycbv33_multidomain_physics.py \
  --dataset-name "$DATASET_NAME" \
  --domain author \
  --num-images "$NUM_IMAGES" \
  --views-per-layout "$NUM_IMAGES" \
  --ycbv-objects-per-chunk 21 \
  --scene-size 1000 \
  --seed 93001 \
  --author-layout pile \
  --author-camera mixed \
  --intrinsics-mode author_random \
  --focal-scale-min 0.82 \
  --focal-scale-max 1.18 \
  --principal-jitter-x 16 \
  --principal-jitter-y 12 \
  --uw-intrinsics-probability 0.70 \
  --author-material-randomization \
  --author-lighting varied \
  --disable-custom-color-variants \
  --physics-min-time 3 \
  --physics-max-time 10 \
  --render-samples 24 \
  --gpu-only

python - "$OUTPUT_ROOT/train_pbr/000000/scene_camera.json" "$NUM_IMAGES" <<'PY'
import json
import sys

camera = json.load(open(sys.argv[1], encoding="utf-8"))
intrinsics = {tuple(round(float(value), 3) for value in frame["cam_K"]) for frame in camera.values()}
print(f"Smoke render complete: {len(camera)} frames, {len(intrinsics)} unique K matrices")
expected_images = int(sys.argv[2])
if len(camera) != expected_images or len(intrinsics) < max(2, expected_images - 2):
    raise SystemExit("Smoke render did not preserve the requested per-frame intrinsics variation")
PY

echo "Samples: ${OUTPUT_ROOT}/train_pbr/000000/rgb"
