#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

DATASET_NAME="${DATASET_NAME:-ycbv33_independent_val10k_20261009}"
DATA_ROOT="${DATA_ROOT:-/media/diogo_martins/gdrnpp_data/datasets/${DATASET_NAME}}"
DATASET_LINK="datasets/BOP_DATASETS/${DATASET_NAME}"
OUTPUT_ROOT="${DATASET_LINK}/train_pbr"
LOG_ROOT="logs/${DATASET_NAME}"
PYTHON_BIN="${PYTHON_BIN:-/workspace/miniconda/envs/gdrnpp/bin/python}"
BLENDERPROC_BIN="${BLENDERPROC_BIN:-/workspace/miniconda/envs/gdrnpp/bin/blenderproc}"
SEED_BASE="${SEED_BASE:-2409000}"
MIN_FREE_GIB="${MIN_FREE_GIB:-3}"
GPU="${GPU:-0}"

mkdir -p "$DATA_ROOT" "$LOG_ROOT" "tmp/${DATASET_NAME}" "$(dirname "$DATASET_LINK")"
if [[ -L "$DATASET_LINK" ]]; then
  [[ "$(readlink -f "$DATASET_LINK")" == "$(readlink -f "$DATA_ROOT")" ]] || {
    echo "Dataset link points to another directory: $DATASET_LINK" >&2
    exit 1
  }
elif [[ -e "$DATASET_LINK" ]]; then
  echo "Dataset path already exists and is not a symlink: $DATASET_LINK" >&2
  exit 1
else
  ln -s "$DATA_ROOT" "$DATASET_LINK"
fi

exec 9>"${LOG_ROOT}/render.lock"
flock -n 9 || { echo "Validation render is already running" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES="$GPU"
export PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="/workspace/blender/runtime_debs/extracted/usr/lib/x86_64-linux-gnu:/workspace/miniconda/envs/gdrnpp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$ROOT_DIR/tmp/${DATASET_NAME}"

"$PYTHON_BIN" - "$DATASET_NAME" "$SEED_BASE" > "${DATASET_LINK}/domain_manifest.json" <<'PY'
import json
import sys

name, seed = sys.argv[1], int(sys.argv[2])
print(json.dumps({
    "schema_version": 1,
    "dataset_name": name,
    "purpose": "independent synthetic validation only; exclude all scenes from training and checkpoint selection",
    "images": 10000,
    "chunk_size": 1000,
    "train_scenes": [],
    "validation_scenes": list(range(10)),
    "domains": {
        "author": {"train_scenes": [], "validation_scenes": list(range(7)), "intrinsics": "random YCBV UW/CMU"},
        "lab_realsense": {"train_scenes": [], "validation_scenes": [7, 8, 9], "intrinsics": "fixed lab RealSense profile"},
    },
    "author_camera": "70% near pile, 30% far pile; no intentional single-object close-ups",
    "pear_pose_profile": "50% upright, 50% lying, without forced pear camera anchoring",
    "toothpaste": "two-sided material, no forced face visibility",
    "views_per_independent_physics_layout": 10,
    "seed_base": seed,
    "seed_rule": "seed_base + scene_id * 10000 + layout_id",
    "no_overlap_with_training": "new physics layouts and seeds; no scene copied from any training or earlier validation corpus",
}, indent=2))
PY

scene_complete() {
  local scene="$OUTPUT_ROOT/$(printf '%06d' "$1")"
  [[ -d "$scene/rgb" && -d "$scene/depth" ]] || return 1
  [[ "$(find "$scene/rgb" -maxdepth 1 -type f -name '*.jpg' | wc -l)" -eq 1000 ]] || return 1
  [[ "$(find "$scene/depth" -maxdepth 1 -type f -name '*.png' | wc -l)" -eq 1000 ]] || return 1
  for file in scene_gt.json scene_gt_info.json scene_camera.json scene_gt_coco.json; do
    [[ -s "$scene/$file" ]] || return 1
  done
}

validate_scene() {
  local scene_id="$1" domain="$2"
  local args=(
    --dataset-root "$OUTPUT_ROOT"
    --scene-id "$scene_id"
    --domain "$domain"
    --expected-frames 1000
    --min-useful-per-frame 1
    --report "$LOG_ROOT/scene_$(printf '%02d' "$scene_id")_validation.json"
    --quiet
  )
  [[ "$domain" != author ]] || args+=(--random-author-intrinsics)
  "$PYTHON_BIN" tools/object_pipeline/validate_ycbv33_multidomain_render.py "${args[@]}"
}

for ((scene_id = 0; scene_id < 10; scene_id++)); do
  scene_path="$OUTPUT_ROOT/$(printf '%06d' "$scene_id")"
  domain=author
  ycbv_count=4
  if (( scene_id >= 7 )); then
    domain=lab_realsense
    ycbv_count=10
  fi

  if scene_complete "$scene_id" && validate_scene "$scene_id" "$domain"; then
    echo "[$(date -Is)] scene=$scene_id already complete and valid"
    continue
  fi
  if [[ -e "$scene_path" ]]; then
    echo "Incomplete scene requires inspection before resuming: $scene_path" >&2
    exit 1
  fi

  free_kb="$(df -Pk "$DATA_ROOT" | awk 'NR == 2 {print $4}')"
  if (( free_kb < MIN_FREE_GIB * 1024 * 1024 )); then
    echo "Stopping before scene $scene_id: less than $MIN_FREE_GIB GiB free on dataset volume" >&2
    exit 1
  fi

  for ((layout_id = 0; layout_id < 100; layout_id++)); do
    seed=$((SEED_BASE + scene_id * 10000 + layout_id))
    layout_offset=$((scene_id * 100 + layout_id))
    echo "[$(date -Is)] scene=$scene_id/9 layout=$layout_id/99 domain=$domain seed=$seed"
    args=(
      --dataset-name "$DATASET_NAME"
      --domain "$domain"
      --num-images 10
      --views-per-layout 10
      --ycbv-objects-per-chunk "$ycbv_count"
      --scene-size 1000
      --seed "$seed"
      --layout-offset "$layout_offset"
      --balanced-pear-poses
      --pear-pose-profile upright50_lying50
      --no-upright-pear-anchor
      --toothpaste-two-sided-material
      --camera-profile configs/camera/camera_profile_realsense_lab.json
      --physics-min-time 3
      --physics-max-time 10
      --render-samples 24
      --gpu-only
    )
    if [[ "$domain" == author ]]; then
      args+=(
        --author-layout pile
        --author-camera pile_mix70
        --intrinsics-mode author_random
        --focal-scale-min 0.82
        --focal-scale-max 1.18
        --principal-jitter-x 16
        --principal-jitter-y 12
        --uw-intrinsics-probability 0.70
        --author-material-randomization
        --object-domain-randomization
        --object-dr-probability 0.25
        --object-neutralize-probability 0.25
        --author-lighting varied
        --disable-custom-color-variants
      )
    fi
    "$BLENDERPROC_BIN" run tools/object_pipeline/render_ycbv33_multidomain_physics.py "${args[@]}" \
      >> "$LOG_ROOT/scene_$(printf '%02d' "$scene_id").log" 2>&1
  done

  scene_complete "$scene_id"
  validate_scene "$scene_id" "$domain"
  echo "[$(date -Is)] scene=$scene_id complete and valid"
done

"$PYTHON_BIN" tools/object_pipeline/validate_ycbv33_multidomain_render.py \
  --dataset-root "$OUTPUT_ROOT" \
  --manifest "${DATASET_LINK}/domain_manifest.json" \
  --random-author-intrinsics \
  --expected-frames 1000 \
  --report "${DATASET_LINK}/render_validation.json"
echo "[$(date -Is)] all 10,000 validation images complete"
