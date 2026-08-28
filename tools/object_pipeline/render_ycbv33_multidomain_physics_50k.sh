#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

DATASET_NAME="${DATASET_NAME:-ycbv33_multidomain_physics_50000}"
CHUNK_SIZE="${CHUNK_SIZE:-1000}"
TOTAL_CHUNKS=50
VIEWS_PER_LAYOUT="${VIEWS_PER_LAYOUT:-5}"
SAMPLES="${SAMPLES:-32}"
SEED_BASE="${SEED_BASE:-83000}"
MAX_CHUNK_ATTEMPTS="${MAX_CHUNK_ATTEMPTS:-3}"
OUTPUT_ROOT="datasets/BOP_DATASETS/${DATASET_NAME}/train_pbr"
LOG_ROOT="logs/${DATASET_NAME}"
REJECT_ROOT="${REJECT_ROOT:-/media/diogo_martins/gdrnpp_data/rejected_renders/${DATASET_NAME}}"
VALIDATOR="tools/object_pipeline/validate_ycbv33_multidomain_render.py"
mkdir -p "$LOG_ROOT"
if ! mkdir -p "$REJECT_ROOT" 2>/dev/null; then
  REJECT_ROOT="${LOG_ROOT}/rejected"
  mkdir -p "$REJECT_ROOT"
fi

domain_for_chunk() {
  local chunk="$1"
  if (( chunk < 30 || (chunk >= 45 && chunk < 48) )); then
    echo author
  elif (( (chunk >= 30 && chunk < 40) || chunk == 48 )); then
    echo lab_ycbv
  else
    echo lab_realsense
  fi
}

ycbv_count_for_domain() {
  case "$1" in
    author) echo "${AUTHOR_YCBV_OBJECTS:-21}" ;;
    *) echo "${LAB_YCBV_OBJECTS:-10}" ;;
  esac
}

scene_complete() {
  local chunk="$1" scene
  scene="${OUTPUT_ROOT}/$(printf '%06d' "$chunk")"
  [[ -d "$scene/rgb" && -d "$scene/depth" ]] || return 1
  [[ "$(find "$scene/rgb" -maxdepth 1 -name '*.jpg' -type f | wc -l)" -eq "$CHUNK_SIZE" ]] || return 1
  [[ "$(find "$scene/depth" -maxdepth 1 -name '*.png' -type f | wc -l)" -eq "$CHUNK_SIZE" ]] || return 1
  for file in scene_gt.json scene_gt_info.json scene_camera.json scene_gt_coco.json; do
    [[ -s "$scene/$file" ]] || return 1
  done
}

write_manifest() {
  mkdir -p "$(dirname "$OUTPUT_ROOT")"
  python - "$DATASET_NAME" "$SEED_BASE" "$CHUNK_SIZE" > "$(dirname "$OUTPUT_ROOT")/domain_manifest.json" <<'PY'
import json, sys
name, seed, chunk_size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
manifest = {
    "schema_version": 1,
    "dataset_name": name,
    "chunk_size": chunk_size,
    "train_scenes": list(range(45)),
    "validation_scenes": list(range(45, 50)),
    "domains": {
        "author": {"train_scenes": list(range(30)), "validation_scenes": [45, 46, 47], "intrinsics": "ycbv"},
        "lab_ycbv": {"train_scenes": list(range(30, 40)), "validation_scenes": [48], "intrinsics": "ycbv"},
        "lab_realsense": {"train_scenes": list(range(40, 45)), "validation_scenes": [49], "intrinsics": "realsense_lab"},
    },
    "seed_base": seed,
    "validation_seed_offset": 500000,
}
print(json.dumps(manifest, indent=2))
PY
}

write_manifest

for ((chunk = 0; chunk < TOTAL_CHUNKS; chunk++)); do
  domain="$(domain_for_chunk "$chunk")"
  if scene_complete "$chunk" && python "$VALIDATOR" --dataset-root "$OUTPUT_ROOT" --scene-id "$chunk" --domain "$domain" --expected-frames "$CHUNK_SIZE" --quiet; then
    echo "[$(date '+%F %T')] chunk=${chunk} domain=${domain} already valid; skipping"
    continue
  fi

  scene_path="${OUTPUT_ROOT}/$(printf '%06d' "$chunk")"
  if [[ -e "$scene_path" ]]; then
    echo "Refusing to overwrite partial/invalid existing scene: $scene_path" >&2
    echo "Move it aside after inspection, then resume this script." >&2
    exit 1
  fi

  success=0
  for ((attempt = 1; attempt <= MAX_CHUNK_ATTEMPTS; attempt++)); do
    validation_offset=0
    (( chunk >= 45 )) && validation_offset=500000
    seed=$((SEED_BASE + validation_offset + chunk + (attempt - 1) * 1000000))
    ycbv_count="$(ycbv_count_for_domain "$domain")"
    log_path="${LOG_ROOT}/chunk_$(printf '%02d' "$chunk")_${domain}_attempt${attempt}.log"
    echo "[$(date '+%F %T')] render chunk=${chunk}/49 domain=${domain} attempt=${attempt} seed=${seed}"

    blenderproc run tools/object_pipeline/render_ycbv33_multidomain_physics.py \
      --dataset-name "$DATASET_NAME" \
      --domain "$domain" \
      --num-images "$CHUNK_SIZE" \
      --views-per-layout "$VIEWS_PER_LAYOUT" \
      --ycbv-objects-per-chunk "$ycbv_count" \
      --scene-size "$CHUNK_SIZE" \
      --seed "$seed" \
      --camera-profile configs/camera/camera_profile_realsense_lab.json \
      --gpu-only \
      --render-samples "$SAMPLES" \
      2>&1 | tee "$log_path"
    render_status=${PIPESTATUS[0]}
    if (( render_status != 0 )); then
      echo "Renderer failed for chunk ${chunk}; leaving output untouched for diagnosis." >&2
      exit "$render_status"
    fi

    if python "$VALIDATOR" --dataset-root "$OUTPUT_ROOT" --scene-id "$chunk" --domain "$domain" --expected-frames "$CHUNK_SIZE" \
      --report "${LOG_ROOT}/chunk_$(printf '%02d' "$chunk")_${domain}_validation.json"; then
      success=1
      break
    fi

    rejected="${REJECT_ROOT}/scene_$(printf '%02d' "$chunk")_${domain}_attempt${attempt}_$(date '+%Y%m%d_%H%M%S')"
    echo "Chunk ${chunk} failed quality gates; moving it to ${rejected}." >&2
    mv "$scene_path" "$rejected"
  done

  if (( success == 0 )); then
    echo "Chunk ${chunk} failed ${MAX_CHUNK_ATTEMPTS} quality-gated attempts." >&2
    exit 1
  fi
done

python "$VALIDATOR" \
  --dataset-root "$OUTPUT_ROOT" \
  --manifest "$(dirname "$OUTPUT_ROOT")/domain_manifest.json" \
  --report "$(dirname "$OUTPUT_ROOT")/render_validation.json"

echo "[$(date '+%F %T')] render complete and validated: $OUTPUT_ROOT"
