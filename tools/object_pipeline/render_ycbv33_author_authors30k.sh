#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

DATASET_NAME="${DATASET_NAME:-ycbv33_author_authors_randomized_30000}"
AUTHOR_CAMERA="${AUTHOR_CAMERA:-mixed}"
YCBV_OBJECTS_PER_CHUNK="${YCBV_OBJECTS_PER_CHUNK:-21}"
TARGET_CLOSE_MIN_FRACTION="${TARGET_CLOSE_MIN_FRACTION:-0.0}"
TARGET_CLOSE_MIN_PER_OBJECT_FRACTION="${TARGET_CLOSE_MIN_PER_OBJECT_FRACTION:-0.0}"
TARGET_CLOSE_LAYOUT_CYCLE="${TARGET_CLOSE_LAYOUT_CYCLE:-10}"
TARGET_CLOSE_LAYOUT_COUNT="${TARGET_CLOSE_LAYOUT_COUNT:-7}"
OBJECT_DR_PROBABILITY="${OBJECT_DR_PROBABILITY:-0.0}"
OBJECT_NEUTRALIZE_PROBABILITY="${OBJECT_NEUTRALIZE_PROBABILITY:-0.25}"
TOOTHPASTE_TWO_SIDED_MATERIAL="${TOOTHPASTE_TWO_SIDED_MATERIAL:-0}"
TOOTHPASTE_WHITE_FOCUS="${TOOTHPASTE_WHITE_FOCUS:-0}"
TOOTHPASTE_WHITE_LAYOUT_CYCLE="${TOOTHPASTE_WHITE_LAYOUT_CYCLE:-10}"
TOOTHPASTE_WHITE_LAYOUT_COUNT="${TOOTHPASTE_WHITE_LAYOUT_COUNT:-7}"
TOOTHPASTE_WHITE_MIN_COSINE="${TOOTHPASTE_WHITE_MIN_COSINE:-0.35}"
TOOTHPASTE_TEXTURE_PATH="${TOOTHPASTE_TEXTURE_PATH:-}"
TOOTHPASTE_COLORED_FOCUS="${TOOTHPASTE_COLORED_FOCUS:-0}"
TOOTHPASTE_COLORED_LAYOUT_CYCLE="${TOOTHPASTE_COLORED_LAYOUT_CYCLE:-10}"
TOOTHPASTE_COLORED_LAYOUT_COUNT="${TOOTHPASTE_COLORED_LAYOUT_COUNT:-7}"
TOOTHPASTE_COLORED_MIN_COSINE="${TOOTHPASTE_COLORED_MIN_COSINE:-0.35}"
BALANCED_PEAR_POSES="${BALANCED_PEAR_POSES:-0}"
PEAR_POSE_PROFILE="${PEAR_POSE_PROFILE:-legacy70}"
CHUNK_SIZE="${CHUNK_SIZE:-1000}"
TOTAL_CHUNKS="${TOTAL_CHUNKS:-30}"
VIEWS_PER_LAYOUT="${VIEWS_PER_LAYOUT:-25}"
SAMPLES="${SAMPLES:-24}"
SEED_BASE="${SEED_BASE:-193000}"
MAX_CHUNK_ATTEMPTS="${MAX_CHUNK_ATTEMPTS:-3}"
OUTPUT_ROOT="datasets/BOP_DATASETS/${DATASET_NAME}/train_pbr"
LOG_ROOT="logs/${DATASET_NAME}"
REJECT_ROOT="${REJECT_ROOT:-/media/diogo_martins/gdrnpp_data/rejected_renders/${DATASET_NAME}}"
VALIDATOR="tools/object_pipeline/validate_ycbv33_multidomain_render.py"
PYTHON_BIN="${PYTHON_BIN:-/workspace/miniconda/envs/gdrnpp/bin/python}"
BLENDERPROC_BIN="${BLENDERPROC_BIN:-/workspace/miniconda/envs/gdrnpp/bin/blenderproc}"
LOCK_FILE="${LOG_ROOT}/render.lock"
STATE_FILE="${LOG_ROOT}/state.txt"

mkdir -p "$LOG_ROOT" "$REJECT_ROOT" "tmp/${DATASET_NAME}" "$(dirname "$OUTPUT_ROOT")"
export TMPDIR="$ROOT_DIR/tmp/${DATASET_NAME}"
exec 9>"$LOCK_FILE"
flock -n 9 || { echo "Another author-30k renderer owns $LOCK_FILE" >&2; exit 1; }

mark() {
  printf '[%s] %s\n' "$(date -Is)" "$1" | tee "$STATE_FILE"
}

trap 'status=$?; if (( status != 0 )); then mark "phase=failed exit=${status}"; fi' EXIT

scene_complete() {
  local scene="$OUTPUT_ROOT/$(printf '%06d' "$1")"
  [[ -d "$scene/rgb" && -d "$scene/depth" ]] || return 1
  [[ "$(find "$scene/rgb" -maxdepth 1 -type f -name '*.jpg' | wc -l)" -eq "$CHUNK_SIZE" ]] || return 1
  [[ "$(find "$scene/depth" -maxdepth 1 -type f -name '*.png' | wc -l)" -eq "$CHUNK_SIZE" ]] || return 1
  for file in scene_gt.json scene_gt_info.json scene_camera.json scene_gt_coco.json; do
    [[ -s "$scene/$file" ]] || return 1
  done
}

validate_scene() {
  local target_args=()
  if [[ "$AUTHOR_CAMERA" == "target_close" || "$AUTHOR_CAMERA" == "target_mix70" ]]; then
    target_args+=(
      --target-close
      --target-close-min-fraction "$TARGET_CLOSE_MIN_FRACTION"
      --target-close-min-per-object-fraction "$TARGET_CLOSE_MIN_PER_OBJECT_FRACTION"
    )
    if [[ "$AUTHOR_CAMERA" == "target_mix70" ]]; then
      target_args+=(
        --target-close-layout-cycle "$TARGET_CLOSE_LAYOUT_CYCLE"
        --target-close-layout-count "$TARGET_CLOSE_LAYOUT_COUNT"
        --views-per-layout "$VIEWS_PER_LAYOUT"
      )
    fi
  fi
  "$PYTHON_BIN" "$VALIDATOR" \
    --dataset-root "$OUTPUT_ROOT" \
    --scene-id "$1" \
    --domain author \
    --expected-frames "$CHUNK_SIZE" \
    --random-author-intrinsics \
    --min-useful-per-frame 1 \
    --report "$LOG_ROOT/chunk_$(printf '%02d' "$1")_validation.json" \
    "${target_args[@]}" \
    --quiet
}

if (( CHUNK_SIZE % VIEWS_PER_LAYOUT != 0 )); then
  echo "CHUNK_SIZE must be divisible by VIEWS_PER_LAYOUT" >&2
  exit 1
fi
LAYOUTS_PER_CHUNK=$((CHUNK_SIZE / VIEWS_PER_LAYOUT))
if [[ "$AUTHOR_CAMERA" == "target_mix70" ]] \
  && (( LAYOUTS_PER_CHUNK % TARGET_CLOSE_LAYOUT_CYCLE != 0 )); then
  echo "Layouts per chunk must be divisible by TARGET_CLOSE_LAYOUT_CYCLE" >&2
  exit 1
fi

cat > "datasets/BOP_DATASETS/${DATASET_NAME}/render_manifest.json" <<EOF
{
  "dataset_name": "${DATASET_NAME}",
  "images": $((TOTAL_CHUNKS * CHUNK_SIZE)),
  "domain": "author_like_physics",
  "intrinsics": "random YCBV UW/CMU, focal scale 0.82-1.18",
  "camera_mode": "${AUTHOR_CAMERA}",
  "camera_distribution": "70% near-pile views, 30% far-pile views; no single-object targeting",
  "ycbv_distractors_per_layout": ${YCBV_OBJECTS_PER_CHUNK},
  "lighting": "calibrated varied regimes",
  "object_materials": "texture-preserving DR; toothpaste texture=${TOOTHPASTE_TEXTURE_PATH}, two-sided material=${TOOTHPASTE_TWO_SIDED_MATERIAL}, white-face focus=${TOOTHPASTE_WHITE_FOCUS}, colored-face focus=${TOOTHPASTE_COLORED_FOCUS}; full/half egg-carton nuances 30% each, green apple 15%; author roughness/specular",
  "pear_pose_profile": "${PEAR_POSE_PROFILE}",
  "views_per_physics_layout": ${VIEWS_PER_LAYOUT},
  "reuse_after_render": "existing multidomain scenes 30-49 provide the remaining 20k"
}
EOF

for ((chunk = 0; chunk < TOTAL_CHUNKS; chunk++)); do
  if scene_complete "$chunk" && validate_scene "$chunk"; then
    echo "[$(date -Is)] chunk=$chunk already valid; skipping"
    continue
  fi

  scene_path="$OUTPUT_ROOT/$(printf '%06d' "$chunk")"
  if [[ -e "$scene_path" ]]; then
    rejected="$REJECT_ROOT/scene_$(printf '%02d' "$chunk")_partial_$(date '+%Y%m%d_%H%M%S')"
    echo "Moving partial/invalid scene to $rejected"
    mv "$scene_path" "$rejected"
  fi

  success=0
  for ((attempt = 1; attempt <= MAX_CHUNK_ATTEMPTS; attempt++)); do
    chunk_seed=$((SEED_BASE + chunk * LAYOUTS_PER_CHUNK + (attempt - 1) * 1000000))
    log_path="$LOG_ROOT/chunk_$(printf '%02d' "$chunk")_attempt${attempt}.log"
    : > "$log_path"
    render_status=0

    # The authors keep each physical arrangement for 25 camera views, then
    # resample the room texture, object materials and physics arrangement.
    # Separate BlenderProc invocations preserve that exact randomization rate.
    for ((layout = 0; layout < LAYOUTS_PER_CHUNK; layout++)); do
      seed=$((chunk_seed + layout))
      camera_mode="$AUTHOR_CAMERA"
      target_offset=$((chunk * CHUNK_SIZE + layout * VIEWS_PER_LAYOUT))
      if [[ "$AUTHOR_CAMERA" == "target_mix70" ]]; then
        cycle_position=$((layout % TARGET_CLOSE_LAYOUT_CYCLE))
        if (( cycle_position < TARGET_CLOSE_LAYOUT_COUNT )); then
          camera_mode="target_close"
          completed_cycles=$((layout / TARGET_CLOSE_LAYOUT_CYCLE))
          target_offset=$((
            chunk * (LAYOUTS_PER_CHUNK / TARGET_CLOSE_LAYOUT_CYCLE) * TARGET_CLOSE_LAYOUT_COUNT * VIEWS_PER_LAYOUT
            + completed_cycles * TARGET_CLOSE_LAYOUT_COUNT * VIEWS_PER_LAYOUT
            + cycle_position * VIEWS_PER_LAYOUT
          ))
        else
          camera_mode="pile_far"
        fi
      fi
      mark "phase=render chunk=${chunk}/${TOTAL_CHUNKS} layout=${layout}/${LAYOUTS_PER_CHUNK} camera=${camera_mode} attempt=${attempt} seed=${seed}"
      pose_args=()
      if [[ "$BALANCED_PEAR_POSES" == "1" ]]; then
        pose_args+=(
          --balanced-pear-poses
          --pear-pose-profile "$PEAR_POSE_PROFILE"
        )
      fi
      toothpaste_args=()
      if [[ "$TOOTHPASTE_TWO_SIDED_MATERIAL" == "1" ]]; then
        toothpaste_args+=(--toothpaste-two-sided-material)
      fi
      if [[ "$TOOTHPASTE_WHITE_FOCUS" == "1" ]]; then
        toothpaste_args+=(
          --toothpaste-white-focus
          --toothpaste-white-layout-cycle "$TOOTHPASTE_WHITE_LAYOUT_CYCLE"
          --toothpaste-white-layout-count "$TOOTHPASTE_WHITE_LAYOUT_COUNT"
          --toothpaste-white-min-cosine "$TOOTHPASTE_WHITE_MIN_COSINE"
        )
      fi
      if [[ -n "$TOOTHPASTE_TEXTURE_PATH" ]]; then
        toothpaste_args+=(--toothpaste-texture-path "$TOOTHPASTE_TEXTURE_PATH")
      fi
      if [[ "$TOOTHPASTE_COLORED_FOCUS" == "1" ]]; then
        toothpaste_args+=(
          --toothpaste-colored-focus
          --toothpaste-colored-layout-cycle "$TOOTHPASTE_COLORED_LAYOUT_CYCLE"
          --toothpaste-colored-layout-count "$TOOTHPASTE_COLORED_LAYOUT_COUNT"
          --toothpaste-colored-min-cosine "$TOOTHPASTE_COLORED_MIN_COSINE"
        )
      fi

      set +e
      "$BLENDERPROC_BIN" run tools/object_pipeline/render_ycbv33_multidomain_physics.py \
        --dataset-name "$DATASET_NAME" \
        --domain author \
        --num-images "$VIEWS_PER_LAYOUT" \
        --views-per-layout "$VIEWS_PER_LAYOUT" \
        --ycbv-objects-per-chunk "$YCBV_OBJECTS_PER_CHUNK" \
        --scene-size "$CHUNK_SIZE" \
        --seed "$seed" \
        --author-layout pile \
        --author-camera "$camera_mode" \
        --target-anchor-offset "$target_offset" \
        --intrinsics-mode author_random \
        --focal-scale-min 0.82 \
        --focal-scale-max 1.18 \
        --principal-jitter-x 16 \
        --principal-jitter-y 12 \
        --uw-intrinsics-probability 0.70 \
        --author-material-randomization \
        --object-domain-randomization \
        --object-dr-probability "$OBJECT_DR_PROBABILITY" \
        --object-neutralize-probability "$OBJECT_NEUTRALIZE_PROBABILITY" \
        --layout-offset $((chunk * LAYOUTS_PER_CHUNK + layout)) \
        "${pose_args[@]}" \
        "${toothpaste_args[@]}" \
        --author-lighting varied \
        --disable-custom-color-variants \
        --physics-min-time 3 \
        --physics-max-time 10 \
        --render-samples "$SAMPLES" \
        --gpu-only 2>&1 | tee -a "$log_path"
      render_status=${PIPESTATUS[0]}
      set -e

      if (( render_status != 0 )); then
        break
      fi
    done

    if (( render_status == 0 )) && scene_complete "$chunk" && validate_scene "$chunk"; then
      success=1
      break
    fi

    if [[ -e "$scene_path" ]]; then
      rejected="$REJECT_ROOT/scene_$(printf '%02d' "$chunk")_attempt${attempt}_$(date '+%Y%m%d_%H%M%S')"
      echo "Chunk $chunk failed; moving it to $rejected"
      mv "$scene_path" "$rejected"
    fi
  done

  if (( success == 0 )); then
    echo "Chunk $chunk failed all $MAX_CHUNK_ATTEMPTS attempts" >&2
    exit 1
  fi
done

scene_count="$(find "$OUTPUT_ROOT" -mindepth 1 -maxdepth 1 -type d -name '[0-9]*' | wc -l)"
if (( scene_count != TOTAL_CHUNKS )); then
  echo "Expected $TOTAL_CHUNKS scenes, found $scene_count" >&2
  exit 1
fi

mark "phase=complete chunks=${TOTAL_CHUNKS} images=$((TOTAL_CHUNKS * CHUNK_SIZE))"
echo "Author-like 30k render complete: $OUTPUT_ROOT"
