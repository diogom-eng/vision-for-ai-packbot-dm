#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

DATASET_NAME="${DATASET_NAME:-ycbv33_toothpaste_colored_preview20_20261002}"
EXTERNAL_DATA_ROOT="${EXTERNAL_DATA_ROOT:-${SYNTHETIC_DATA_ROOT:-$ROOT_DIR/data/synthetic}/${DATASET_NAME}}"
DATASET_LINK="datasets/BOP_DATASETS/${DATASET_NAME}"
BLENDERPROC_BIN="${BLENDERPROC_BIN:-/workspace/miniconda/envs/gdrnpp/bin/blenderproc}"

mkdir -p "$(dirname "$EXTERNAL_DATA_ROOT")" "$EXTERNAL_DATA_ROOT" \
  "$(dirname "$DATASET_LINK")" "logs/$DATASET_NAME"
if [[ ! -e "$DATASET_LINK" && ! -L "$DATASET_LINK" ]]; then
  ln -s "$EXTERNAL_DATA_ROOT" "$DATASET_LINK"
fi
if find "$EXTERNAL_DATA_ROOT/train_pbr" -type f -print -quit 2>/dev/null | grep -q .; then
  echo "Preview dataset already contains files: $EXTERNAL_DATA_ROOT" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export LD_LIBRARY_PATH="/workspace/blender/runtime_debs/extracted/usr/lib/x86_64-linux-gnu:/workspace/miniconda/envs/gdrnpp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYOPENGL_PLATFORM=egl

"$BLENDERPROC_BIN" run tools/object_pipeline/render_ycbv33_multidomain_physics.py \
  --dataset-name "$DATASET_NAME" \
  --domain author \
  --num-images 20 \
  --views-per-layout 10 \
  --ycbv-objects-per-chunk 4 \
  --scene-size 20 \
  --seed 1022000 \
  --author-layout pile \
  --author-camera pile_mix70 \
  --intrinsics-mode author_random \
  --author-material-randomization \
  --object-domain-randomization \
  --object-dr-probability 0.30 \
  --object-neutralize-probability 0.25 \
  --toothpaste-texture-path datasets/BOP_DATASETS/ycbv_extra_objects_textured/models/obj_000024_blue_red.jpg \
  --toothpaste-colored-focus \
  --toothpaste-colored-layout-cycle 10 \
  --toothpaste-colored-layout-count 10 \
  --toothpaste-colored-min-cosine 0.45 \
  --author-lighting varied \
  --disable-custom-color-variants \
  --physics-min-time 3 \
  --physics-max-time 10 \
  --render-samples 24 \
  --gpu-only 2>&1 | tee "logs/$DATASET_NAME/render.log"

echo "$EXTERNAL_DATA_ROOT/train_pbr/000000"
