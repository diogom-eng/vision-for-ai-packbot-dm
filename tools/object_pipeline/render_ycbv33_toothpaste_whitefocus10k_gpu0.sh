#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export DATASET_NAME="${DATASET_NAME:-ycbv33_author_pilemix70_toothpaste_whitefocus_10000}"
EXTERNAL_DATA_ROOT="${EXTERNAL_DATA_ROOT:-/media/diogo_martins/gdrnpp_data/datasets/${DATASET_NAME}}"
DATASET_LINK="datasets/BOP_DATASETS/${DATASET_NAME}"
GPU="${GPU:-0}"

mkdir -p "$(dirname "$EXTERNAL_DATA_ROOT")" "$EXTERNAL_DATA_ROOT" "$(dirname "$DATASET_LINK")"
if [[ -L "$DATASET_LINK" ]]; then
  [[ "$(readlink -f "$DATASET_LINK")" == "$(readlink -f "$EXTERNAL_DATA_ROOT")" ]] || {
    echo "Dataset link points elsewhere: $DATASET_LINK" >&2
    exit 1
  }
elif [[ -e "$DATASET_LINK" ]]; then
  echo "Dataset path exists and is not a symlink: $DATASET_LINK" >&2
  exit 1
else
  ln -s "$EXTERNAL_DATA_ROOT" "$DATASET_LINK"
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export LD_LIBRARY_PATH="/workspace/blender/runtime_debs/extracted/usr/lib/x86_64-linux-gnu:/workspace/miniconda/envs/gdrnpp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYOPENGL_PLATFORM=egl
export AUTHOR_CAMERA=pile_mix70
export YCBV_OBJECTS_PER_CHUNK=4
export VIEWS_PER_LAYOUT=10
export CHUNK_SIZE=1000
export TOTAL_CHUNKS=10
export OBJECT_DR_PROBABILITY=0.30
export OBJECT_NEUTRALIZE_PROBABILITY=0.25
export BALANCED_PEAR_POSES=0
export TOOTHPASTE_TWO_SIDED_MATERIAL=1
export TOOTHPASTE_WHITE_FOCUS=1
export TOOTHPASTE_WHITE_LAYOUT_CYCLE=10
export TOOTHPASTE_WHITE_LAYOUT_COUNT=7
export TOOTHPASTE_WHITE_MIN_COSINE=0.35
export SEED_BASE="${SEED_BASE:-823000}"
export REJECT_ROOT="${REJECT_ROOT:-/media/diogo_martins/gdrnpp_data/rejected_renders/${DATASET_NAME}}"

exec bash tools/object_pipeline/render_ycbv33_author_authors30k.sh
