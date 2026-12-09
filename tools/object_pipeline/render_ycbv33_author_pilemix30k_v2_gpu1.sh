#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

DATASET_NAME="${DATASET_NAME:-ycbv33_author_pilemix70_newfocus_v2_30000}"
EXTERNAL_DATA_ROOT="${EXTERNAL_DATA_ROOT:-/media/diogo_martins/gdrnpp_data/datasets/${DATASET_NAME}}"
DATASET_LINK="datasets/BOP_DATASETS/${DATASET_NAME}"
GPU="${GPU:-1}"
MIN_EXTERNAL_FREE_GIB="${MIN_EXTERNAL_FREE_GIB:-35}"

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

available_kb="$(df -Pk "$EXTERNAL_DATA_ROOT" | awk 'NR == 2 {print $4}')"
if (( available_kb < MIN_EXTERNAL_FREE_GIB * 1024 * 1024 )); then
  echo "Less than ${MIN_EXTERNAL_FREE_GIB} GiB free on the external dataset volume" >&2
  exit 1
fi

# CUDA_VISIBLE_DEVICES maps physical GPU 1 to Blender's logical device 0.
export CUDA_VISIBLE_DEVICES="$GPU"
export LD_LIBRARY_PATH="/workspace/blender/runtime_debs/extracted/usr/lib/x86_64-linux-gnu:/workspace/miniconda/envs/gdrnpp/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYOPENGL_PLATFORM=egl
export DATASET_NAME
export AUTHOR_CAMERA=pile_mix70
export YCBV_OBJECTS_PER_CHUNK=4
export VIEWS_PER_LAYOUT=10
export OBJECT_DR_PROBABILITY=0.30
export OBJECT_NEUTRALIZE_PROBABILITY=0.25
export BALANCED_PEAR_POSES=1
export PEAR_POSE_PROFILE=upright50_lying50
export SEED_BASE="${SEED_BASE:-693000}"
export REJECT_ROOT="${REJECT_ROOT:-/media/diogo_martins/gdrnpp_data/rejected_renders/${DATASET_NAME}}"

exec bash tools/object_pipeline/render_ycbv33_author_authors30k.sh
