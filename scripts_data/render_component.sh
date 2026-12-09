#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPONENT="${1:-}"
MODE="${2:-}"
if [[ -z "$COMPONENT" || ( -n "$MODE" && "$MODE" != --print ) ]]; then
  echo "Usage: SYNTHETIC_DATA_ROOT=/absolute/path $0 COMPONENT [--print]" >&2
  echo "Components: multidomain_50k author_randomized_30k pilemix_v1_30k pilemix_v2_30k toothpaste_white_10k toothpaste_blue_red_10k independent_evaluation_10k" >&2
  exit 2
fi

case "$COMPONENT" in
  multidomain_50k)
    DATASET_NAME=ycbv33_multidomain_physics_50000
    LAUNCHER=tools/object_pipeline/render_ycbv33_multidomain_physics_50k.sh ;;
  author_randomized_30k)
    DATASET_NAME=ycbv33_author_authors_randomized_30000
    LAUNCHER=tools/object_pipeline/render_ycbv33_author_authors30k.sh ;;
  pilemix_v1_30k)
    DATASET_NAME=ycbv33_author_pilemix70_newfocus_30000
    LAUNCHER=tools/object_pipeline/render_ycbv33_author_pilemix30k.sh ;;
  pilemix_v2_30k)
    DATASET_NAME=ycbv33_author_pilemix70_newfocus_v2_30000
    LAUNCHER=tools/object_pipeline/render_ycbv33_author_pilemix30k_v2_gpu1.sh ;;
  toothpaste_white_10k)
    DATASET_NAME=ycbv33_author_pilemix70_toothpaste_whitefocus_10000
    LAUNCHER=tools/object_pipeline/render_ycbv33_toothpaste_whitefocus10k_gpu0.sh ;;
  toothpaste_blue_red_10k)
    DATASET_NAME=ycbv33_author_pilemix70_toothpaste_blue_red_10000
    LAUNCHER=tools/object_pipeline/render_ycbv33_toothpaste_blue_red_10k_gpu0.sh ;;
  independent_evaluation_10k)
    DATASET_NAME=ycbv33_independent_val10k_20261009
    LAUNCHER=tools/object_pipeline/render_ycbv33_independent_val10k.sh ;;
  *) echo "Unknown component: $COMPONENT" >&2; exit 2 ;;
esac

: "${SYNTHETIC_DATA_ROOT:?Set SYNTHETIC_DATA_ROOT to an absolute, writable dataset volume}"
if [[ "$SYNTHETIC_DATA_ROOT" != /* ]]; then
  echo "SYNTHETIC_DATA_ROOT must be an absolute path" >&2
  exit 2
fi

export DATASET_NAME
export GPU="${GPU:-0}"
export EXTERNAL_DATA_ROOT="$SYNTHETIC_DATA_ROOT/$DATASET_NAME"
export DATA_ROOT="$EXTERNAL_DATA_ROOT"
export REJECT_ROOT="$SYNTHETIC_DATA_ROOT/rejected/$DATASET_NAME"
export PYTHON_BIN="${PYTHON_BIN:-python}"
export BLENDERPROC_BIN="${BLENDERPROC_BIN:-blenderproc}"

if [[ "$MODE" == --print ]]; then
  printf 'Component: %s\nDataset: %s\nLauncher: %s\nDestination: %s\nGPU: %s\n' \
    "$COMPONENT" "$DATASET_NAME" "$LAUNCHER" "$EXTERNAL_DATA_ROOT" "$GPU"
  exit 0
fi

command -v "$PYTHON_BIN" >/dev/null
command -v "$BLENDERPROC_BIN" >/dev/null

mkdir -p "$EXTERNAL_DATA_ROOT" "$(dirname "$REJECT_ROOT")"
DATASET_LINK="$ROOT/datasets/BOP_DATASETS/$DATASET_NAME"
if [[ -L "$DATASET_LINK" ]]; then
  if [[ "$(readlink -f "$DATASET_LINK")" != "$(readlink -f "$EXTERNAL_DATA_ROOT")" ]]; then
    echo "Existing dataset link points elsewhere: $DATASET_LINK" >&2
    exit 1
  fi
elif [[ -e "$DATASET_LINK" ]]; then
  echo "Dataset path already exists and is not a symlink: $DATASET_LINK" >&2
  exit 1
else
  ln -s "$EXTERNAL_DATA_ROOT" "$DATASET_LINK"
fi

cd "$ROOT"
exec bash "$LAUNCHER"
