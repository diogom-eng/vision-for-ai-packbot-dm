#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

export DATASET_NAME="${DATASET_NAME:-ycbv33_author_targetclose_30000}"
export AUTHOR_CAMERA=pile_mix70
export YCBV_OBJECTS_PER_CHUNK="${YCBV_OBJECTS_PER_CHUNK:-4}"
export VIEWS_PER_LAYOUT="${VIEWS_PER_LAYOUT:-10}"
export OBJECT_DR_PROBABILITY="${OBJECT_DR_PROBABILITY:-0.30}"
export OBJECT_NEUTRALIZE_PROBABILITY="${OBJECT_NEUTRALIZE_PROBABILITY:-0.25}"
export BALANCED_PEAR_POSES=1
export SEED_BASE="${SEED_BASE:-393000}"

exec bash tools/object_pipeline/render_ycbv33_author_authors30k.sh
