#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:-0}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CFG="configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_authors40e.py"
OUTPUT_DIR="output/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_authors40e"

cd "$ROOT"

python tools/object_pipeline/check_new_objects_multiclass_pose.py

EXTRA_ARGS=()
if [[ -s "${OUTPUT_DIR}/last_checkpoint" ]]; then
  echo "Existing checkpoint state found. Resuming training."
  EXTRA_ARGS+=(--resume)
else
  echo "No checkpoint state found. Starting training from scratch."
fi

exec ./core/gdrn_modeling/train_gdrn.sh "$CFG" "$GPU_ID" "${EXTRA_ARGS[@]}"
