#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
CONFIG_ROOT="configs/gdrn/ycbvExtraPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_extra"
CONFIGS=(
  "102_toothbrush.py"
  "103_toothpaste.py"
  "100_egg_carton.py"
  "100_half_egg_carton.py"
)

for config in "${CONFIGS[@]}"; do
  echo "============================================================"
  echo "Starting GDRN training: ${config}"
  echo "Time: $(date)"
  echo "============================================================"
  ./core/gdrn_modeling/train_gdrn.sh "${CONFIG_ROOT}/${config}" "$GPU_ID"
done
