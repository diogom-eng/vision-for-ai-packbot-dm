#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GPU_ID="${1:-0}"

TRAIN_ITEMS=(
  "orange_centered|configs/gdrn/ycbvOrangePbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_orange/017_orange_centered_pose_safe_50000.py"
  "toothbrush|configs/gdrn/ycbvExtraPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_extra/102_toothbrush.py"
  "half_egg_carton|configs/gdrn/ycbvExtraPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_extra/100_half_egg_carton.py"
  "apple|configs/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit/027_apple.py"
  "lemon|configs/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit/028_lemon.py"
  "strawberry|configs/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit/029_strawberry.py"
  "pear|configs/gdrn/ycbvFruitPbrSO/convnext_AugCosyAAEGray_DMask_amodalClipBox_ycbv_fruit/030_pear.py"
)

STOP_REQUESTED=0
CURRENT_NAME=""
CURRENT_PID=""

on_interrupt() {
  echo
  echo "[sequence] Interrupt received."
  if [[ -n "$CURRENT_NAME" && -n "$CURRENT_PID" ]]; then
    echo "[sequence] Will stop after current training finishes: $CURRENT_NAME"
    echo "[sequence] You can rerun this script later and it will resume."
  else
    echo "[sequence] No active training. Exiting now."
    exit 130
  fi
  STOP_REQUESTED=1
}

trap on_interrupt INT TERM

read_output_dir() {
  local cfg="$1"
  python - "$cfg" <<'PY'
import re
import sys

cfg_path = sys.argv[1]
text = open(cfg_path, "r", encoding="utf-8").read()
match = re.search(r'^OUTPUT_DIR\s*=\s*"([^"]+)"', text, re.M)
if not match:
    raise SystemExit(f"Could not find OUTPUT_DIR in {cfg_path}")
print(match.group(1))
PY
}

should_run_item() {
  local name="$1"
  if [[ $# -eq 1 ]]; then
    return 0
  fi

  shift
  local selected
  for selected in "$@"; do
    if [[ "$selected" == "$name" ]]; then
      return 0
    fi
  done
  return 1
}

echo "[sequence] Repo root: $REPO_ROOT"
echo "[sequence] GPU: $GPU_ID"
echo "[sequence] Resume mode: enabled"
echo "[sequence] Batch size / workers come from each config (currently 32 / 4)."
echo

for item in "${TRAIN_ITEMS[@]}"; do
  IFS="|" read -r name cfg <<<"$item"

  if ! should_run_item "$name" "${@:2}"; then
    echo "[sequence] Skipping $name because it was not selected."
    continue
  fi

  if [[ ! -f "$cfg" ]]; then
    echo "[sequence] Missing config for $name: $cfg"
    exit 1
  fi

  output_dir="$(read_output_dir "$cfg")"

  if [[ -f "$output_dir/model_final.pth" ]]; then
    echo "[sequence] $name already finished. Skipping."
    continue
  fi

  CURRENT_NAME="$name"
  echo
  echo "[sequence] Starting $name"
  echo "[sequence] Config: $cfg"
  echo "[sequence] Output: $output_dir"

  ./core/gdrn_modeling/train_gdrn.sh "$cfg" "$GPU_ID" --resume &
  CURRENT_PID="$!"

  set +e
  wait "$CURRENT_PID"
  train_status="$?"
  set -e

  CURRENT_PID=""
  CURRENT_NAME=""

  if [[ "$train_status" -ne 0 ]]; then
    echo "[sequence] Training failed with exit code $train_status"
    exit "$train_status"
  fi

  if [[ $STOP_REQUESTED -eq 1 ]]; then
    echo
    echo "[sequence] Stopping here as requested."
    exit 130
  fi
done

echo
echo "[sequence] All requested trainings have finished."
