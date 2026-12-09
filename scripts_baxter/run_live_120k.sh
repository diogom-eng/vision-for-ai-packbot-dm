#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
POSE_JSON="${BAXTER_POSES_JSON:-$HOME/live_poses.json}"
YCBV_GDRN_CKPT="${YCBV_GDRN_CKPT:-}"
YCBV_MODELS_DIR="${YCBV_MODELS_DIR:-$ROOT/datasets/BOP_DATASETS/ycbv/models}"
cd "$ROOT"

if [[ -z "$YCBV_GDRN_CKPT" || ! -f "$YCBV_GDRN_CKPT" ]]; then
  echo "Set YCBV_GDRN_CKPT to the authors' YCB-V pose checkpoint." >&2
  exit 2
fi
if [[ ! -f "$ROOT/models/detector_120k.pth" || ! -f "$ROOT/models/pose_120k.pth" ]]; then
  echo "Missing released model weights. Run git lfs pull." >&2
  exit 2
fi
if [[ ! -d "$YCBV_MODELS_DIR" ]]; then
  echo "Missing official YCB-V meshes. Set YCBV_MODELS_DIR." >&2
  exit 2
fi

mkdir -p "$(dirname "$POSE_JSON")"
source_args=(--live)
if [[ -n "${BAXTER_BAG:-}" ]]; then
  source_args=(--bag "$BAXTER_BAG" --max-frames "${BAXTER_MAX_FRAMES:-1}")
fi
display_args=()
if [[ "${HEADLESS:-0}" == "1" ]]; then
  display_args+=(--no-display)
fi

exec "$PYTHON" my_test_scene/run_bag_yolox_33_classaware_pose_hulls_filtered.py \
  "${source_args[@]}" \
  --exclude-obj-ids "${BAXTER_EXCLUDED_OBJ_IDS:-16,11}" \
  --live-poses-json "$POSE_JSON" \
  --no-save-video \
  --ycbv-models-dir "$YCBV_MODELS_DIR" \
  --show-performance \
  --width 640 --height 480 --fps 30 --frame-step 1 \
  --yolo-config configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_safe_train45k_val5k_bs32.py \
  --yolo-ckpt models/detector_120k.pth \
  --ycbv-gdrn-ckpt "$YCBV_GDRN_CKPT" \
  --custom-gdrn-config configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_11_no_peach_corpus120k_balancedval_scratch40e_bs32_pose_safe_v3.py \
  --custom-gdrn-ckpt models/pose_120k.pth \
  --custom-model-obj-ids 22,23,24,25,26,27,28,29,30,32,33 \
  --extra-obj-ids 22,23,24,25,26,27,28,29,30,32,33 \
  --ycbv-use-pnp \
  --depth-refine sensor \
  --sensor-depth-obj-ids 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,32,33 \
  --det-score-thr 0.75 \
  --det-track-score-thr 0.65 \
  --min-box-size 14 \
  --max-dets-per-class 3 \
  --max-dets-per-object-overrides '23:1,24:1,25:1,26:1,10:3' \
  --class-hysteresis-groups '22,27' \
  --class-switch-confirm-frames 3 \
  --class-lock-min-hits 5 \
  --track-min-hits 3 \
  --table-roi-norm '0.03,0.12,0.97,0.97' \
  --table-roi-mode filter \
  --extra-use-pnp \
  --custom-pnp-obj-ids 23,24,25,26 \
  --pnp-fallback-to-direct \
  --pnp-direct-fallback-obj-ids 25,26 \
  --stable-support-obj-ids 25,26 \
  --table-height-filter \
  --disable-pear-lying-direction-correction \
  --rotation-gate-obj-ids 1,2,3,4,5,6,8,9,10,12,15,23,24,25,26,30 \
  --track-hold-overrides '23:8,24:8,25:5,30:5' \
  --local-z-flip-obj-ids 24 \
  --translation-ema-overrides '23:0.15,24:0.15,25:0.15,30:0.15' \
  --rotation-slerp-overrides '23:0.10,24:0.10,25:0.10,30:0.10' \
  "${display_args[@]}"
