#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: $0 BAG [OUTPUT_VIDEO] [OUTPUT_JSON] | --live [OUTPUT_JSON]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
if [[ "$1" == "--live" ]]; then
  if [[ $# -gt 2 ]]; then
    echo "Usage: $0 --live [OUTPUT_JSON]" >&2
    exit 2
  fi
  SOURCE_ARGS=(--live --no-save-video)
  RESULTS="${2:-$ROOT/output/live_results.json}"
  WIDTH="${WIDTH:-640}"
  HEIGHT="${HEIGHT:-480}"
else
  VIDEO="${2:-$ROOT/output/postprocess_v5.mp4}"
  RESULTS="${3:-${VIDEO%.*}.json}"
  SOURCE_ARGS=(--bag "$1" --save-video "$VIDEO")
  WIDTH="${WIDTH:-1280}"
  HEIGHT="${HEIGHT:-720}"
fi

cd "$ROOT"

exec "$PYTHON" my_test_scene/run_bag_yolox_33_classaware_pose_hulls.py \
  "${SOURCE_ARGS[@]}" \
  --new-objects-only \
  --no-display \
  --show-performance \
  --draw-pose-axes \
  --width "$WIDTH" \
  --height "$HEIGHT" \
  --fps "${FPS:-30}" \
  --frame-step 1 \
  --start-frame "${START_FRAME:-0}" \
  --max-frames "${MAX_FRAMES:-0}" \
  --save-results-json "$RESULTS" \
  --yolo-config configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_safe_train45k_val5k_bs32.py \
  --yolo-ckpt "${YOLO_CKPT:-models/detector_120k.pth}" \
  --custom-gdrn-config "${CUSTOM_GDRN_CONFIG:-configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_11_no_peach_corpus120k_balancedval_scratch40e_bs32_pose_safe_v3.py}" \
  --custom-gdrn-ckpt "${CUSTOM_GDRN_CKPT:-models/pose_120k.pth}" \
  --custom-model-obj-ids "${CUSTOM_MODEL_OBJ_IDS:-22,23,24,25,26,27,28,29,30,32,33}" \
  --extra-obj-ids 22,23,24,25,26,27,28,29,30,32,33 \
  --depth-refine sensor \
  --sensor-depth-obj-ids 22,23,24,25,26,27,28,29,30,32,33 \
  --det-score-thr 0.60 \
  --det-track-score-thr 0.45 \
  --det-score-overrides 24:0.20 \
  --det-track-score-overrides 24:0.12 \
  --max-dets-per-class 5 \
  --max-dets-per-object-overrides 23:1,24:1,25:1,26:1 \
  --class-hysteresis-groups '22,27' \
  --class-switch-confirm-frames 3 \
  --class-lock-min-hits 5 \
  --custom-pnp-obj-ids "${CUSTOM_PNP_OBJ_IDS:-23,24,25,26}" \
  --local-pnp-refine-obj-ids "${LOCAL_PNP_REFINE_OBJ_IDS:-}" \
  --local-pnp-refine-max-angle-deg "${LOCAL_PNP_REFINE_MAX_ANGLE_DEG:-12}" \
  --local-pnp-refine-min-improvement "${LOCAL_PNP_REFINE_MIN_IMPROVEMENT:-0.02}" \
  --local-pnp-refine-max-points "${LOCAL_PNP_REFINE_MAX_POINTS:-400}" \
  --pnp-fallback-to-direct \
  --pnp-direct-fallback-obj-ids 25,26 \
  --stable-support-obj-ids 23,24,25,26 \
  --stable-support-temporal-weight-overrides 23:0.5,24:0.5,25:0.8,26:0.8 \
  --stable-support-max-rotation-jump-overrides 23:30,24:30,25:22,26:22 \
  --disable-pear-lying-direction-correction \
  --local-z-flip-obj-ids "${LOCAL_Z_FLIP_OBJ_IDS-}" \
  --pose-growth-overrides 23:1.0,24:1.4,30:1.5 \
  --rotation-gate-obj-ids 23,24,25,26,28,29 \
  --rotation-gate-max-jump-overrides 23:30,24:30,25:22,26:22,28:25,29:25 \
  --rotation-gate-confirm-frames-overrides 23:2,24:2,25:2,26:2,28:3,29:3 \
  --rotation-gate-confirm-angle-overrides 23:15,24:15,25:12,26:12,28:15,29:15 \
  --track-hold-overrides 23:8,24:10,25:5,26:5,28:4,29:4,32:4 \
  --translation-ema-overrides 23:0.20,24:0.20,25:0.20,26:0.22,28:0.18,29:0.18,32:0.20 \
  --rotation-slerp-overrides 23:0.18,24:0.15,25:0.20,26:0.25,28:0.12,29:0.12,32:0.18 \
  --mesh-scale-overrides 32:1.14
