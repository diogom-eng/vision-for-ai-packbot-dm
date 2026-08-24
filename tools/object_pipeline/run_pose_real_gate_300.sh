#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

NEW_CHECKPOINT="${1:?Usage: $0 /path/to/new_epoch5_checkpoint.pth}"
OLD_CHECKPOINT="${OLD_CHECKPOINT:-output/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_authors40e/model_final.pth}"
BAG="${BAG:-my_test_scene/rosbags/packbot/20260619_185742.bag}"
OUT="${OUT:-output/pose_epoch5_gate_real/20260619_185742_start900_n300}"
YOLO_CONFIG="configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_orange_extra_fruit_33_pose_safe_50000_pbr_safe_train45k_val5k_bs32.py"
YOLO_CHECKPOINT="output/checkpoints/yolox_33/model_final.pth"
GDRN_CONFIG="configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_authors40e_inference.py"

for path in "$NEW_CHECKPOINT" "$OLD_CHECKPOINT" "$BAG" "$YOLO_CONFIG" "$YOLO_CHECKPOINT" "$GDRN_CONFIG"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done
mkdir -p "$OUT"

run_model() {
  local label="$1"
  local checkpoint="$2"
  echo "=== $label: $checkpoint ==="
  python my_test_scene/run_bag_yolox_33_classaware_pose_hulls.py \
    --bag "$BAG" \
    --yolo-config "$YOLO_CONFIG" \
    --yolo-ckpt "$YOLO_CHECKPOINT" \
    --custom-gdrn-config "$GDRN_CONFIG" \
    --custom-gdrn-ckpt "$checkpoint" \
    --new-objects-only \
    --extra-obj-ids 22,23,24,25,26,27,28,29,30,31,32,33 \
    --depth-refine sensor \
    --raw-model-output \
    --packbot-185742-table-roi \
    --table-roi-mode crop \
    --det-score-thr 0.65 \
    --start-frame 900 \
    --max-frames 300 \
    --save-video "$OUT/${label}.mp4" \
    --save-results-json "$OUT/${label}.json" \
    --no-display \
    2>&1 | tee "$OUT/${label}.log"
}

# No PnP, tracking, smoothing or pose rejection is enabled here. Both runs use
# the same detections and sensor-depth translation, isolating learned rotation.
run_model old_40e "$OLD_CHECKPOINT"
run_model new_epoch5 "$NEW_CHECKPOINT"

if command -v ffmpeg >/dev/null 2>&1; then
  ffmpeg -y -i "$OUT/old_40e.mp4" -i "$OUT/new_epoch5.mp4" \
    -filter_complex "[0:v][1:v]hstack=inputs=2[v]" -map "[v]" \
    -c:v libx264 -crf 20 -preset veryfast "$OUT/old_vs_new_side_by_side.mp4"
fi

echo "Real gate complete: $OUT"
