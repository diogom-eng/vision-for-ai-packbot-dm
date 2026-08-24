#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 BAG_PATH YOLO_CHECKPOINT [extra inference arguments...]" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BAG_PATH="$1"
YOLO_CHECKPOINT="$2"
shift 2

if [[ ! -f "$BAG_PATH" ]]; then
  echo "Bag not found: $BAG_PATH" >&2
  exit 1
fi

if [[ ! -f "$YOLO_CHECKPOINT" ]]; then
  echo "YOLO checkpoint not found: $YOLO_CHECKPOINT" >&2
  exit 1
fi

CONDA_SH="${CONDA_SH:-/home/diogomartins/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-gdrnpp}"

if [[ -f "$CONDA_SH" ]]; then
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
fi

cd "$ROOT_DIR"

BAG_STEM="$(basename "${BAG_PATH%.bag}")"
START_FRAME="${START_FRAME:-0}"
DEPTH_MODE="${DEPTH_MODE:-fast}"
OUTPUT_DIR="output/pose_depth_ablation/${BAG_STEM}_start${START_FRAME}_n300"
mkdir -p "$OUTPUT_DIR"

COMMON_ARGS=(
  --bag "$BAG_PATH"
  --yolo-ckpt "$YOLO_CHECKPOINT"
  --new-objects-only
  --raw-model-output
  --det-score-thr 0.65
  --start-frame "$START_FRAME"
  --max-frames 300
  --no-display
)

if [[ -s "$OUTPUT_DIR/direct_gdrn.mp4" && -s "$OUTPUT_DIR/direct_gdrn.json" ]]; then
  echo "[1/3] Direct GDRN outputs already exist; skipping."
else
  echo "[1/3] Direct GDRN baseline: depth refinement disabled"
  python my_test_scene/run_bag_yolox_33_classaware_pose_hulls.py \
    "${COMMON_ARGS[@]}" \
    --depth-refine off \
    --save-video "$OUTPUT_DIR/direct_gdrn.mp4" \
    --save-results-json "$OUTPUT_DIR/direct_gdrn.json" \
    "$@"
fi

if [[ -s "$OUTPUT_DIR/${DEPTH_MODE}_depth_refined.mp4" && -s "$OUTPUT_DIR/${DEPTH_MODE}_depth_refined.json" ]]; then
  echo "[2/3] ${DEPTH_MODE} depth outputs already exist; skipping."
else
  echo "[2/3] GDRN with aligned RealSense depth mode: $DEPTH_MODE"
  python my_test_scene/run_bag_yolox_33_classaware_pose_hulls.py \
    "${COMMON_ARGS[@]}" \
    --depth-refine "$DEPTH_MODE" \
    --depth-refine-iterations 2 \
    --save-video "$OUTPUT_DIR/${DEPTH_MODE}_depth_refined.mp4" \
    --save-results-json "$OUTPUT_DIR/${DEPTH_MODE}_depth_refined.json" \
    "$@"
fi

echo "[3/3] Writing comparison report"
python my_test_scene/compare_pose_depth_ablation.py \
  --direct "$OUTPUT_DIR/direct_gdrn.json" \
  --depth "$OUTPUT_DIR/${DEPTH_MODE}_depth_refined.json" \
  --output "$OUTPUT_DIR/${DEPTH_MODE}_comparison.md"

echo
echo "Finished. Results:"
echo "  $OUTPUT_DIR/direct_gdrn.mp4"
echo "  $OUTPUT_DIR/${DEPTH_MODE}_depth_refined.mp4"
echo "  $OUTPUT_DIR/${DEPTH_MODE}_comparison.md"
