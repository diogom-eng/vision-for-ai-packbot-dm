#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${ROOT:-$HOME/projects/gdrnpp_bop2022}"
CONDA_ROOT="${CONDA_ROOT:-/workspace/miniconda}"
GPU_ID="${GPU_ID:-0}"
BATCH_SIZE="${BATCH_SIZE:-12}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_STEPS="${MAX_STEPS:-200000}"
OUTPUT_DIR="${OUTPUT_DIR:-/media/diogo_martins/gdrnpp_data/refiner/ycbv_new12_rgbd}"
RESUME_STEP="${RESUME_STEP:-}"
AUTO_RESUME="${AUTO_RESUME:-1}"

source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate gdrnpp
cd "$ROOT/third_party/gdrnpp_pose_refine"

mkdir -p "$OUTPUT_DIR"
if [[ -z "$RESUME_STEP" && "$AUTO_RESUME" == "1" && -f "$OUTPUT_DIR/latest_state.json" ]]; then
  RESUME_STEP="latest"
fi
timestamp="$(date +%Y%m%d_%H%M%S)"
log_path="$OUTPUT_DIR/train_${timestamp}.log"

args=(
  train.py
  --dataset ycbv_new12
  --pbr_only
  --batch_size "$BATCH_SIZE"
  --ds_workers "$NUM_WORKERS"
  --num_inner_loops 10
  --num_solver_steps 3
  --max_steps "$MAX_STEPS"
  --output_dir "$OUTPUT_DIR"
  --no_spawn
)

if [[ -n "$RESUME_STEP" ]]; then
  args+=(--resume_step "$RESUME_STEP")
else
  args+=(--load_weights model_weights/refiner/ycbv_rgbd.pth)
fi

echo "GPU: $GPU_ID"
echo "Batch/workers: $BATCH_SIZE/$NUM_WORKERS"
echo "Output: $OUTPUT_DIR"
echo "Log: $log_path"
if [[ -n "$RESUME_STEP" ]]; then
  echo "Resuming from step: $RESUME_STEP"
else
  echo "Initializing from official YCB-V RGB-D refiner"
fi

CUDA_VISIBLE_DEVICES="$GPU_ID" PYTHONUNBUFFERED=1 \
  python "${args[@]}" 2>&1 | tee "$log_path"
