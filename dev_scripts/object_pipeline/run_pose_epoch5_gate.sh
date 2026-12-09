#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

GPU="${GPU:-0}"
POLL_SECONDS="${POLL_SECONDS:-30}"
CONFIG="configs/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_realsense_physics_45k_authors40e.py"
OUTPUT_DIR="output/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_realsense_physics_45k_authors40e"
OLD_CHECKPOINT="output/gdrn/ycbvNewPbr/convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/new_objects_12_authors40e/model_final.pth"
DATASET_ROOT="datasets/BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr"
GATE_DIR="$OUTPUT_DIR/epoch5_gate"
LOG="$GATE_DIR/gate.log"

mkdir -p "$GATE_DIR"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date '+%F %T')] Waiting for the first retained epoch-5 checkpoint."
while true; do
  NEW_CHECKPOINT="$(find "$OUTPUT_DIR" -maxdepth 1 -type f -name 'model_[0-9]*.pth' -printf '%T@ %p\n' 2>/dev/null | sort -n | head -1 | cut -d' ' -f2-)"
  if [[ -n "$NEW_CHECKPOINT" ]]; then
    size_before="$(stat -c %s "$NEW_CHECKPOINT")"
    sleep 45
    size_after="$(stat -c %s "$NEW_CHECKPOINT")"
    if [[ "$size_before" == "$size_after" && "$size_after" -gt 100000000 ]]; then
      break
    fi
  fi
  sleep "$POLL_SECONDS"
done

echo "[$(date '+%F %T')] Stable checkpoint found: $NEW_CHECKPOINT"

# Stop only the Python trainer after its checkpoint is safely closed. The
# enclosing pipeline exits because it uses set -e; the checkpoint remains resumable.
launcher_pid="$(pgrep -f "bash ./core/gdrn_modeling/train_gdrn.sh $CONFIG $GPU" | head -1 || true)"
trainer_pid=""
if [[ -n "$launcher_pid" ]]; then
  trainer_pid="$(pgrep -P "$launcher_pid" | head -1 || true)"
fi
if [[ -n "$trainer_pid" ]]; then
  echo "[$(date '+%F %T')] Pausing trainer PID $trainer_pid after epoch-5 save."
  kill -INT "$trainer_pid"
  for _ in $(seq 1 120); do
    kill -0 "$trainer_pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$trainer_pid" 2>/dev/null; then
    echo "Trainer did not exit after SIGINT; sending SIGTERM."
    kill -TERM "$trainer_pid"
  fi
else
  echo "No active trainer process found; continuing with evaluation."
fi

while nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; do
  echo "[$(date '+%F %T')] Waiting for GPU process to exit."
  sleep 10
done

evaluate_checkpoint() {
  local label="$1"
  local checkpoint="$2"
  local stem
  stem="$(basename "${checkpoint%.pth}")"
  local metrics_dir="$GATE_DIR/$label"
  mkdir -p "$metrics_dir"

  if [[ -s "$metrics_dir/summary.json" && -s "$metrics_dir/per_object.csv" ]]; then
    echo "[$(date '+%F %T')] Reusing completed pose metrics for $label: $metrics_dir/summary.json"
    return 0
  fi

  local csv_path
  csv_path=""
  if [[ -d "$OUTPUT_DIR/inference_$stem" ]]; then
    csv_path="$(find "$OUTPUT_DIR/inference_$stem" -type f -name '*.csv' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
  fi
  if [[ -n "$csv_path" && -f "$csv_path" ]]; then
    echo "[$(date '+%F %T')] Reusing existing val5k predictions for $label: $csv_path"
  else
    echo "[$(date '+%F %T')] Running val5k inference for $label: $checkpoint"
    ./core/gdrn_modeling/test_gdrn.sh "$CONFIG" "$GPU" "$checkpoint" \
      2>&1 | tee "$metrics_dir/inference.log"
    if [[ -d "$OUTPUT_DIR/inference_$stem" ]]; then
      csv_path="$(find "$OUTPUT_DIR/inference_$stem" -type f -name '*.csv' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
    fi
  fi
  if [[ -z "$csv_path" || ! -f "$csv_path" ]]; then
    echo "No BOP CSV found for $label under $OUTPUT_DIR/inference_$stem" >&2
    exit 1
  fi

  echo "[$(date '+%F %T')] Calculating MSSD/MSPD/VSD for $label with the validated Xvfb renderer."
  if ! xvfb-run -a -s "-screen 0 640x480x24" python tools/object_pipeline/evaluate_bop_pose_val.py \
      --predictions "$csv_path" \
      --dataset-root "$DATASET_ROOT" \
      --scene-ids 45-49 \
      --obj-ids 22,23,24,25,26,27,28,29,30,31,32,33 \
      --metrics mssd,mspd,vsd \
      --model-units meters \
      --renderer-type python \
      --output "$metrics_dir" \
      2>&1 | tee "$metrics_dir/metrics_python.log"; then
    if [[ -s "$metrics_dir/summary.json" && -s "$metrics_dir/per_object.csv" ]]; then
      echo "Renderer returned non-zero after writing complete metrics; accepting the verified outputs."
    else
      return 1
    fi
  fi
}

evaluate_checkpoint old_40e "$OLD_CHECKPOINT"
evaluate_checkpoint new_epoch5 "$NEW_CHECKPOINT"

python tools/object_pipeline/compare_pose_gate_metrics.py \
  --old "$GATE_DIR/old_40e/summary.json" \
  --new "$GATE_DIR/new_epoch5/summary.json" \
  --output-dir "$GATE_DIR"

printf '%s\n' "$NEW_CHECKPOINT" > "$GATE_DIR/new_checkpoint.txt"
echo "[$(date '+%F %T')] Gate complete. Read $GATE_DIR/comparison.md"
echo "The training remains paused. Resume only after reviewing synthetic and real comparisons."
