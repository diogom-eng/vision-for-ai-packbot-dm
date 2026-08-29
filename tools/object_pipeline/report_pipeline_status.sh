#!/usr/bin/env bash
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"

QUEUE_LOG=${QUEUE_LOG:-logs/ycbv33_multidomain_physics_50000_queue/queue.log}
STATE_FILE=${STATE_FILE:-logs/ycbv33_multidomain_physics_50000_queue/state.txt}
DATASET_ROOT=${DATASET_ROOT:-datasets/BOP_DATASETS/ycbv33_multidomain_physics_50000/train_pbr}

section() {
  printf '\n=== %s ===\n' "$1"
}

section "Identity"
date -Is
hostname
printf 'root: %s\n' "$ROOT"
printf 'git:  %s\n' "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
printf 'worktree changes: %s\n' "$(git status --short 2>/dev/null | wc -l)"

section "Queue State"
if [[ -f "$STATE_FILE" ]]; then
  cat "$STATE_FILE"
else
  echo "state file missing: $STATE_FILE"
fi

section "Sessions"
tmux ls 2>&1 || true

section "Relevant Processes"
pgrep -af 'run_multidomain|blender|main_yolox|main_gdrn|train_gdrn|test_yolox' || \
  echo "no relevant process found"

section "GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
    --format=csv,noheader 2>&1 || nvidia-smi 2>&1 || true
else
  echo "nvidia-smi unavailable"
fi

section "Storage"
df -h /workspace /media 2>&1 || df -h . 2>&1 || true
df -i /workspace /media 2>&1 || true

section "Dataset Progress"
if [[ -d "$DATASET_ROOT" ]]; then
  printf 'scene directories: '
  find "$DATASET_ROOT" -mindepth 1 -maxdepth 1 -type d | wc -l
  printf 'RGB images:        '
  find "$DATASET_ROOT" -path '*/rgb/*' -type f | wc -l
  printf 'depth images:      '
  find "$DATASET_ROOT" -path '*/depth/*' -type f | wc -l
  printf 'scene_gt files:    '
  find "$DATASET_ROOT" -name scene_gt.json -type f | wc -l
else
  echo "dataset missing: $DATASET_ROOT"
fi

section "Recent Queue Log"
if [[ -f "$QUEUE_LOG" ]]; then
  printf 'log modified: '
  stat -c '%y' "$QUEUE_LOG" 2>/dev/null || stat -f '%Sm' "$QUEUE_LOG" 2>/dev/null || true
  tail -n 80 "$QUEUE_LOG"
else
  echo "queue log missing: $QUEUE_LOG"
fi

section "Recent Errors"
if [[ -f "$QUEUE_LOG" ]]; then
  grep -E -i 'traceback|error|failed|no space|killed|oom|out of memory' "$QUEUE_LOG" | tail -n 30 || \
    echo "no matching error in queue log"
else
  echo "queue log unavailable"
fi

section "Recent Checkpoints"
find output -type f \( -name '*.pth' -o -name 'last_checkpoint' \) \
  -printf '%T@ %TY-%Tm-%Td %TH:%TM:%TS %s %p\n' 2>/dev/null \
  | sort -nr | head -n 20 | cut -d' ' -f2- || true

section "Interpretation Reminder"
cat <<'EOF'
- A tmux session alone does not prove that the job is alive.
- During physics settling, Blender can use CPU while GPU and RGB count stay flat.
- Compare this report with another report after 60 seconds before declaring a stall.
- Never remove a lock or partial chunk until process ownership and logs are checked.
EOF

