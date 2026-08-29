#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 ]]; then
  cat >&2 <<'EOF'
Usage:
  run_pose_metric_audit.sh PREDICTIONS.csv DATASET_ROOT OUTPUT_ROOT [MAX_IMAGES] [SCENE_IDS]

Runs three evaluations on exactly the same targets:
  1. GT against GT (metric/backend integrity gate)
  2. Raw predicted poses
  3. Predicted rotation with translation corrected from observed depth in the
     GT visible bbox (RGB-D ablation, not a pure model score)
EOF
  exit 2
fi

PREDICTIONS=$1
DATASET_ROOT=$2
OUTPUT_ROOT=$3
MAX_IMAGES=${4:-60}
SCENE_IDS=${5:-45-49}
PYTHON_BIN=${PYTHON_BIN:-python}
EVALUATOR=tools/object_pipeline/evaluate_bop_pose_val.py
OBJ_IDS=22,23,24,25,26,27,28,29,30,31,32,33

if [[ ! -f "$PREDICTIONS" ]]; then
  echo "Predictions not found: $PREDICTIONS" >&2
  exit 1
fi
if [[ ! -d "$DATASET_ROOT" ]]; then
  echo "Dataset root not found: $DATASET_ROOT" >&2
  exit 1
fi

COMMON=(
  --dataset-root "$DATASET_ROOT"
  --scene-ids "$SCENE_IDS"
  --max-images "$MAX_IMAGES"
  --obj-ids "$OBJ_IDS"
  --metrics mssd,mspd,vsd
  --renderer-type pyrender_osmesa
)

export PYOPENGL_PLATFORM=osmesa

echo "[1/3] Metric integrity gate: GT against GT"
"$PYTHON_BIN" "$EVALUATOR" \
  --predictions GT \
  "${COMMON[@]}" \
  --output "$OUTPUT_ROOT/gt_identity"

"$PYTHON_BIN" - "$OUTPUT_ROOT/gt_identity/summary.json" <<'PY'
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
failed = {
    metric: summary[f"{metric}_ar"]
    for metric in ("mssd", "mspd", "vsd")
    if abs(summary[f"{metric}_ar"] - 1.0) > 1e-9
}
if failed:
    raise SystemExit(f"Metric integrity gate failed: {failed}")
print("Metric integrity gate passed: MSSD=MSPD=VSD=1.0")
PY

echo "[2/3] Raw pose evaluation"
"$PYTHON_BIN" "$EVALUATOR" \
  --predictions "$PREDICTIONS" \
  "${COMMON[@]}" \
  --translation-refinement off \
  --output "$OUTPUT_ROOT/raw_pose"

echo "[3/3] RGB-D translation ablation"
"$PYTHON_BIN" "$EVALUATOR" \
  --predictions "$PREDICTIONS" \
  "${COMMON[@]}" \
  --translation-refinement sensor-gt-bbox \
  --output "$OUTPUT_ROOT/depth_translation"

"$PYTHON_BIN" - "$OUTPUT_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for label in ("raw_pose", "depth_translation"):
    summary = json.loads((root / label / "summary.json").read_text())
    print(
        f"{label:18s} "
        f"MSSD={summary['mssd_ar']:.4f} "
        f"MSPD={summary['mspd_ar']:.4f} "
        f"VSD={summary['vsd_ar']:.4f} "
        f"mean={summary['bop_ar']:.4f}"
    )
PY

