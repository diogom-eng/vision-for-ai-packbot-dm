#!/usr/bin/env bash
set -euo pipefail

# Run the author's GDRN YCBV pose test with an explicit detector-bbox file,
# without editing the original repo config.
#
# Expected det JSON schema:
# {
#   "48/1": [
#     {"bbox_est": [x, y, w, h], "obj_id": 2, "score": 0.95, "time": 0.0}
#   ]
# }

CFG=${1:-configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py}
GPU_IDS=${2:-0}
CKPT=${3:-output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth}
DET_JSON=${4:-datasets/BOP_DATASETS/ycbv/test/test_bboxes/yolox_x_640_ycbv_real_pbr_ycbv_bop_test.json}

if [[ ! -f "$DET_JSON" ]]; then
  echo "Detection JSON does not exist: $DET_JSON" >&2
  exit 1
fi

echo "Using GDRN config: $CFG"
echo "Using GDRN checkpoint: $CKPT"
echo "Using detector boxes: $DET_JSON"

./core/gdrn_modeling/test_gdrn.sh "$CFG" "$GPU_IDS" "$CKPT" \
  DATASETS.DET_FILES_TEST="('$DET_JSON',)" \
  MODEL.LOAD_DETS_TEST=True \
  TEST.TEST_BBOX_TYPE=est
