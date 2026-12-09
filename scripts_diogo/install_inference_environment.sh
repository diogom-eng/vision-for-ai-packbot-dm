#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-gdrnpp}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "Conda is not available. Install Miniconda first and reopen the shell." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable. Install the NVIDIA driver before continuing." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  echo "Conda environment '$ENV_NAME' already exists; reusing it."
else
  conda create -y -n "$ENV_NAME" python=3.9 pip=23.3 setuptools=68 wheel cmake ninja
fi
conda activate "$ENV_NAME"

python -m pip install --upgrade "pip<25" wheel
python -m pip install \
  torch==1.13.1+cu116 \
  torchvision==0.14.1+cu116 \
  --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r "$ROOT/requirements/inference_80k.txt"

# Use the CUDA/PyTorch-specific prebuilt MMCV wheel when available.
python -m pip install \
  mmcv-full==1.7.2 \
  -f https://download.openmmlab.com/mmcv/dist/cu116/torch1.13/index.html

# Pin the exact Detectron2 revision used on the working machine. This compiles
# its CUDA/C++ extension for the GPU architecture installed on the new host.
python -m pip install \
  "git+https://github.com/facebookresearch/detectron2.git@a1ce2f956a1d2212ad672e3c47d53405c2fe4312"

pushd "$ROOT/core/csrc/fps" >/dev/null
python setup.py build_ext --inplace
popd >/dev/null

pushd "$ROOT/lib/egl_renderer" >/dev/null
python setup.py build_ext --inplace
popd >/dev/null

python - <<'PY'
import cv2
import detectron2
import mmcv
import numpy
import pyrealsense2 as rs
import timm
import torch
import torchvision

print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("torch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("detectron2:", detectron2.__version__)
print("mmcv:", mmcv.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", numpy.__version__)
print("timm:", timm.__version__)
print("RealSense devices:", len(list(rs.context().query_devices())))
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA. Check the NVIDIA driver installation.")
PY

echo
echo "Environment installation completed."
echo "Activate it with: conda activate $ENV_NAME"
echo "Run live inference with: $ROOT/scripts_diogo/run_live_pose_80k.sh"
