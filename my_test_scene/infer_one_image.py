import os
import json
import cv2
import torch
import numpy as np
from mmcv import Config
from core.gdrn_modeling import models as gdrn_models
from core.gdrn_modeling.models.GDRN_double_mask import GDRN_DoubleMask
import bop_renderer

# -----------------------------
# CONFIGURATION
# -----------------------------
cfg_file = "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py"
weights_file = (
    "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/"
    "model_final_wo_optim.pth"
)

cfg = Config.fromfile(cfg_file)
cfg.MODEL.WEIGHTS = weights_file

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# BUILD MODEL
# -----------------------------
cfg.SOLVER.BASE_LR = 0.0008
model_class = getattr(gdrn_models, cfg.MODEL.POSE_NET.NAME)
model, _ = model_class.build_model_optimizer(cfg, is_test=True)
model.eval()
model.to(device)

# -----------------------------
# LOAD IMAGE
# -----------------------------
img_path = "my_test_scene/rgb/000001.png"
img = cv2.imread(img_path, cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(f"Image not found: {img_path}")

img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

# -----------------------------
# LOAD CAMERA INTRINSICS
# -----------------------------
with open("my_test_scene/scene_camera.json") as f:
    cam_data = json.load(f)

# Get first frame automatically
first_key = sorted(cam_data.keys(), key=lambda x: int(x))[0]
cam_K = np.array(cam_data[first_key]["cam_K"]).reshape(3, 3)
depth_scale = cam_data[first_key]["depth_scale"]

# -----------------------------
# PREPARE ROI CLASSES
# -----------------------------
# For GDRN_double_mask, roi_classes cannot be None
# Here we assume a single object class (e.g., class 0)
#roi_classes = torch.tensor([0], dtype=torch.int64).to(device)

# -----------------------------


#roi_classes = torch.tensor([1]).to(device)

roi_classes = None

# RUN INFERENCE
# -----------------------------
with torch.no_grad():
    outputs = model(img_tensor, roi_classes=roi_classes)
# -----------------------------
# EXTRACT PREDICTIONS
# -----------------------------
# Depending on your model, you might get R, t, obj_id etc.
# Example placeholders (replace with actual keys from outputs)
R_pred = outputs.get("R", np.eye(3))
t_pred = outputs.get("t", np.zeros(3))
obj_id = outputs.get("obj_id", 1)  # fallback object ID

# -----------------------------
# RENDER PREDICTION
# -----------------------------
renderer = bop_renderer.Renderer()  # empty constructor
renderer.init(img.shape[1], img.shape[0])  # width, height

model_ply_path = f"bop_data/ycbv/models/obj_{obj_id:06d}.ply"
rendered = renderer.render(model_ply_path, R_pred, t_pred)

# Blend rendered result with original image
blended = cv2.addWeighted(img, 0.5, rendered, 0.5, 0)
cv2.imshow("Prediction", blended)
cv2.waitKey(0)
cv2.destroyAllWindows()
