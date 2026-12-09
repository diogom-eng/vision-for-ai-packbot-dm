import os
import sys
import mmcv
import torch
import cv2
import numpy as np
import json
from types import SimpleNamespace

# Add 'core' to python path so imports work
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "core"))

# --- IMPORTANT: YOLOX Specific Imports ---
# These imports depend on the exact structure of the YOLOX implementation
# within your gdrnpp_bop2022 repository.
# You might need to adjust these paths based on where YOLOX models/predictors are defined.
try:
    # Assuming a generic setup function from gdrn_modeling can load YOLOX configs
    from gdrn_modeling.main_gdrn import setup # This setup is used by YoloPredictor
    # Import the YoloPredictor from its actual location
    from gdrn_modeling.demo.predictor_yolo import YoloPredictor
except ImportError as e:
    print(f"Error importing YOLOX specific modules: {e}")
    print("Please ensure your 'core/yolox_modeling' directory exists and contains 'demo/predictor.py'.")
    print("You might need to adjust the import paths in this script.")
    sys.exit(1)

# ================= USER CONFIGURATION =================
# Path to the YOLOX config file
# This is an educated guess based on the weights path.
# You might need to find the exact config file for your YOLOX model.
YOLOX_CONFIG_FILE = os.path.join(ROOT_DIR, "configs/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_pbr_ycbv_bop_test.py")
# Path to the trained YOLOX weights
YOLOX_WEIGHTS_FILE = os.path.join(ROOT_DIR, "output/yolox/bop_pbr/yolox_x_640_augCozyAAEhsv_ranger_30_epochs_ycbv_pbr_ycbv_bop_test/model_final.pth")

# Input image directory
IMAGE_DIR = os.path.join(ROOT_DIR, "my_test_scene/rgb")
# Specific image to test
TEST_IMAGE_NAME = "labtest2.png" # User wants to keep the same test photo

# Output JSON file for detections (format for pose estimation script)
OUTPUT_DETECTIONS_JSON = os.path.join(ROOT_DIR, "my_test_scene/detections_yolox.json")
# Output directory for visualized detections
OUTPUT_VIS_DIR = os.path.join(ROOT_DIR, "output/yolox_detections_vis")
os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)

# Confidence threshold for detections (adjust as needed)
CONF_THRESHOLD = 0.25 # Lowered slightly for potentially more detections
# NMS threshold (Non-Maximum Suppression)
NMS_THRESHOLD = 0.45
# ======================================================

def run_yolox_detector():
    # --- Verify paths ---
    if not os.path.exists(YOLOX_CONFIG_FILE):
        print(f"Error: YOLOX config file not found at {YOLOX_CONFIG_FILE}")
        print("Please verify the path or create a suitable config file for YOLOX.")
        sys.exit(1)
    if not os.path.exists(YOLOX_WEIGHTS_FILE):
        print(f"Error: YOLOX weights file not found at {YOLOX_WEIGHTS_FILE}")
        sys.exit(1)

    # --- Setup YOLOX config ---
    print(f"Loading YOLOX model from {YOLOX_WEIGHTS_FILE} using config {YOLOX_CONFIG_FILE}")
    # The YoloPredictor from predictor_yolo.py handles its own setup
    # The exp_name is typically derived from the config file name or a base YOLOX model type
    # Assuming 'yolox-x' from the config file name
    predictor = YoloPredictor(
        exp_name="yolox-x", # This should match the YOLOX model type (e.g., yolox-s, yolox-m, yolox-l, yolox-x)
        config_file_path=YOLOX_CONFIG_FILE,
        ckpt_file_path=YOLOX_WEIGHTS_FILE,
        fuse=False, # Set to True for faster inference if model is fused
        fp16=False # Set to True if you want to use mixed precision inference
    )
    
    # Override confidence and NMS thresholds from the config if desired
    predictor.cfg.conf_thr = CONF_THRESHOLD
    predictor.cfg.nms_thr = NMS_THRESHOLD
    
    # --- Load Image ---
    image_path = os.path.join(IMAGE_DIR, TEST_IMAGE_NAME)
    if not os.path.exists(image_path):
        print(f"Error: Test image not found at {image_path}")
        sys.exit(1)

    print(f"Processing image: {TEST_IMAGE_NAME}")
    origin_img = cv2.imread(image_path) # OpenCV reads in BGR
    if origin_img is None:
        print(f"Error: Could not read image {image_path}")
        sys.exit(1)

    # --- Run Inference ---
    print("Running YOLOX inference...")
    # The inference method of YoloPredictor already returns postprocessed detections
    outputs = predictor.inference(origin_img)
    
    # Format detections for the pose estimation script
    # outputs is a list of tensors, where each tensor is (x1, y1, x2, y2, obj_conf, class_conf, class_pred)
    detected_bboxes = []
    if outputs is not None and len(outputs) > 0:
        # outputs[0] contains detections for the first (and only) image in the batch
        for det_tensor in outputs[0]:
            x1, y1, x2, y2 = det_tensor[0:4].cpu().numpy()
            score = det_tensor[4].cpu().item() * det_tensor[5].cpu().item() # obj_conf * class_conf
            cls_id = int(det_tensor[6].cpu().item()) # 0-indexed class ID
            
            # Apply confidence threshold again, just in case (YoloPredictor's postprocess already does this)
            if score >= CONF_THRESHOLD:
                w = x2 - x1
                h = y2 - y1
                # obj_id is 1-indexed for BOP, so add 1 to class_id
                detected_bboxes.append([float(x1), float(y1), float(w), float(h), cls_id + 1])
    print(f"Found {len(detected_bboxes)} detections.")

    # --- Format and Save Detections to JSON ---
    # Format: {"image_name": [[x, y, w, h, obj_id], ...]}
    final_detections_json = {TEST_IMAGE_NAME: detected_bboxes}

    with open(OUTPUT_DETECTIONS_JSON, 'w') as f:
        json.dump(final_detections_json, f, indent=2)
    print(f"Detections saved to {OUTPUT_DETECTIONS_JSON}")

    # --- Visualize Detections ---
    vis_img = origin_img.copy()
    for det in detected_bboxes:
        x, y, w, h, obj_id = map(int, det)
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2) # Green bounding box

        cv2.putText(vis_img, f"Obj:{obj_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    vis_output_path = os.path.join(OUTPUT_VIS_DIR, f"yolox_det4_{TEST_IMAGE_NAME}")
    cv2.imwrite(vis_output_path, vis_img)
    print(f"Visualized detections saved to {vis_output_path} with shape: {vis_img.shape}")

if __name__ == "__main__":
    run_yolox_detector()