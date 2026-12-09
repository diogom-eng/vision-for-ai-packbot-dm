import os
import sys
import torch
import cv2
import numpy as np
import argparse
import trimesh

# --- Setup Paths ---
# Add 'core' to python path so imports work
sys.path.append(os.path.join(os.path.dirname(__file__), "core"))

from core.gdrn_modeling.main_gdrn import setup
from core.gdrn_modeling.models import GDRN_double_mask  # Importing the specific model class used in your config
from core.utils.my_checkpoint import MyCheckpointer

# ================= USER CONFIGURATION =================
# 1. Path to your config file
CONFIG_FILE = "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py"

# 2. Path to your trained weights
WEIGHTS_FILE = "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth"

# 3. Your Input Image
IMAGE_PATH = os.path.join(os.path.dirname(__file__), "my_test_scene/testcorrect.png")

# 4. Your Bounding Box [x, y, w, h]
# (Top-Left X, Top-Left Y, Width, Height)
BBOX = [210, 145, 123, 182] 

# 5. Object ID (e.g., 1 for 001_chips_can, etc.)
OBJ_ID = 1

# 6. Camera Matrix (Intrinsics) - CHANGE THIS to match your camera!
# Format: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
CAMERA_K = np.array([
    [1066.778, 0.0, 312.9869],
    [0.0, 1067.487, 241.3109],
    [0.0, 0.0, 1.0]
], dtype=np.float32)
DEPTH_SCALE = 0.1
# ======================================================

class Args:
    """Mock arguments object to pass to setup()"""
    def __init__(self, config_file):
        self.config_file = config_file
        self.opts = {}
        self.num_gpus = 1
        self.num_machines = 1
        self.resume = False
        self.eval_only = True
        self.strategy = None

def preprocess_input(img, bbox, input_size=256, pixel_mean=[0,0,0], pixel_std=[255,255,255]):
    """Crops, resizes and normalizes the image for the model."""
    x, y, w, h = bbox
    
    # 1. Calculate Center and Scale
    cx, cy = x + w/2, y + h/2
    # GDRN usually uses a scale factor (e.g. 1.5x) around the bbox
    scale = max(w, h) * 1.5 
    
    # 2. Crop
    x1 = int(cx - scale/2)
    y1 = int(cy - scale/2)
    x2 = int(cx + scale/2)
    y2 = int(cy + scale/2)
    
    # Pad if crop is outside image
    h_img, w_img = img.shape[:2]
    pad_w = 0
    pad_h = 0
    if x1 < 0: pad_w = -x1
    if y1 < 0: pad_h = -y1
    if x2 > w_img: pad_w = max(pad_w, x2 - w_img)
    if y2 > h_img: pad_h = max(pad_h, y2 - h_img)
    
    # FIX: Keep BGR if config says FORMAT="BGR" (Common in Detectron2/GDRN)
    # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) 

    if pad_w > 0 or pad_h > 0:
        img = cv2.copyMakeBorder(img, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=pixel_mean)
        x1 += pad_w
        y1 += pad_h
        x2 += pad_w
        y2 += pad_h

    crop = img[y1:y2, x1:x2]
    
    # 3. Resize
    crop_resized = cv2.resize(crop, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    
    # 4. Normalize
    # FIX: Use Config normalization (Usually [0, 1] for GDRN if mean=0, std=255)
    crop_norm = crop_resized.astype("float32")
    crop_norm -= np.array(pixel_mean)
    crop_norm /= np.array(pixel_std)
    # FIX: The model uses a backbone pretrained on ImageNet.
    # We MUST use ImageNet normalization, regardless of the config values.
    # 1. Convert BGR (from OpenCV) to RGB
    crop_rgb = crop_resized[:, :, ::-1]
    # 2. Normalize with ImageNet stats
    crop_norm = (crop_rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    
    # 5. To Tensor (C, H, W)
    tensor = torch.from_numpy(crop_norm).permute(2, 0, 1).float().unsqueeze(0)
    
    return tensor, torch.tensor([[cx, cy]], dtype=torch.float32), input_size / scale

def visualize_pose(img, R, t, K, mesh_path, save_path):
    print(f"Visualizing pose using mesh: {mesh_path}")
    if not os.path.exists(mesh_path):
        print(f"Mesh file not found: {mesh_path}")
        return

    mesh = trimesh.load(mesh_path)
    # Handle case where trimesh loads a Scene instead of a Mesh
    if isinstance(mesh, trimesh.Scene):
        if len(mesh.geometry) > 0:
            # Concatenate all geometries in the scene into a single mesh
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        else:
            print("Error: Loaded mesh scene is empty.")
            return

    vertices = np.array(mesh.vertices)

    # Unit Check: Align Mesh Units with Translation Units
    # If translation Z is large (> 100), it is likely in mm.
    # If mesh is in mm (max > 100) and t is in mm, keep mesh in mm.
    # If mesh is in mm and t is in m, convert mesh to m.
    t_is_mm = np.abs(t[2]) > 100.0
    if not t_is_mm and np.max(np.abs(vertices)) > 100:
        vertices = vertices / 1000.0  # Convert mm mesh to meters

    # Project vertices to image plane
    # P_img = K * (R * P_obj + t)
    pts_3d_c = vertices @ R.T + t
    pts_2d_h = pts_3d_c @ K.T
    pts_2d = pts_2d_h[:, :2] / pts_2d_h[:, 2:]
    pts_2d = pts_2d.astype(np.int32)

    vis_img = img.copy()

    # 1. Draw Contour (Convex Hull)
    # Filter points within image bounds for cleaner hull
    h, w = img.shape[:2]
    valid_mask = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w) & \
                 (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h)
    
    if np.sum(valid_mask) > 0:
        hull = cv2.convexHull(pts_2d[valid_mask])
        cv2.drawContours(vis_img, [hull], -1, (0, 255, 0), 2) # Green Contour

    cv2.imwrite(save_path, vis_img)
    print(f"Visualization saved to: {save_path}")

    # 2. Draw 3D Bounding Box (Saved separately)
    vis_img_box = img.copy()
    
    min_xyz = np.min(vertices, axis=0)
    max_xyz = np.max(vertices, axis=0)
    
    # 8 Corners of the box
    corners_3d = np.array([
        [min_xyz[0], min_xyz[1], min_xyz[2]],
        [max_xyz[0], min_xyz[1], min_xyz[2]],
        [max_xyz[0], max_xyz[1], min_xyz[2]],
        [min_xyz[0], max_xyz[1], min_xyz[2]],
        [min_xyz[0], min_xyz[1], max_xyz[2]],
        [max_xyz[0], min_xyz[1], max_xyz[2]],
        [max_xyz[0], max_xyz[1], max_xyz[2]],
        [min_xyz[0], max_xyz[1], max_xyz[2]],
    ])
    
    corners_3d_c = corners_3d @ R.T + t
    corners_2d_h = corners_3d_c @ K.T
    corners_2d = corners_2d_h[:, :2] / corners_2d_h[:, 2:]
    corners_2d = corners_2d.astype(np.int32)
    
    # Edges connecting corners
    lines = [
        (0, 1), (1, 2), (2, 3), (3, 0), # Bottom
        (4, 5), (5, 6), (6, 7), (7, 4), # Top
        (0, 4), (1, 5), (2, 6), (3, 7)  # Sides
    ]
    
    for s, e in lines:
        cv2.line(vis_img_box, tuple(corners_2d[s]), tuple(corners_2d[e]), (255, 0, 0), 2) # Blue Box

    box_save_path = save_path.replace(".png", "_box.png")
    cv2.imwrite(box_save_path, vis_img_box)
    print(f"Box Visualization saved to: {box_save_path}")

def main():
    # 1. Setup Config
    print(f"Loading config: {CONFIG_FILE}")
    args = Args(CONFIG_FILE)
    cfg = setup(args)
    
    # Force device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.MODEL.DEVICE = str(device)

    # 2. Build Model
    print("Building model...")
    # Using the specific builder for GDRN_double_mask as defined in your config
    model, _ = GDRN_double_mask.build_model_optimizer(cfg, is_test=True)
    
    # 3. Load Weights
    print(f"Loading weights: {WEIGHTS_FILE}")
    checkpointer = MyCheckpointer(model)
    checkpointer.load(WEIGHTS_FILE)
    model.to(device)
    model.eval()

    # 4. Prepare Image
    print(f"Processing image: {IMAGE_PATH}")
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print("Error: Could not read image.")
        return

    # Preprocess
    pixel_mean = cfg.MODEL.PIXEL_MEAN
    pixel_std = cfg.MODEL.PIXEL_STD
    input_size = cfg.INPUT.IMG_SIZE if hasattr(cfg.INPUT, 'IMG_SIZE') else 256
    
    roi_img, roi_center, resize_ratio = preprocess_input(img, BBOX, input_size, pixel_mean, pixel_std)
    
    # 5. Prepare Input Dict
    # GDRN expects specific keys in the input dictionary
    inputs = {
        "roi_img": roi_img.to(device),
        "roi_cls": torch.tensor([OBJ_ID - 1], dtype=torch.long).to(device), # Class ID is 0-indexed internally
        "roi_cam": torch.from_numpy(CAMERA_K).unsqueeze(0).to(device),
        "roi_center": roi_center.to(device),
        "roi_wh": torch.tensor([[BBOX[2], BBOX[3]]], dtype=torch.float32).to(device),
        "resize_ratio": torch.tensor([resize_ratio], dtype=torch.float32).to(device),
        # Dummy 2D coords if required by model structure (often unused in inference but required by forward signature)
        "roi_coord_2d": torch.zeros((1, 2, 64, 64), dtype=torch.float32).to(device) 
    }

    # 6. Run Inference
    print("Running inference...")
    with torch.no_grad():
        # Some models return a dict, others a tuple. GDRN usually returns dict in eval mode.
        outputs = model(
            x=inputs["roi_img"],
            roi_classes=inputs["roi_cls"],
            roi_cams=inputs["roi_cam"],
            roi_centers=inputs["roi_center"],
            roi_whs=inputs["roi_wh"],
            resize_ratios=inputs["resize_ratio"],
            roi_coord_2d=inputs["roi_coord_2d"]
        )

    # 7. Extract Results
    if "rot" in outputs and "trans" in outputs:
        R_pred = outputs["rot"][0].cpu().numpy()
        t_pred = outputs["trans"][0].cpu().numpy()
        
        print("\n================ RESULTS ================")
        print(f"Object ID: {OBJ_ID}")
        print("Rotation Matrix (3x3):")
        print(R_pred)
        print("\nTranslation Vector (x, y, z) [meters]:")
        print(t_pred)
        print("=========================================")
        
        # --- Visualization ---
        mesh_path = os.path.join(os.path.dirname(__file__), f"datasets/BOP_DATASETS/ycbv/models/obj_{OBJ_ID:06d}.ply")
        save_path = "output_visualization_testcorrect.png"
        visualize_pose(img, R_pred, t_pred, CAMERA_K, mesh_path, save_path)
        
    else:
        print("Error: Model output did not contain 'rot' and 'trans'.")
        print(outputs.keys())

if __name__ == "__main__":
    main()