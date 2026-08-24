import os
import mmcv
import torch
from detectron2.engine import DefaultPredictor
from core.gdrn_modeling.main_gdrn import setup
from core.utils.my_visualizer import MyVisualizer
from core.gdrn_modeling.models import GDRN
from core.utils.my_checkpoint import MyCheckpointer as Checkpointer
from core.gdrn_modeling.models.GDRN_double_mask import build_model_optimizer
import numpy as np
import json

from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
import os
class YCBVPredictor(GdrnPredictor):
    def __init__(self, config_file_path, ckpt_file_path, camera_json_path):
        # Override YCB-V model paths BEFORE anything else
        self.objs_dir = "datasets/BOP_DATASETS/ycbv/models"
        self.objs = {i: f"obj_{i:06d}" for i in range(1, 22)}

        # Store other paths
        self.config_file_path = config_file_path
        self.ckpt_file_path = ckpt_file_path
        self.camera_json_path = camera_json_path

        # Minimal Args for setup
        class Args:
            config_file = config_file_path
            opts = {}
            eval_only = False
            resume = False
            vertex_scale = 0.001  # ✅ add this
        self.args = Args()

        # Setup cfg
        from core.gdrn_modeling.main_gdrn import setup
        from core.gdrn_modeling.models.GDRN_double_mask import build_model_optimizer
        from core.utils.my_checkpoint import MyCheckpointer as Checkpointer

        self.cfg = setup(self.args)
        self.cfg.freeze()

        # Build model
        self.model, _ = build_model_optimizer(self.cfg, is_test=True)

        # Load weights
        self.checkpointer = Checkpointer(self.model)
        self.checkpointer.load(ckpt_file_path)

        # Eval mode
        self.model.eval()

        # Compute extents using YCB-V paths
        self.extents = self._get_extents()




# Create fake args object for setup()


# ========== USER SETTINGS ==========
cfg_file = "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py"
weight_file = "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth"
input_image = "my_test_scene/test.png"
output_dir = "output/ycbv_demo"
os.makedirs(output_dir, exist_ok=True)

# ========== LOAD CONFIG & MODEL ==========



# ========== RUN INFERENCE ==========
predictor = YCBVPredictor(cfg_file, weight_file, "datasets/BOP_DATASETS/ycbv/camera_cmu.json")

# Read image
im = mmcv.imread(input_image, "color")  # HxWx3, uint8

import torch
import torch.nn.functional as F

device = next(predictor.model.parameters()).device

# Image tensor
im_tensor = torch.from_numpy(im.copy()).permute(2,0,1).float() / 255.0
im_tensor = im_tensor.unsqueeze(0).to(device)  # [1,3,H,W]

H, W = im.shape[:2]

# ROI covering whole image
roi_coord_2d = torch.tensor([[0,0,W,H]], dtype=torch.float32).to(device)  # [1,4]

# ROI width/height and center
roi_wh = torch.tensor([[W,H]], dtype=torch.float32).to(device)
roi_center = torch.tensor([[W/2,H/2]], dtype=torch.float32).to(device)

# Resize image to model input
roi_res = 256
im_tensor_resized = F.interpolate(im_tensor, size=(roi_res,roi_res), mode='bilinear', align_corners=False)

# Resize ratio
resize_ratio = torch.tensor([roi_res/max(H,W)], dtype=torch.float32).to(device)

# Camera intrinsics
K = torch.tensor([
    [323.7872, 0, 323.7872],
    [0, 1078.189, 279.6921],
    [0,0,1]
], dtype=torch.float32).unsqueeze(0).to(device)

#roi_cls = torch.tensor([1], dtype=torch.int64).to(device)
roi_cls = torch.arange(1, 22, dtype=torch.int64).to(device)  # All 21 objects


# -------------------- FIX: downsample roi_coord_2d to feature map size --------------------
# Assume backbone output is 64x64
feat_res = 64
roi_coord_center = (roi_coord_2d[:, :2] + roi_coord_2d[:, 2:])/2  # [1,2]
roi_coord_feat = roi_coord_center.view(roi_coord_center.size(0),2,1,1)
roi_coord_feat = roi_coord_feat.repeat(1,1,feat_res,feat_res)  # [1,2,64,64]

# -------------------- Build data_dict --------------------
data_dict = {
    "roi_img": im_tensor_resized,
    "roi_cls": roi_cls,
    "roi_cam": K,
    "roi_wh": roi_wh,
    "roi_center": roi_center,
    "resize_ratio": resize_ratio,
    "roi_coord_2d": roi_coord_feat,
}

# Forward pass
with torch.no_grad():
    outputs = predictor.inference(data_dict)





# ========== VISUALIZE ==========
print(" Inference complete. Saving visualization...")

v = MyVisualizer(im[:, :, ::-1], metadata=None, scale=1.0)

if "instances" in outputs:
    instances = outputs["instances"].to(torch.device("cpu"))
    vis_image = v.draw_instance_predictions(instances)  # draw_instance_predictions returns the image
else:
    print("⚠ No instances found in output.")
    vis_image = im[:, :, ::-1]  # fallback: original image

save_path = os.path.join(output_dir, "test_vis.png")
mmcv.imwrite(vis_image, save_path)

print(f" Visualization saved to: {save_path}")

