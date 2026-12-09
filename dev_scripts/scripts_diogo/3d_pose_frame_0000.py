import os
import sys
import mmcv
import torch
import cv2
import numpy as np
import trimesh
from core.gdrn_modeling.main_gdrn import setup, Lite
from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
from types import SimpleNamespace
import json

# ================= CONFIGURAÇÃO DO UTILIZADOR =================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Pasta de Imagens e Ficheiro de Deteções
IMAGE_DIR = os.path.join(ROOT_DIR, "my_test_scene/rgb")
DETECTION_JSON = os.path.join(ROOT_DIR, "my_test_scene/detections_frame_0000.json")

# 2. Intrinsics da Câmara (K) - Extraídos de 'rectified.1'
CAM_K = np.array([[641.602, 0.0, 645.998], 
                  [0.0, 641.602, 368.242], 
                  [0.0, 0.0, 1.0]], dtype=np.float32)

# 3. Caminhos do Modelo
cfg_path = os.path.join(ROOT_DIR, "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py")
weights_path = os.path.join(ROOT_DIR, "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth")

output_dir = os.path.join(ROOT_DIR, "output/custom_scene_inference")
os.makedirs(output_dir, exist_ok=True)
# ==============================================================

class CustomGdrnPredictor(GdrnPredictor):
    def __init__(self, config_file, ckpt_file, cam_K, depth_scale=1.0, use_depth_refine=False):
        self.args = SimpleNamespace(
            config_file=config_file,
            opts={'TEST.SAVE_RESULT_ONLY': True, 'MODEL.WEIGHTS': ckpt_file},
            TEST={
                'TEST.EVAL_PERIOD': 0,
                'TEST.VIS': False,
                'TEST.USE_PNP': True,
                'TEST.USE_DEPTH_REFINE': use_depth_refine,
                'TEST.USE_COOR_Z_REFINE': False,
                'TEST.TEST_BBOX_TYPE': "est"
            },
            eval_only=True,
            fuse=True,
            fp16=False,
            resume=True,
            vertex_scale=0.001,
            num_gpus=1
        )
        self.cfg = setup(self.args)
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        self.objs_dir = os.path.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv/models")
        self.objs = {i: f"obj_{i:06d}" for i in range(1, 22)}
        self.cls_names = [self.objs[i] for i in sorted(self.objs.keys())]
        self.obj_ids = sorted(self.objs.keys())
        self.extents = self._get_extents()
        self.cam = cam_K
        self.depth_scale = depth_scale
        model_lite = Lite(accelerator="gpu", devices=1, num_nodes=1, precision=32)
        self.model = self.set_eval_model(model_lite, self.args, self.cfg)

    def get_masks(self, out_dict, data_dict):
        roi_cls = data_dict["roi_cls"]
        mask_key = "mask" if "mask" in out_dict else "mask_vis"
        if mask_key in out_dict:
            mask_vis = torch.sigmoid(out_dict[mask_key])
            mask_vis = mask_vis[torch.arange(mask_vis.shape[0]), roi_cls].unsqueeze(1).detach().cpu().numpy()
        else:
            mask_vis = np.zeros((roi_cls.shape[0], 1, 64, 64), dtype=np.float32)
        mask_full = None
        full_mask_key = "full_mask" if "full_mask" in out_dict else "mask_full"
        if full_mask_key in out_dict:
            mask_full = torch.sigmoid(out_dict[full_mask_key])
            mask_full = mask_full[torch.arange(mask_full.shape[0]), roi_cls].unsqueeze(1).detach().cpu().numpy()
        return mask_vis, mask_full

def visualize_pose(img, mesh_file, R, t, K, obj_id, color=(0, 255, 0)):
    mesh = trimesh.load(mesh_file)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values())) if len(mesh.geometry) > 0 else None
    if mesh is None: return
    vertices = np.array(mesh.vertices)
    if np.max(np.abs(vertices)) > 10.0: vertices /= 1000.0
    pts_3d = vertices @ R.T + t
    pts_2d_h = pts_3d @ K.T
    pts_2d = (pts_2d_h[:, :2] / pts_2d_h[:, 2:]).astype(np.int32)
    h, w = img.shape[:2]
    valid = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w) & (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h)
    if np.any(valid):
        hull = cv2.convexHull(pts_2d[valid])
        cv2.drawContours(img, [hull], -1, color, 2)
    cv2.putText(img, f"obj_{obj_id}", (pts_2d[valid][0,0], pts_2d[valid][0,1]), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def run_inference():
    if not os.path.exists(DETECTION_JSON):
        print(f"❌ Erro: Ficheiro {DETECTION_JSON} não encontrado.")
        return

    with open(DETECTION_JSON, 'r') as f:
        all_detections = json.load(f)

    predictor = CustomGdrnPredictor(cfg_path, weights_path, CAM_K, use_depth_refine=False)

    for img_name, dets in all_detections.items():
        img_path = os.path.join(IMAGE_DIR, img_name)
        if not os.path.exists(img_path):
            print(f"⚠️ Aviso: Imagem {img_path} não encontrada.")
            continue
            
        print(f"A processar: {img_name}")
        im = mmcv.imread(img_path, "color")
        
        formatted_dets = []
        for d in dets:
            x1, y1, x2, y2 = d[0], d[1], d[0]+d[2], d[1]+d[3]
            formatted_dets.append([x1, y1, x2, y2, 1.0, 1.0, d[4] - 1])
        
        device = next(predictor.model.parameters()).device
        outputs = [torch.tensor(formatted_dets, dtype=torch.float32).to(device)]

        data_dict = predictor.preprocessing(outputs, im, None)
        out_dict = predictor.inference(data_dict)
        predictor.postprocessing(data_dict, out_dict)
        
        mask_vis, mask_full = predictor.get_masks(out_dict, data_dict)

        vis_img = im.copy()
        for i, res in enumerate(data_dict["cur_res"]):
            obj_id = res["obj_id"]
            R_pred, t_pred = res["R"], res["t"]
            
            # Salvar Máscara Visível para debug
            if mask_vis is not None:
                m_vis = (mask_vis[i, 0] * 255).astype(np.uint8)
                cv2.imwrite(os.path.join(output_dir, f"mask_vis_{img_name}"), m_vis)

            # Visualizar Pose
            mesh_path = os.path.join(ROOT_DIR, f"datasets/BOP_DATASETS/ycbv/models/obj_{obj_id:06d}.ply")
            visualize_pose(vis_img, mesh_path, R_pred, t_pred, CAM_K, obj_id)

        save_path = os.path.join(output_dir, f"pred_{img_name}")
        cv2.imwrite(save_path, vis_img)
        print(f"✅ Resultado guardado em: {save_path}")

    print(f"✅ Processamento concluído. Resultados em: {output_dir}")

if __name__ == "__main__":
    run_inference()