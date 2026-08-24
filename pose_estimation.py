import json
import os
from types import SimpleNamespace

import cv2
import mmcv
import numpy as np
import torch
import trimesh

from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
from core.gdrn_modeling.main_gdrn import Lite, setup

# ================= CONFIGURAÇÃO DO UTILIZADOR =================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Pasta de Imagens e Ficheiro de Deteções
IMAGE_DIR = os.path.join(ROOT_DIR, "my_test_scene/testset")
DETECTION_JSON = os.path.join(ROOT_DIR, "my_test_scene/detections_testset3.json")

# 2. Depth (Opcional - None se não existir)
DEPTH_PATH = None

# 3. Intrinsics da Câmara (K) para 1280x720
CAM_K = np.array(
    [[641.602, 0.0, 645.998], [0.0, 641.602, 368.242], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)

# 4. Caminhos do Modelo
cfg_path = os.path.join(
    ROOT_DIR,
    "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py",
)
weights_path = os.path.join(
    ROOT_DIR,
    "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth",
)

output_dir = os.path.join(ROOT_DIR, "output/pose_estimation_testset")
os.makedirs(output_dir, exist_ok=True)

# IDs válidos do YCB-V no modelo class-aware
MIN_OBJ_ID = 1
MAX_OBJ_ID = 21
MIN_BOX_SIZE = 2
# ==============================================================


class CustomGdrnPredictor(GdrnPredictor):
    """Herda de GdrnPredictor para manter a lógica do repo."""

    def __init__(self, config_file, ckpt_file, cam_K, depth_scale=1.0, use_depth_refine=False):
        self.args = SimpleNamespace(
            config_file=config_file,
            opts={"TEST.SAVE_RESULT_ONLY": True, "MODEL.WEIGHTS": ckpt_file},
            TEST={
                "TEST.EVAL_PERIOD": 0,
                "TEST.VIS": False,
                "TEST.USE_PNP": True,
                "TEST.USE_DEPTH_REFINE": use_depth_refine,
                "TEST.USE_COOR_Z_REFINE": False,
                "TEST.TEST_BBOX_TYPE": "est",
            },
            eval_only=True,
            fuse=True,
            fp16=False,
            resume=True,
            vertex_scale=0.001,
            num_gpus=1,
        )

        self.cfg = setup(self.args)
        # IMPORTANTE: aplica TEST overrides sem mexer no main_gdrn.py
        if getattr(self.args, "TEST", None) is not None:
            self.cfg.merge_from_dict(self.args.TEST)

        os.environ["PYOPENGL_PLATFORM"] = "egl"

        self.objs_dir = os.path.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv/models")
        self.objs = {i: f"obj_{i:06d}" for i in range(MIN_OBJ_ID, MAX_OBJ_ID + 1)}
        self.cls_names = [self.objs[i] for i in sorted(self.objs.keys())]
        self.obj_ids = sorted(self.objs.keys())
        self.extents = self._get_extents()

        self.cam = cam_K
        self.depth_scale = depth_scale

        model_lite = Lite(accelerator="gpu", devices=1, num_nodes=1, precision=32)
        self.model = self.set_eval_model(model_lite, self.args, self.cfg)

        if self.cfg.TEST.USE_DEPTH_REFINE:
            from lib.render_vispy.model3d import load_models
            from lib.render_vispy.renderer import Renderer

            self.ren = Renderer(size=(64, 64), cam=self.cam)
            self.ren_models = load_models(
                model_paths=[os.path.join(self.objs_dir, f"obj_{i:06d}.ply") for i in self.obj_ids],
                scale_to_meter=self.args.vertex_scale,
                cache_dir=".cache",
                texture_paths=None,
                center=False,
                use_cache=False,
            )

    def get_masks(self, out_dict, data_dict):
        """Extrai máscaras visíveis/amodais de forma segura."""
        roi_cls = data_dict["roi_cls"].long()

        mask_key = "mask" if "mask" in out_dict else "mask_vis"
        if mask_key in out_dict:
            mask_vis = torch.sigmoid(out_dict[mask_key])
            cls_max = mask_vis.shape[1] - 1
            valid_cls = (roi_cls >= 0) & (roi_cls <= cls_max)
            if not torch.all(valid_cls):
                bad_ids = roi_cls[~valid_cls].detach().cpu().tolist()
                print(f"⚠️ roi_cls fora do intervalo [0,{cls_max}] em get_masks: {bad_ids}")
                roi_cls = roi_cls.clamp(0, cls_max)

            batch_ids = torch.arange(mask_vis.shape[0], device=mask_vis.device)
            mask_vis = (
                mask_vis[batch_ids, roi_cls].unsqueeze(1).detach().cpu().numpy()
            )
        else:
            print(f"⚠️ Chave de máscara não encontrada. Chaves: {list(out_dict.keys())}")
            mask_vis = np.zeros((roi_cls.shape[0], 1, 64, 64), dtype=np.float32)

        mask_full = None
        full_mask_key = "full_mask" if "full_mask" in out_dict else "mask_full"
        if full_mask_key in out_dict:
            full = torch.sigmoid(out_dict[full_mask_key])
            cls_max = full.shape[1] - 1
            roi_cls_full = roi_cls.clamp(0, cls_max)
            batch_ids = torch.arange(full.shape[0], device=full.device)
            mask_full = full[batch_ids, roi_cls_full].unsqueeze(1).detach().cpu().numpy()

        return mask_vis, mask_full

    def get_model_name(self):
        return self.cfg.MODEL.POSE_NET.NAME


def sanitize_detections(dets, img_w, img_h):
    """Valida bbox/obj_id para evitar index out-of-bounds no CUDA."""
    formatted = []
    dropped = 0

    for idx, d in enumerate(dets):
        if len(d) < 5:
            print(f"⚠️ deteção {idx} inválida (esperado [x,y,w,h,obj_id]): {d}")
            dropped += 1
            continue

        x, y, w, h, obj_id = d[:5]
        obj_id = int(obj_id)
        if obj_id < MIN_OBJ_ID or obj_id > MAX_OBJ_ID:
            print(f"⚠️ deteção {idx} ignorada: obj_id={obj_id} fora de [{MIN_OBJ_ID},{MAX_OBJ_ID}]")
            dropped += 1
            continue

        x1 = max(0.0, float(x))
        y1 = max(0.0, float(y))
        x2 = min(float(img_w - 1), float(x) + max(0.0, float(w)))
        y2 = min(float(img_h - 1), float(y) + max(0.0, float(h)))
        bw = x2 - x1
        bh = y2 - y1

        if bw < MIN_BOX_SIZE or bh < MIN_BOX_SIZE:
            print(f"⚠️ deteção {idx} ignorada: bbox muito pequena após clamp ({bw:.1f}x{bh:.1f})")
            dropped += 1
            continue

        roi_cls = obj_id - 1
        formatted.append([x1, y1, x2, y2, 1.0, 1.0, float(roi_cls)])

    return formatted, dropped


def visualize_pose(img, mesh_file, R, t, K, obj_id, color=(0, 255, 0)):
    """Desenha o contorno do objeto projetado na imagem."""
    mesh = trimesh.load(mesh_file)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values())) if len(mesh.geometry) > 0 else None
    if mesh is None:
        return

    vertices = np.array(mesh.vertices)
    if np.max(np.abs(vertices)) > 10.0:
        vertices /= 1000.0

    pts_3d = vertices @ R.T + t
    pts_2d_h = pts_3d @ K.T
    pts_2d = (pts_2d_h[:, :2] / pts_2d_h[:, 2:]).astype(np.int32)

    h, w = img.shape[:2]
    valid = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w) & (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h)
    if np.any(valid):
        hull = cv2.convexHull(pts_2d[valid])
        cv2.drawContours(img, [hull], -1, color, 2)
        p = pts_2d[valid][0]
        cv2.putText(img, f"obj_{obj_id}", (int(p[0]), int(p[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def run_inference():
    with open(DETECTION_JSON, "r") as f:
        all_detections = json.load(f)

    predictor = CustomGdrnPredictor(cfg_path, weights_path, CAM_K, use_depth_refine=False)

    for img_name, dets in all_detections.items():
        img_path = os.path.join(IMAGE_DIR, img_name)
        print(f"A processar: {img_name} ({len(dets)} deteções)")

        im = mmcv.imread(img_path, "color")
        if im is None:
            print(f"⚠️ imagem não encontrada/ilegível: {img_path}")
            continue

        im_h, im_w = im.shape[:2]
        current_K = CAM_K.copy()
        predictor.cam = current_K

        formatted_dets, dropped = sanitize_detections(dets, im_w, im_h)
        if dropped > 0:
            print(f"ℹ️ {img_name}: {dropped} deteções removidas na validação")

        if len(formatted_dets) == 0:
            print(f"⚠️ {img_name}: sem deteções válidas, a saltar inferência")
            continue

        device = next(predictor.model.parameters()).device
        outputs = [torch.tensor(formatted_dets, dtype=torch.float32, device=device)]

        data_dict = predictor.preprocessing(outputs, im, DEPTH_PATH)
        out_dict = predictor.inference(data_dict)
        predictor.postprocessing(data_dict, out_dict)

        mask_vis, _ = predictor.get_masks(out_dict, data_dict)
        if mask_vis is not None and np.max(mask_vis) < 0.1:
            print(f"⚠️ {img_name}: máscara predita quase vazia")

        vis_img = im.copy()
        for res in data_dict["cur_res"]:
            obj_id = res["obj_id"]
            R_pred, t_pred = res["R"], res["t"]
            mesh_path = os.path.join(ROOT_DIR, f"datasets/BOP_DATASETS/ycbv/models/obj_{obj_id:06d}.ply")
            visualize_pose(vis_img, mesh_path, R_pred, t_pred, current_K, obj_id)

        cv2.imwrite(os.path.join(output_dir, f"pred_{img_name}"), vis_img)

    print(f"✅ Processamento concluído. Resultados em: {output_dir}")


if __name__ == "__main__":
    run_inference()
