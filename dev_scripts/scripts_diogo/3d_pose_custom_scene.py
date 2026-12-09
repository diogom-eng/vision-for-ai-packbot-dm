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

# Mapeamento YCB-V: 1: chips_can, 2: master_chef_can, 3: cracker_box, ...

# 1. Pasta de Imagens e Ficheiro de Deteções
IMAGE_DIR = os.path.join(ROOT_DIR, "my_test_scene/pics")
DETECTION_JSON = os.path.join(ROOT_DIR, "my_test_scene/detections.json")

# 3. Depth (Opcional - None se não existir)
DEPTH_PATH = None 

# 4. Intrinsics da Câmara (K)
# Coloque aqui os valores EXATOS da sua câmara para a resolução da imagem

# Valores extraídos do perfil 'rectified.1' (1280x720)
CAM_K = np.array([[641.602, 0.0, 645.998],
                  [0.0, 641.602, 368.242], 
                  [0.0, 0.0, 1.0]], dtype=np.float32)
# Exemplo se tivesses (Asus Xtion):
# CAM_K = np.array([[572.4, 0, 320], [0, 573.5, 240], [0, 0, 1]], dtype=np.float32)

# 5. Caminhos do Modelo
cfg_path = os.path.join(ROOT_DIR, "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py")
weights_path = os.path.join(ROOT_DIR, "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth")

output_dir = os.path.join(ROOT_DIR, "output/custom_scene_inference9")
#output_dir = os.path.join(ROOT_DIR, "output/custom_scene_inference")
os.makedirs(output_dir, exist_ok=True)
# ==============================================================

# --- CLASSE PREDICTOR CUSTOMIZADA ---
# Herda de GdrnPredictor para usar a lógica EXATA do repo
class CustomGdrnPredictor(GdrnPredictor):
    def __init__(self, config_file, ckpt_file, cam_K, depth_scale=1.0, use_depth_refine=False):
        # Configuração manual dos argumentos para simular o main_gdrn.py
        self.args = SimpleNamespace(
            config_file=config_file,
            opts={'TEST.SAVE_RESULT_ONLY': True, 'MODEL.WEIGHTS': ckpt_file},
            TEST={
                'TEST.EVAL_PERIOD': 0,
                'TEST.VIS': False,
                'TEST.USE_PNP': True,
                'TEST.USE_DEPTH_REFINE': use_depth_refine, # Controlado dinamicamente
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

        if getattr(self.args, "TEST", None) is not None:
            self.cfg.merge_from_dict(self.args.TEST)
        
        # Configurar ambiente EGL para renderização
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        
        # Configurar Objetos YCBV (IDs 1-21)
        self.objs_dir = os.path.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv/models")
        self.objs = {i: f"obj_{i:06d}" for i in range(1, 22)}
        self.cls_names = [self.objs[i] for i in sorted(self.objs.keys())]
        self.obj_ids = sorted(self.objs.keys())
        self.extents = self._get_extents()
        
        # Configurar Câmara
        self.cam = cam_K
        self.depth_scale = depth_scale
        
        # Inicializar Modelo usando a classe Lite do repo
        model_lite = Lite(accelerator="gpu", devices=1, num_nodes=1, precision=32)
        self.model = self.set_eval_model(model_lite, self.args, self.cfg)
        
        # Inicializar Renderizador para Refinamento (se ativado)
        if self.cfg.TEST.USE_DEPTH_REFINE:
            from lib.render_vispy.renderer import Renderer
            from lib.render_vispy.model3d import load_models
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
        """Extrai as máscaras visíveis e amodais do output do modelo."""
        # Visible Mask (64x64)
        # Note: In class-aware models, mask shape is [B, C, H, W]
        # We need to select the channel corresponding to the roi_cls
        roi_cls = data_dict["roi_cls"]
        
        # Tenta encontrar a chave da máscara (pode ser "mask" ou "mask_vis")
        mask_key = "mask" if "mask" in out_dict else "mask_vis"
        
        if mask_key in out_dict:
            mask_vis = torch.sigmoid(out_dict[mask_key])
            mask_vis = mask_vis[torch.arange(mask_vis.shape[0]), roi_cls].unsqueeze(1).detach().cpu().numpy()
        else:
            print(f"⚠️ Aviso: Chave de máscara não encontrada. Chaves disponíveis: {list(out_dict.keys())}")
            # Retorna uma máscara vazia se não encontrar para evitar erro
            mask_vis = np.zeros((roi_cls.shape[0], 1, 64, 64), dtype=np.float32)

        # Amodal/Full Mask (64x64) - Apenas se o modelo for GDRN_double_mask
        mask_full = None
        full_mask_key = "full_mask" if "full_mask" in out_dict else "mask_full"
        
        if full_mask_key in out_dict:
            mask_full = torch.sigmoid(out_dict[full_mask_key])
            mask_full = mask_full[torch.arange(mask_full.shape[0]), roi_cls].unsqueeze(1).detach().cpu().numpy()
            
        return mask_vis, mask_full

    def get_model_name(self):
        return self.cfg.MODEL.POSE_NET.NAME

def visualize_pose(img, mesh_file, R, t, K, obj_id, color=(0, 255, 0)):
    """Desenha o contorno real do objeto projetado na imagem."""
    mesh = trimesh.load(mesh_file)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values())) if len(mesh.geometry) > 0 else None
    if mesh is None: return

    vertices = np.array(mesh.vertices)
    if np.max(np.abs(vertices)) > 10.0: vertices /= 1000.0 # mm to m

    # Transformar e Projetar todos os vértices
    pts_3d = vertices @ R.T + t
    pts_2d_h = pts_3d @ K.T
    pts_2d = (pts_2d_h[:, :2] / pts_2d_h[:, 2:]).astype(np.int32)
    
    # Desenhar Convex Hull (Contorno)
    h, w = img.shape[:2]
    valid = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w) & (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h)
    if np.any(valid):
        hull = cv2.convexHull(pts_2d[valid])
        cv2.drawContours(img, [hull], -1, color, 2)

        # Desenhar ID do objeto junto ao contorno
        cv2.putText(img, f"obj_{obj_id}", (pts_2d[valid][0,0], pts_2d[valid][0,1]), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def run_inference():
    # Carregar Deteções
    with open(DETECTION_JSON, 'r') as f:
        all_detections = json.load(f)

    # Inicializar Predictor com o K correto
    predictor = CustomGdrnPredictor(cfg_path, weights_path, CAM_K, use_depth_refine=False)

    for img_name, dets in all_detections.items():
        img_path = os.path.join(IMAGE_DIR, img_name)
        print(f"A processar: {img_name} ({len(dets)} deteções)")
        
        im = mmcv.imread(img_path, "color")
        im_H, im_W = im.shape[:2]

        # Usar K fixo fornecido (sem redimensionamento automático)
        # Como forneceu o K exato para a imagem, não devemos escalar.
        current_K = CAM_K.copy()
        
        # Atualizar a câmara no predictor para esta imagem
        predictor.cam = current_K

        # Preparar Deteções para o Predictor
        formatted_dets = []
        for d in dets:
            # d: [x, y, w, h, obj_id]
            x1, y1, x2, y2 = d[0], d[1], d[0]+d[2], d[1]+d[3]
            formatted_dets.append([x1, y1, x2, y2, 1.0, 1.0, d[4] - 1])
        
        device = next(predictor.model.parameters()).device
        outputs = [torch.tensor(formatted_dets, dtype=torch.float32).to(device)]

        # Pipeline
        data_dict = predictor.preprocessing(outputs, im, None)
        out_dict = predictor.inference(data_dict)
        predictor.postprocessing(data_dict, out_dict)
        
        # Extrair Máscaras (Visible e Amodal)
        mask_vis, mask_full = predictor.get_masks(out_dict, data_dict)

        if mask_vis is not None and np.max(mask_vis) < 0.1:
            print(f"⚠️ Aviso: Máscara predita para {img_name} está quase vazia. Verifique o OBJ_ID.")

        vis_img = im.copy()
        for i, res in enumerate(data_dict["cur_res"]):
            obj_id = res["obj_id"]
            R_pred, t_pred = res["R"], res["t"]
            
            # Opcional: Salvar Máscara apenas se necessário para debug
            # m_vis = (mask_vis[i, 0] * 255).astype(np.uint8)
            # cv2.imwrite(os.path.join(output_dir, f"mask_{img_name}"), m_vis)

            # Visualizar Pose
            mesh_path = os.path.join(ROOT_DIR, f"datasets/BOP_DATASETS/ycbv/models/obj_{obj_id:06d}.ply")
            visualize_pose(vis_img, mesh_path, R_pred, t_pred, current_K, obj_id)

        # Guardar Imagem Final
        cv2.imwrite(os.path.join(output_dir, f"pred_{img_name}"), vis_img)

    print(f"✅ Processamento concluído. Resultados em: {output_dir}")

if __name__ == "__main__":
    run_inference()