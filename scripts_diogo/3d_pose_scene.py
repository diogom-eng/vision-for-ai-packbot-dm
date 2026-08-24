import os
import sys
import mmcv
import torch
import cv2
import numpy as np
import trimesh
from core.gdrn_modeling.main_gdrn import setup, Lite
from core.utils.my_checkpoint import MyCheckpointer as Checkpointer
from core.gdrn_modeling.models.GDRN_double_mask import build_model_optimizer
from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
import json
from types import SimpleNamespace

# ================= CONFIGURAÇÃO DO UTILIZADOR =================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Opção 1: Carregar dados da cena BOP ---
SCENE_ID = "000048"
IMAGE_ID = "1"  # Corresponde a 000001.png

print(f"A carregar dados para a Cena: {SCENE_ID}, Imagem: {IMAGE_ID}")

# Caminhos para os ficheiros de dados da cena
scene_dir = os.path.join(ROOT_DIR, f"datasets/BOP_DATASETS/ycbv/test/{SCENE_ID}")
image_path = os.path.join(scene_dir, f"rgb/{int(IMAGE_ID):06d}.png")
depth_path = os.path.join(scene_dir, f"depth/{int(IMAGE_ID):06d}.png")
scene_cam_path = os.path.join(scene_dir, "scene_camera.json")
scene_gt_path = os.path.join(scene_dir, "scene_gt.json")
scene_gt_info_path = os.path.join(scene_dir, "scene_gt_info.json")

# Carregar os ficheiros JSON
with open(scene_cam_path) as f: scene_cam = json.load(f)
with open(scene_gt_path) as f: scene_gt = json.load(f)
with open(scene_gt_info_path) as f: scene_gt_info = json.load(f)

# Extrair os dados da câmara
cam_K = np.array(scene_cam[IMAGE_ID]["cam_K"]).reshape(3, 3)
depth_scale = scene_cam[IMAGE_ID]["depth_scale"]

# --- Caminhos Gerais ---
cfg_path = os.path.join(ROOT_DIR, "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py")
weights_path = os.path.join(ROOT_DIR, "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth")

output_dir = os.path.join(ROOT_DIR, "output/scene_pose_result")
os.makedirs(output_dir, exist_ok=True)
# ==============================================================

# Verificações
required_files = [cfg_path, weights_path, image_path, depth_path]
for f in required_files:
    if not os.path.exists(f):
        print(f"[ERRO CRÍTICO] Ficheiro em falta: {f}")
        sys.exit(1)

# --- CLASSE PREDICTOR CUSTOMIZADA ---
# Herda de GdrnPredictor para usar a lógica EXATA do repo (preprocessing, inference, refinement)
class CustomGdrnPredictor(GdrnPredictor):
    def __init__(self, config_file, ckpt_file, cam_K, depth_scale):
        # Configuração manual dos argumentos para simular o main_gdrn.py
        self.args = SimpleNamespace(
            config_file=config_file,
            opts={'TEST.SAVE_RESULT_ONLY': True, 'MODEL.WEIGHTS': ckpt_file},
            TEST={
                'TEST.EVAL_PERIOD': 0,
                'TEST.VIS': False,
                'TEST.USE_PNP': True,
                'TEST.USE_DEPTH_REFINE': True, # Ativar refinamento oficial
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
        
        # Configurar ambiente EGL para renderização (necessário para refinement)
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        
        # Configurar Objetos YCBV (IDs 1-21)
        self.objs_dir = os.path.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv/models")
        self.objs = {i: f"obj_{i:06d}" for i in range(1, 22)}
        self.cls_names = [self.objs[i] for i in sorted(self.objs.keys())]
        self.obj_ids = sorted(self.objs.keys())
        self.extents = self._get_extents()
        
        # Configurar Câmara Específica da Imagem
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

def visualize_mesh(img, mesh_file, R, t, K, color=(0, 255, 0)):
    # Carregar pontos
    mesh = trimesh.load(mesh_file)
    if isinstance(mesh, trimesh.Scene):
        if len(mesh.geometry) > 0:
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        else:
            return

    vertices = np.array(mesh.vertices)
    
    # Normalizar malha para metros
    if np.max(np.abs(vertices)) > 10.0:
        vertices = vertices / 1000.0

    # Transformação: P_cam = P_obj * R^T + t
    vertices_cam = np.dot(vertices, R.T) + t
    
    # Projeção: P_img = K * P_cam
    points_2d_homo = np.dot(vertices_cam, K.T)
    
    # Normalizar (x/z, y/z)
    z = points_2d_homo[:, 2:]
    z[z == 0] = 1e-5 
    points_2d = points_2d_homo[:, :2] / z
    points_2d = points_2d.astype(np.int32)
    
    # Desenhar Contorno 2D
    h, w = img.shape[:2]
    valid_idx = (points_2d[:,0] >= 0) & (points_2d[:,0] < w) & \
                (points_2d[:,1] >= 0) & (points_2d[:,1] < h)
    
    points_in_image = points_2d[valid_idx]
    
    if len(points_in_image) > 2:
        hull = cv2.convexHull(points_in_image)
        cv2.drawContours(img, [hull], -1, color, 2)
    
def run_inference():
    print(f"A iniciar inferência para a imagem {IMAGE_ID}...")
    
    # Inicializar o Predictor Oficial Customizado
    predictor = CustomGdrnPredictor(cfg_path, weights_path, cam_K, depth_scale)
    
    # Ler Imagem e Depth
    im = mmcv.imread(image_path, "color") 
    # O predictor espera depth em escala original (uint16)
    im_H, im_W = im.shape[:2]
    depth_im = mmcv.imread(depth_path, "unchanged") # Carrega como uint16
    
    print(f"Dimensões da imagem: {im_W}x{im_H}")

    # Usar a matriz K carregada do scene_camera.json
    K_base = cam_K.astype(np.float32)
    
    # Ajustar K se a resolução da imagem for diferente de 640x480
    if im_W != 640 or im_H != 480:
        scale_x = im_W / 640.0
        scale_y = im_H / 480.0
        K_base[0, 0] *= scale_x
        K_base[0, 2] *= scale_x
        K_base[1, 1] *= scale_y
        K_base[1, 2] *= scale_y

    vis_img = im.copy()

    # --- PREPARAR DETEÇÕES (Simulando output de um detector) ---
    # Formato esperado pelo GdrnPredictor: [x1, y1, x2, y2, score, class_score, category_id]
    detections = []
    gt_annotations = scene_gt[IMAGE_ID]
    gt_infos = scene_gt_info[IMAGE_ID]
    
    for idx, ann in enumerate(gt_annotations):
        obj_id = ann["obj_id"]
        bbox_xywh = gt_infos[idx]["bbox_obj"]
        x, y, w, h = bbox_xywh
        x1, y1, x2, y2 = x, y, x + w, y + h
        # category_id é 0-indexed (obj_id 1 -> cat_id 0)
        detections.append([x1, y1, x2, y2, 1.0, 1.0, obj_id - 1])

    # Criar tensor de deteções (simulando output do YOLO)
    device = next(predictor.model.parameters()).device
    outputs = [torch.tensor(detections, dtype=torch.float32).to(device)]

    # --- PIPELINE OFICIAL ---
    print("A executar Preprocessing Oficial...")
    # Isto faz crop, resize (warp_affine), normalização e gera roi_coord_2d
    data_dict = predictor.preprocessing(outputs, im, depth_im)
    
    print("A executar Inferência...")
    out_dict = predictor.inference(data_dict)
    
    print("A executar Postprocessing (inclui Refinamento)...")
    # Isto aplica PnP e Refinamento de Profundidade (se ativado)
    # Nota: postprocessing modifica data_dict["cur_res"] in-place
    predictor.postprocessing(data_dict, out_dict)
    
    # --- VISUALIZAÇÃO ---
    for i, res in enumerate(data_dict["cur_res"]):
        obj_id = res["obj_id"] # ID real (1-21)
        R_pred = res["R"]
        t_pred = res["t"]
        
        # Carregar GT para comparação
        gt_ann = next(ann for ann in gt_annotations if ann["obj_id"] == obj_id)
        gt_R = np.array(gt_ann["cam_R_m2c"]).reshape(3, 3)
        gt_t_m = np.array(gt_ann["cam_t_m2c"]) / 1000.0
        
        mesh_path = os.path.join(ROOT_DIR, f"datasets/BOP_DATASETS/ycbv/models/obj_{obj_id:06d}.ply")
        
        print(f"Objeto {obj_id}: Erro T = {np.linalg.norm(t_pred - gt_t_m):.4f} m")
        
        # Draw GT (Blue)
        visualize_mesh(vis_img, mesh_path, gt_R, gt_t_m, K_base, color=(255, 0, 0))
        # Draw Pred (Green)
        visualize_mesh(vis_img, mesh_path, R_pred, t_pred, K_base, color=(0, 255, 0))

    save_path = os.path.join(output_dir, f"scene_{SCENE_ID}_img_{IMAGE_ID}_all_objects.png")
    cv2.imwrite(save_path, vis_img)
    print(f"✅ Imagem final guardada em: {save_path}")
    print("LEGENDA: Azul = Ground Truth, Verde = Predição do Modelo")

if __name__ == "__main__":
    run_inference()