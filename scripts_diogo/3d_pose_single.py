import os
import sys
import mmcv
import torch
import cv2
import numpy as np
import trimesh
from core.gdrn_modeling.main_gdrn import setup
from core.utils.my_checkpoint import MyCheckpointer as Checkpointer
from core.gdrn_modeling.models.GDRN_double_mask import build_model_optimizer
from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
import json

# ================= CONFIGURAÇÃO DO UTILIZADOR =================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Opção 1: Carregar dados da cena BOP ---
# Define a cena, imagem e objeto para replicar a inferência oficial
SCENE_ID = "000048"
IMAGE_ID = "1"  # Corresponde a 000001.png
OBJ_ID_TO_FIND = 1  # 001_chips_can

print(f"A carregar dados para a Cena: {SCENE_ID}, Imagem: {IMAGE_ID}, Objeto: {OBJ_ID_TO_FIND}")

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

# Extrair os dados corretos para a imagem e objeto especificados
cam_K = np.array(scene_cam[IMAGE_ID]["cam_K"]).reshape(3, 3)
depth_scale = scene_cam[IMAGE_ID]["depth_scale"]

# Encontrar a anotação de ground truth para o nosso objeto nesta imagem
gt_ann_idx = next((i for i, ann in enumerate(scene_gt[IMAGE_ID]) if ann["obj_id"] == OBJ_ID_TO_FIND), -1)
if gt_ann_idx == -1:
    raise ValueError(f"Objeto {OBJ_ID_TO_FIND} não encontrado na imagem {IMAGE_ID} da cena {SCENE_ID}")

bbox_xywh = scene_gt_info[IMAGE_ID][gt_ann_idx]["bbox_obj"]  # Usar bbox amodal como na config
gt_R = np.array(scene_gt[IMAGE_ID][gt_ann_idx]["cam_R_m2c"]).reshape(3, 3)
gt_t_mm = np.array(scene_gt[IMAGE_ID][gt_ann_idx]["cam_t_m2c"])

# --- Caminhos Gerais ---
cfg_path = os.path.join(ROOT_DIR, "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py")
weights_path = os.path.join(ROOT_DIR, "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth")
mesh_path = os.path.join(ROOT_DIR, f"datasets/BOP_DATASETS/ycbv/models/obj_{OBJ_ID_TO_FIND:06d}.ply")

output_dir = os.path.join(ROOT_DIR, "output/single_pose_result_correct_debug")
os.makedirs(output_dir, exist_ok=True)
# ==============================================================

# Verificações
required_files = [cfg_path, weights_path, image_path, mesh_path]
for f in required_files:
    if not os.path.exists(f):
        print(f"[ERRO CRÍTICO] Ficheiro em falta: {f}")
        sys.exit(1)

# --- CLASSE CORRIGIDA ---
class YCBVPredictor(GdrnPredictor):
    def __init__(self, config_file_path, ckpt_file_path):
        # Correção: Criar objeto simples e atribuir valores depois
        class Args:
            pass
            
        self.args = Args()
        self.args.config_file = config_file_path
        self.args.opts = {}
        self.args.eval_only = False
        self.args.resume = False
        self.args.vertex_scale = 0.001 
        
        self.cfg = setup(self.args)
        self.cfg.freeze()
        
        # Build Model
        self.model, _ = build_model_optimizer(self.cfg, is_test=True)
        self.checkpointer = Checkpointer(self.model)
        self.checkpointer.load(ckpt_file_path)
        self.model.eval()

# --- Função Principal ---
def visualize_mesh(img, mesh_file, R, t, K, color=(0, 255, 0)):
    print(f"A carregar e projetar malha 3D: {mesh_file}")
    
    # Carregar pontos
    mesh = trimesh.load(mesh_file)
    # Handle case where trimesh loads a Scene instead of a Mesh
    if isinstance(mesh, trimesh.Scene):
        if len(mesh.geometry) > 0:
            # Concatenate all geometries in the scene into a single mesh
            mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
        else:
            print("Error: Loaded mesh scene is empty.")
            return

    vertices = np.array(mesh.vertices)
    
    # === CORREÇÃO DE UNIDADES (MANUAL) ===
    # Se unit_scale for 1000, converte mesh de m para mm.
    # Se unit_scale for 0.001, converte mesh de mm para m.
    mesh_is_mm = np.max(np.abs(vertices)) > 10.0
    if mesh_is_mm:
        # Normalizar mesh para metros primeiro
        vertices = vertices / 1000.0
    
    # Aplicar escala manual (se necessário)
    # vertices = vertices * unit_scale # Disabled for now

    # Transformação: P_cam = P_obj * R^T + t
    # (N,3) = (N,3) @ (3,3).T + (3,)
    vertices_cam = np.dot(vertices, R.T) + t
    
    # Projeção: P_img = K * P_cam
    points_2d_homo = np.dot(vertices_cam, K.T)
    
    # Normalizar (x/z, y/z)
    z = points_2d_homo[:, 2:]
    z[z == 0] = 1e-5 
    points_2d = points_2d_homo[:, :2] / z
    points_2d = points_2d.astype(np.int32)
    
    # Desenhar no canvas fornecido (img)

    # --- 3D Bounding Box (RED) ---
    min_xyz = np.min(vertices, axis=0)
    max_xyz = np.max(vertices, axis=0)
    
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
    
    # Transform & Project
    corners_cam = np.dot(corners_3d, R.T) + t
    corners_2d_homo = np.dot(corners_cam, K.T)
    corners_2d = (corners_2d_homo[:, :2] / corners_2d_homo[:, 2:]).astype(np.int32)
    
    lines = [
        (0, 1), (1, 2), (2, 3), (3, 0), # Bottom
        (4, 5), (5, 6), (6, 7), (7, 4), # Top
        (0, 4), (1, 5), (2, 6), (3, 7)  # Sides
    ]
    for s, e in lines:
        cv2.line(img, tuple(corners_2d[s]), tuple(corners_2d[e]), color, 2)
    
    # Filtrar pontos dentro da imagem para evitar erros no ConvexHull
    h, w = img.shape[:2]
    valid_idx = (points_2d[:,0] >= 0) & (points_2d[:,0] < w) & \
                (points_2d[:,1] >= 0) & (points_2d[:,1] < h)
    
    points_in_image = points_2d[valid_idx]
    
    if len(points_in_image) > 0:
        # Desenhar Contorno (Convex Hull) em VERDE
        hull = cv2.convexHull(points_in_image)
        cv2.drawContours(img, [hull], -1, color, 2)
    

def refine_pose_using_depth(t_pred, R_pred, K, depth_im, depth_scale, vertices):
    """
    Refina a translação (Z) comparando a profundidade observada com a projetada.
    Isto corrige o problema do 'objeto pequeno' (erro de escala).
    """
    print(" -> A executar Refinamento por Profundidade (Fast Depth Refinement)...")
    
    # 1. Criar máscara do objeto na pose predita
    # Projetar vértices para 2D
    pts_3d = vertices @ R_pred.T + t_pred
    pts_2d_h = pts_3d @ K.T
    pts_2d = pts_2d_h[:, :2] / pts_2d_h[:, 2:]
    pts_2d = pts_2d.astype(np.int32)
    
    # Criar máscara binária (Convex Hull é rápido e suficiente)
    h, w = depth_im.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    hull = cv2.convexHull(pts_2d)
    cv2.fillConvexPoly(mask, hull, 1)
    
    # 2. Ler valores de profundidade observados (Sensor)
    # Converter uint16 para metros
    depth_meters = depth_im.astype(np.float32) * depth_scale / 1000.0
    
    # Filtrar: apenas pixels dentro da máscara e com profundidade válida (>0)
    valid_mask = (mask > 0) & (depth_meters > 0)
    observed_depths = depth_meters[valid_mask]
    
    if len(observed_depths) == 0:
        print("⚠️ AVISO: Sem dados de profundidade válidos na região predita. A ignorar refinamento.")
        return t_pred

    # 3. Calcular mediana da profundidade observada
    median_z = np.median(observed_depths)
    
    # 4. Ajustar T para corresponder à mediana observada
    # Mantemos a projeção (u,v) constante, escalando o vetor T inteiro.
    current_z = t_pred[2]
    scale_factor = median_z / current_z
    
    t_refined = t_pred * scale_factor
    print(f"    Z Original: {current_z:.4f} m | Z Refinado: {median_z:.4f} m | Scale Factor: {scale_factor:.4f}")
    
    return t_refined

def run_inference():
    print(f"A iniciar inferência para o objeto ID {OBJ_ID_TO_FIND}...")
    
    predictor = YCBVPredictor(cfg_path, weights_path)
    device = next(predictor.model.parameters()).device
    
    # Ler Imagem
    im = mmcv.imread(image_path, "color") 
    im_H, im_W = im.shape[:2]
    print(f"Dimensões da imagem: {im_W}x{im_H}")
    
    # Ler Depth (para refinamento)
    depth_im = mmcv.imread(depth_path, "unchanged") # Carrega como uint16
    print(f"Imagem de profundidade carregada.")

    # Usar a matriz K carregada do scene_camera.json
    K_base = cam_K.astype(np.float32)

    # Ajustar K se a resolução da imagem for diferente de 640x480
    if im_W != 640 or im_H != 480:
        scale_x = im_W / 640.0
        scale_y = im_H / 480.0
        print(f" -> A ajustar Intrinsics para a resolução {im_W}x{im_H} (Scale X: {scale_x:.2f}, Y: {scale_y:.2f})")
        K_base[0, 0] *= scale_x # fx
        K_base[0, 2] *= scale_x # cx
        K_base[1, 1] *= scale_y # fy
        K_base[1, 2] *= scale_y # cy
    
    # Crop
    x, y, w, h = bbox_xywh
    cx, cy = x + w/2, y + h/2
    s = max(w, h) * 1.5 
    
    # Coordenadas do Crop (podem sair da imagem)
    x1 = int(cx - s/2)
    y1 = int(cy - s/2)
    x2 = int(cx + s/2)
    y2 = int(cy + s/2)
    
    # Calcular Padding necessário (se sair da imagem)
    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - im_W)
    pad_b = max(0, y2 - im_H)
    
    # Extrair região segura (dentro da imagem)
    x1_safe, y1_safe = max(0, x1), max(0, y1)
    x2_safe, y2_safe = min(im_W, x2), min(im_H, y2)
    crop = im[y1_safe:y2_safe, x1_safe:x2_safe]
    
    # Aplicar Padding para garantir que é quadrado (s x s) sem distorção
    if pad_l > 0 or pad_t > 0 or pad_r > 0 or pad_b > 0:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0,0,0))
        
    # Resize (usar cv2 para consistência)
    roi_res = 256
    crop_resized = cv2.resize(crop, (roi_res, roi_res), interpolation=cv2.INTER_LINEAR)
    
    crop_rgb = crop_resized[:, :, ::-1].astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    crop_norm = (crop_rgb - mean) / std
    
    im_tensor = torch.from_numpy(crop_norm).permute(2,0,1).float().unsqueeze(0).to(device)

    # Inputs Auxiliares
    # Intrinsics (K) da tua câmara
    K_original = K_base
    
    roi_cls = torch.tensor([OBJ_ID_TO_FIND - 1], dtype=torch.long).to(device)
    roi_center = torch.tensor([[cx, cy]], dtype=torch.float32).to(device)
    scale_val = roi_res / s
    resize_ratio = torch.tensor([scale_val], dtype=torch.float32).to(device)
    K_tensor = torch.from_numpy(K_original).unsqueeze(0).to(device)
    roi_wh = torch.tensor([[w, h]], dtype=torch.float32).to(device)
    roi_coord_2d = torch.zeros((1, 2, 64, 64), dtype=torch.float32).to(device)

    data_dict = {
        "roi_img": im_tensor, "roi_cls": roi_cls, "roi_cam": K_tensor,
        "roi_center": roi_center, "roi_wh": roi_wh, "resize_ratio": resize_ratio,
        "roi_coord_2d": roi_coord_2d
    }

    print("A calcular Pose 6D...")
    with torch.no_grad():
        outputs = predictor.inference(data_dict)
    
    R_pred = outputs["rot"][0].cpu().numpy()
    t_pred = outputs["trans"][0].cpu().numpy()

    # === DEBUGGING CRÍTICO ===
    print("\n" + "="*30)
    print(f"RAW PREDICTED TRANSLATION: {t_pred}")
    print(f"RAW PREDICTED ROTATION:\n{R_pred}")
    
    # Forçar conversão se o modelo prever em mm (ex: z > 10)
    # Se z = 800 (mm), convertemos para 0.8 (m)
    if t_pred[2] > 10.0:
        print(" -> Detetado T em mm. Convertendo para Metros (/1000).")
        t_pred = t_pred / 1000.0
    
    # === REFINAMENTO COM DEPTH ===
    # Carregar malha para refinamento (em metros)
    mesh_refine = trimesh.load(mesh_path)
    if isinstance(mesh_refine, trimesh.Scene):
        mesh_refine = trimesh.util.concatenate(tuple(mesh_refine.geometry.values()))
    vertices_refine = np.array(mesh_refine.vertices) / 1000.0
    
    # Aplicar refinamento
    t_pred_refined = refine_pose_using_depth(t_pred, R_pred, K_base, depth_im, depth_scale, vertices_refine)
    
    print(f"FINAL TRANSLATION (Meters): {t_pred_refined}")

    # === GT COMPARISON (carregado do scene_gt.json) ===
    gt_t_m = gt_t_mm / 1000.0 # Converter de mm para metros
    
    print("\n--- GROUND TRUTH (scene_gt.json) ---")
    print(f"GT Translation: {gt_t_m}")
    print(f"GT Rotation:\n{gt_R}")
    print(f"Error T (Original): {np.linalg.norm(t_pred - gt_t_m):.4f} m")
    print(f"Error T (Refined):  {np.linalg.norm(t_pred_refined - gt_t_m):.4f} m")
    
    print("="*30 + "\n")
    
    # Debugging info: Bbox size in the resized input
    w_in_crop = w * scale_val
    h_in_crop = h * scale_val

    # === VISUALIZAÇÃO FINAL ===
    vis_img = im.copy()
    
    # 1. Desenhar Bounding Box 2D (Branco)
    bx, by, bw, bh = bbox_xywh
    cv2.rectangle(vis_img, (int(bx), int(by)), (int(bx + bw), int(by + bh)), (255, 255, 255), 2)

    # 2. Desenhar GROUND TRUTH (AZUL)
    # Se isto estiver errado, o problema é da visualização/K/Mesh.
    visualize_mesh(vis_img, mesh_path, gt_R, gt_t_m, K_original, color=(255, 0, 0))

    # 3. Desenhar PREDIÇÃO (VERDE)
    visualize_mesh(vis_img, mesh_path, R_pred, t_pred_refined, K_original, color=(0, 255, 0))

    save_path = os.path.join(output_dir, "final_mesh_overlay_correct11.png")
    cv2.imwrite(save_path, vis_img)
    print(f"✅ Imagem guardada em: {save_path}")
    print("LEGENDA: Azul = Ground Truth (Correto), Verde = Predição do Modelo")

if __name__ == "__main__":
    run_inference()
